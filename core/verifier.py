"""
Verifier — kiểm chứng kết quả của các agent bằng một đường tính ĐỘC LẬP.

Nguyên tắc: Verifier không đọc lại cách agent tính rồi gật đầu. Nó tự tính lại từ dữ liệu gốc bằng
câu lệnh SQL (DuckDB chạy trên chính các bảng đã nạp), rồi so với con số agent báo. Ngoài ra nó kiểm tra
các ràng buộc luôn phải đúng và đối chiếu với số kiểm soát lấy thẳng từ tệp gốc.

Verifier cố ý KHÔNG dùng LLM: phép kiểm tra phải chắc chắn và lặp lại được; nếu dùng AI để kiểm AI thì
lại phát sinh câu hỏi "ai kiểm tra người kiểm tra".

Ba nhóm kiểm tra
  A. Tính lại độc lập    — số ngày / số tiền nhận vượt, số dòng POS trùng, số đơn trả hàng.
  B. Ràng buộc logic     — mỗi đơn chỉ gán 1 chiến dịch; doanh thu đã gán ≤ doanh thu cửa hàng;
                           đơn gán qua voucher phải trong thời hạn voucher (+7 ngày); đơn gán qua SĐT phải có
                           lead của chiến dịch đó tạo trong 30 ngày trước; chỉ số tóm tắt khớp bảng chi tiết.
  C. Đối chiếu tệp gốc   — số dòng và tổng chi phí quảng cáo sau khi nạp khớp số kiểm soát của tệp gốc.

`inject_faults` cố tình làm sai kết quả theo 10 kiểu rồi chạy Verifier để đo tỷ lệ phát hiện.
"""
from __future__ import annotations

import copy

import duckdb
import pandas as pd

from .bose_agents import LEAD_WINDOW_DAYS, ROLE_TO_MK, VOUCHER_GRACE_DAYS

TOL_VND = 1.0          # sai số cho phép khi so tiền (làm tròn)


def _sql(sql: str, **tables) -> pd.DataFrame:
    con = duckdb.connect()
    for name, df in tables.items():
        con.register(name, df)
    out = con.execute(sql).df()
    con.close()
    return out


def _row(group, check, agent, verifier, ok, note=""):
    return {"Nhóm": group, "Kiểm tra": check, "Tác tử báo": str(agent), "Bộ kiểm chứng tính": str(verifier),
            "Trạng thái": "Đạt" if ok else "Lệch", "Ghi chú": note}


# ====================================================================== A. tính lại độc lập
def _recompute(data: dict) -> dict:
    roles = ", ".join(f"('{r}', '{m}')" for r, m in ROLE_TO_MK.items())
    over = _sql(f"""
        WITH role_map(account_role, marketplace) AS (VALUES {roles}),
        claims AS (
            SELECT a.date, m.marketplace, SUM(a.revenue) AS claimed
            FROM ads a JOIN role_map m USING (account_role)
            GROUP BY 1, 2)
        SELECT s.date, s.marketplace, s.gross_gmv, COALESCE(c.claimed, 0) AS claimed
        FROM marketplace s LEFT JOIN claims c USING (date, marketplace)
        WHERE COALESCE(c.claimed, 0) > s.gross_gmv
    """, ads=data["ads"], marketplace=data["marketplace"])
    pos = _sql("""
        SELECT COUNT(*) - COUNT(DISTINCT txn_id)                 AS dup_rows,
               COUNT(DISTINCT CASE WHEN txn_type = 'return' THEN txn_id END) AS returns
        FROM pos
    """, pos=data["pos"]).iloc[0]
    store = _sql("""
        SELECT SUM(amount_vnd) AS store_revenue FROM (
            SELECT txn_id, ANY_VALUE(amount_vnd) AS amount_vnd FROM pos WHERE txn_type = 'sale' GROUP BY txn_id)
    """, pos=data["pos"]).iloc[0, 0]
    return dict(over_days=len(over), over_amount=float((over.claimed - over.gross_gmv).sum()),
                over_keys=set(zip(over.date.dt.strftime("%Y-%m-%d"), over.marketplace)),
                dup_rows=int(pos.dup_rows), returns=int(pos.returns), store_revenue=float(store))


# ====================================================================== B. ràng buộc logic
def _attr_checks(data: dict, attr: pd.DataFrame, kpi: dict | None) -> list[dict]:
    rows = []
    a = attr.copy()
    dup = int(a.txn_id.duplicated().sum())
    rows.append(_row("B. Ràng buộc luôn phải đúng", "Mỗi đơn cửa hàng chỉ thuộc một chiến dịch", f"{len(a)} dòng",
                     f"{dup} đơn bị gán hơn 1 lần", dup == 0))
    got = a[a.method.ne("unattributed")]
    store_rev = float(data["pos"].drop_duplicates("txn_id").query("txn_type == 'sale'").amount_vnd.sum())
    attributed = float(got.amount_vnd.sum())
    rows.append(_row("B. Ràng buộc luôn phải đúng", "Doanh thu đã gán ≤ doanh thu cửa hàng", f"{attributed:,.0f}",
                     f"≤ {store_rev:,.0f}", attributed <= store_rev + TOL_VND))
    # đơn gán qua voucher: chiến dịch đó phải có voucher còn hiệu lực (cộng thời gian ân hạn) vào ngày mua
    vch = got[got.method.str.startswith("voucher")][["txn_id", "date", "campaign_name"]]
    bad_v = _sql(f"""
        SELECT x.txn_id FROM vch x
        WHERE NOT EXISTS (
            SELECT 1 FROM vouchers v
            WHERE v.campaign_name = x.campaign_name
              AND x.date BETWEEN v.valid_from AND v.valid_to + INTERVAL {VOUCHER_GRACE_DAYS} DAY)
    """, vch=vch, vouchers=data["vouchers"])
    rows.append(_row("B. Ràng buộc luôn phải đúng", "Đơn gán qua voucher nằm trong thời hạn voucher (+7 ngày)", f"{len(vch)} đơn",
                     f"{len(bad_v)} đơn sai", len(bad_v) == 0,
                     ", ".join(bad_v.txn_id.head(5)) if len(bad_v) else ""))
    # đơn gán qua SĐT: phải có lead của đúng chiến dịch tạo trong 30 ngày trước ngày mua
    led = got[got.method.str.startswith("lead")][["txn_id", "date", "campaign_name"]]
    bad_l = _sql(f"""
        SELECT x.txn_id FROM led x
        WHERE NOT EXISTS (
            SELECT 1 FROM leads l
            WHERE l.campaign_name = x.campaign_name
              AND l.created_date < x.date AND l.created_date >= x.date - INTERVAL {LEAD_WINDOW_DAYS} DAY)
    """, led=led, leads=data["leads"])
    rows.append(_row("B. Ràng buộc luôn phải đúng", "Đơn gán qua SĐT có lead tạo trong 30 ngày trước", f"{len(led)} đơn",
                     f"{len(bad_l)} đơn sai", len(bad_l) == 0,
                     ", ".join(bad_l.txn_id.head(5)) if len(bad_l) else ""))
    if kpi is not None:
        k = float(kpi.get("store_attributed", 0))
        rows.append(_row("B. Ràng buộc luôn phải đúng", "Chỉ số tóm tắt 'doanh thu cửa hàng đã gán' khớp bảng chi tiết",
                         f"{k:,.0f}", f"{attributed:,.0f}", abs(k - attributed) <= TOL_VND))
    return rows


# ====================================================================== C. đối chiếu tệp gốc
def _control_checks(data: dict) -> list[dict]:
    ctl = data.get("control")
    if ctl is None or not len(ctl):
        return [_row("C. Đối chiếu tệp gốc", "Số kiểm soát của tệp gốc", "—", "không có", True, "bỏ qua: nguồn không có số kiểm soát")]
    ads_src = ctl[ctl.source.str.endswith("_daily") & ctl.source.ne("marketplace_sales_daily")]
    loaded = data["ads"]
    rows = [
        _row("C. Đối chiếu tệp gốc", "Số dòng quảng cáo sau khi nạp = tệp gốc", f"{len(loaded):,}", f"{int(ads_src.rows.sum()):,}",
             len(loaded) == int(ads_src.rows.sum())),
        _row("C. Đối chiếu tệp gốc", "Tổng chi phí quảng cáo sau khi nạp = tệp gốc", f"{loaded.spend.sum():,.0f}",
             f"{ads_src.spend.sum():,.0f}", abs(loaded.spend.sum() - ads_src.spend.sum()) <= TOL_VND),
    ]
    for src, key in [("marketplace_sales_daily", "marketplace"), ("pos_transactions", "pos")]:
        n = int(ctl.loc[ctl.source == src, "rows"].sum())
        rows.append(_row("C. Đối chiếu tệp gốc", f"Số dòng {key} sau khi nạp = tệp gốc", f"{len(data[key]):,}", f"{n:,}",
                         len(data[key]) == n))
    return rows


# ====================================================================== chạy toàn bộ
def verify(data: dict, result: dict) -> pd.DataFrame:
    """Trả bảng: mỗi dòng một kiểm tra, trạng thái Đạt / Lệch."""
    rc, attr = result["recon"], result["attr"]
    kpi = (result.get("summary") or {}).get("kpi")
    ref = _recompute(data)
    rows = []
    mk = rc[rc.flow == "Doanh thu sàn"] if len(rc) else rc
    a_days, a_amt = len(mk), float(mk.amount.sum()) if len(mk) else 0.0
    rows.append(_row("A. Tự tính lại từ dữ liệu gốc", "Số ngày nền tảng nhận vượt doanh thu sàn", a_days, ref["over_days"],
                     a_days == ref["over_days"]))
    rows.append(_row("A. Tự tính lại từ dữ liệu gốc", "Số tiền nhận vượt (VND)", f"{a_amt:,.0f}", f"{ref['over_amount']:,.0f}",
                     abs(a_amt - ref["over_amount"]) <= TOL_VND))
    n_dup = int((rc.error_type == "duplicate_export").sum()) if len(rc) else 0
    rows.append(_row("A. Tự tính lại từ dữ liệu gốc", "Số dòng POS xuất trùng", n_dup, ref["dup_rows"], n_dup == ref["dup_rows"]))
    n_ret = int((rc.error_type == "return").sum()) if len(rc) else 0
    rows.append(_row("A. Tự tính lại từ dữ liệu gốc", "Số đơn trả hàng", n_ret, ref["returns"], n_ret == ref["returns"]))
    if kpi is not None:
        k_store = float(kpi.get("store_revenue", 0))
        rows.append(_row("A. Tự tính lại từ dữ liệu gốc", "Tổng doanh thu cửa hàng (VND)", f"{k_store:,.0f}", f"{ref['store_revenue']:,.0f}",
                         abs(k_store - ref["store_revenue"]) <= TOL_VND))
    rows += _attr_checks(data, attr, kpi)
    rows += _control_checks(data)
    return pd.DataFrame(rows)


def passed(table: pd.DataFrame) -> bool:
    return bool(len(table)) and bool((table["Trạng thái"] == "Đạt").all())


AREA_LABEL = {"doi_soat": "tác tử đối soát", "gan_nguon": "tác tử gán nguồn",
              "tong_hop": "tác tử tổng hợp", "nap_du_lieu": "bước nạp dữ liệu"}


def failed_groups(table: pd.DataFrame) -> list[str]:
    """Nhóm công việc có kiểm tra bị lệch → Supervisor biết cần chạy lại phần nào."""
    bad = table[table["Trạng thái"] == "Lệch"]
    out = []
    for chk in bad["Kiểm tra"]:
        if "tóm tắt" in chk or "Tổng doanh thu cửa hàng" in chk:
            out.append("tong_hop")
        elif any(w in chk for w in ("nhận vượt", "POS xuất trùng", "trả hàng")):
            out.append("doi_soat")
        elif any(w in chk for w in ("chiến dịch", "đã gán", "voucher", "SĐT")):
            out.append("gan_nguon")
        elif "tệp gốc" in chk or "sau khi nạp" in chk:
            out.append("nap_du_lieu")
        else:
            out.append("tong_hop")
    return sorted(set(out))


# ====================================================================== thử cài lỗi có chủ đích
def inject_faults(data: dict, result: dict) -> pd.DataFrame:
    """Làm sai kết quả theo 10 kiểu, mỗi kiểu chạy Verifier một lần, ghi lại kiểm tra nào bắt được."""
    def clone():
        r = {k: (v.copy() if isinstance(v, pd.DataFrame) else copy.deepcopy(v)) for k, v in result.items()
             if k in ("recon", "attr", "summary")}
        return r, dict(data)

    faults = []

    def f1(r, d):   # báo thừa: thêm 2 ca nhận vượt không có thật
        mk = r["recon"][r["recon"].flow == "Doanh thu sàn"].head(2).copy()
        mk["case_id"] = ["MK-FAKE1", "MK-FAKE2"]
        mk["date"] = mk["date"] + pd.Timedelta(days=1)
        r["recon"] = pd.concat([r["recon"], mk], ignore_index=True)
    faults.append(("Agent báo thừa 2 ngày nhận vượt", f1))

    def f2(r, d):   # bỏ sót 1 ca nhận vượt
        idx = r["recon"].index[r["recon"].flow == "Doanh thu sàn"][:1]
        r["recon"] = r["recon"].drop(idx)
    faults.append(("Agent bỏ sót 1 ngày nhận vượt", f2))

    def f3(r, d):   # tính sai số tiền nhận vượt 1 ca (+20%)
        i = r["recon"].index[r["recon"].flow == "Doanh thu sàn"][0]
        r["recon"].loc[i, "amount"] *= 1.2
    faults.append(("Agent tính sai số tiền nhận vượt của 1 ngày (+20%)", f3))

    def f4(r, d):   # bỏ sót 2 dòng POS trùng
        idx = r["recon"].index[r["recon"].error_type == "duplicate_export"][:2]
        r["recon"] = r["recon"].drop(idx)
    faults.append(("Agent bỏ sót 2 dòng POS xuất trùng", f4))

    def f5(r, d):   # bỏ sót 3 đơn trả hàng
        idx = r["recon"].index[r["recon"].error_type == "return"][:3]
        r["recon"] = r["recon"].drop(idx)
    faults.append(("Agent bỏ sót 3 đơn trả hàng", f5))

    def f6(r, d):   # một đơn bị gán cho 2 chiến dịch
        a = r["attr"]
        row = a[a.method.ne("unattributed")].head(1).copy()
        row["campaign_name"] = a.loc[a.method.ne("unattributed") & a.campaign_name.ne(row.campaign_name.iloc[0]),
                                     "campaign_name"].iloc[0]
        r["attr"] = pd.concat([a, row], ignore_index=True)
    faults.append(("Một đơn cửa hàng bị gán cho 2 chiến dịch", f6))

    def f7(r, d):   # đơn gán voucher cho chiến dịch không có voucher hiệu lực vào ngày đó
        a = r["attr"]
        i = a.index[a.method.eq("voucher_exact")][0]
        day = a.loc[i, "date"]
        v = d["vouchers"]
        wrong = v[(day < v.valid_from) | (day > v.valid_to + pd.Timedelta(days=VOUCHER_GRACE_DAYS))].campaign_name
        wrong = [c for c in wrong if not ((v.campaign_name == c) & (v.valid_from <= day) &
                                          (day <= v.valid_to + pd.Timedelta(days=VOUCHER_GRACE_DAYS))).any()]
        a.loc[i, "campaign_name"] = wrong[0] if wrong else "CHIẾN DỊCH KHÔNG CÓ VOUCHER"
    faults.append(("Đơn gán voucher cho chiến dịch hết hạn voucher", f7))

    def f8(r, d):   # đơn gán qua SĐT nhưng lead tạo SAU ngày mua (đẩy ngày mua lùi 60 ngày)
        a = r["attr"]
        i = a.index[a.method.eq("lead_exact")][0]
        a.loc[i, "date"] = a.loc[i, "date"] - pd.Timedelta(days=60)
    faults.append(("Đơn gán qua SĐT nhưng lead tạo sau ngày mua", f8))

    def f9(r, d):   # chỉ số tóm tắt bị thổi phồng so với bảng chi tiết
        r["summary"]["kpi"]["store_attributed"] = float(r["summary"]["kpi"]["store_attributed"]) * 1.1
    faults.append(("Báo cáo tóm tắt thổi phồng doanh thu đã gán (+10%)", f9))

    def f10(r, d):  # mất 10 dòng quảng cáo khi nạp dữ liệu
        d["ads"] = d["ads"].iloc[10:].copy()
    faults.append(("Mất 10 dòng chi phí quảng cáo khi nạp dữ liệu", f10))

    rows = []
    for name, fn in faults:
        r, d = clone()
        try:
            fn(r, d)
        except (IndexError, KeyError):
            rows.append({"Lỗi cài vào": name, "Phát hiện": "Không áp dụng", "Kiểm tra bắt được": "dữ liệu không có trường hợp phù hợp"})
            continue
        table = verify(d, r)
        bad = table[table["Trạng thái"] == "Lệch"]["Kiểm tra"].tolist()
        rows.append({"Lỗi cài vào": name, "Phát hiện": "Có" if bad else "Không",
                     "Kiểm tra bắt được": "; ".join(bad) if bad else "—"})
    return pd.DataFrame(rows)
