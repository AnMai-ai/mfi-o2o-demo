"""
Các agent chạy trên dữ liệu Bose.

  Financial Reconciliation Agent  — phát hiện chênh lệch: nền tảng nhận doanh thu vượt tổng doanh thu sàn
                                    (đếm trùng), dòng POS xuất trùng, đơn trả hàng, voucher dùng quá hạn.
                                    LLM chẩn đoán nguyên nhân + đề xuất xử lý (chạy song song), kiểm tra bằng
                                    Pydantic, dự phòng bằng luật, độ tin cậy < 0.7 → chuyển người duyệt (HITL).
  Marketing ROI / O2O Agent       — gán nguồn cho đơn cửa hàng nhiều tầng:
                                    (1) khớp chính xác voucher / SĐT lead  (= phương pháp cũ, baseline)
                                    (2) khớp mờ mã voucher gõ sai, voucher quá hạn ≤ 7 ngày
                                    (3) khớp mờ SĐT gõ sai 1 chữ số; ca có nhiều ứng viên → LLM chọn hoặc HITL.
                                    Ước lượng hiệu quả hoạt động offline (roadshow, LCD) bằng so sánh với nền trước đó.
  Supervisor Agent                — tổng hợp chỉ số, rút ra điểm cần chú ý, tóm tắt cho lãnh đạo (LLM).
Hàm `evaluate` so sánh kết quả với bảng đáp án của dữ liệu mô phỏng.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from .llm import LLMClient

HITL_THRESHOLD = 0.7
VOUCHER_GRACE_DAYS = 7
LEAD_WINDOW_DAYS = 30
MK_LABEL = {"shopee": "Shopee", "lazada": "Lazada", "tiktokshop": "TikTok Shop"}
ROLE_TO_MK = {"ecom_shopee": "shopee", "ecom_lazada": "lazada", "ecom_tiktokshop": "tiktokshop"}

CASE_LABEL = {
    "double_attribution": "Meta và Google cùng nhận một đơn (đếm trùng)",
    "attribution_lag": "Nền tảng ghi nhận đơn lệch ngày so với sàn",
    "view_through_inflation": "Nền tảng tính cả đơn chỉ xem quảng cáo",
    "duplicate_export": "Giao dịch POS bị xuất trùng",
    "return": "Đơn trả hàng — cần trừ khỏi doanh thu",
    "voucher_expired": "Cửa hàng nhận voucher đã hết hạn",
    "unexplained": "Chưa giải thích được",
}
METHOD_LABEL = {
    "voucher_exact": "Voucher (khớp chính xác)", "lead_exact": "SĐT lead (khớp chính xác)",
    "voucher_fuzzy": "Voucher gõ sai (khớp mờ)", "voucher_expired": "Voucher quá hạn",
    "lead_fuzzy": "SĐT gõ sai (khớp mờ)", "unattributed": "Không xác định nguồn",
}
EXACT_METHODS = {"voucher_exact", "lead_exact"}


# ====================================================================== tiện ích
def edit_distance(a: str, b: str, max_d: int = 2) -> int:
    """Damerau-Levenshtein (có hoán vị kề nhau); coi chữ O và số 0 là một."""
    a, b = a.replace("O", "0"), b.replace("O", "0")
    if abs(len(a) - len(b)) > max_d:
        return max_d + 1
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


class Diagnosis(BaseModel):
    case_id: str
    error_type: Literal["double_attribution", "attribution_lag", "view_through_inflation", "unexplained"]
    explanation: str = Field(min_length=10)
    action: str = Field(min_length=5)
    confidence: float = Field(ge=0, le=1)


class Pick(BaseModel):
    txn_id: str
    choice: str          # mã voucher / lead_id được chọn, hoặc "none"
    confidence: float = Field(ge=0, le=1)
    reason: str


def _parallel(items, fn, workers: int = 3, progress: Callable | None = None, label: str = ""):
    out, done = {}, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for f in as_completed(futs):
            out[futs[f]] = f.result()
            done += 1
            if progress:
                progress(done / max(len(items), 1), f"{label} {done}/{len(items)}")
    return [out[i] for i in range(len(items))]


# ====================================================================== Financial Reconciliation Agent
SYSTEM_RECON = """Bạn là tác tử đối soát của phòng tài chính – marketing một thương hiệu thiết bị âm thanh.
Mỗi trường hợp là một ngày mà tổng doanh thu các nền tảng quảng cáo TỰ NHẬN (Meta CPAS, Google CPAS, TikTok GMV Max)
cho một sàn TMĐT lớn hơn tổng doanh thu thật của shop trên sàn đó.
Chọn error_type:
- double_attribution: từ hai nền tảng trở lên cùng nhận doanh thu, mỗi bên ≤ GMV nhưng cộng lại > GMV → cùng một đơn bị tính 2 lần.
- attribution_lag: một nền tảng đơn lẻ nhận > GMV của ngày đó → đơn được nền tảng ghi theo ngày click, sàn ghi theo ngày đặt.
- view_through_inflation: nền tảng nhận gần hết GMV dù chi tiêu nhỏ → nhiều khả năng tính cả đơn chỉ xem quảng cáo.
- unexplained: không đủ căn cứ.
Viết explanation (tiếng Việt, 1-2 câu, có số tiền) và action (việc cụ thể kế toán/marketer cần làm).
confidence 0-1 phản ánh mức chắc chắn. Đầu vào là danh sách trường hợp. Trả về JSON:
{"diagnoses": [{"case_id","error_type","explanation","action","confidence"}, ...]} — đủ mọi trường hợp."""


def _rule_recon(c: dict) -> dict:
    claims = {k: c[k] for k in ("meta", "google", "tiktok") if c.get(k, 0) > 0}
    gmv = c["gmv"]
    if len(claims) >= 2 and all(v <= gmv for v in claims.values()):
        et, conf = "double_attribution", 0.85
        ev = f" (ngày sale {c['sale_event']})" if c.get("sale_event") else ""
        exp = (f"Meta nhận {c['meta']/1e6:,.1f} tr và Google nhận {c['google']/1e6:,.1f} tr, cộng lại vượt GMV "
               f"{gmv/1e6:,.1f} tr của shop{ev}.")
        act = "Loại phần trùng khi tính ROAS; ưu tiên một mô hình phân bổ (vd. last-click theo đơn hàng sàn)."
    elif any(v > gmv for v in claims.values()):
        et, conf = "attribution_lag", 0.6
        exp = f"Một nền tảng nhận {max(claims.values())/1e6:,.1f} tr, vượt cả GMV {gmv/1e6:,.1f} tr trong ngày."
        act = "Đối chiếu lại theo ngày đặt hàng trên Seller Center trước khi chốt số."
    else:
        et, conf = "unexplained", 0.4
        exp = f"Tổng nền tảng nhận {c['claimed']/1e6:,.1f} tr > GMV {gmv/1e6:,.1f} tr."
        act = "Chuyển kế toán kiểm tra thủ công."
    return dict(error_type=et, explanation=exp, action=act, confidence=conf, source="rule")


def _llm_recon_batch(cases: list[dict], llm: LLMClient) -> dict:
    """Chẩn đoán CẢ LÔ trong 1 lượt gọi; kiểm tra từng ca bằng Pydantic, ca thiếu/sai → hỏi lại 1 lần, còn lại → luật."""
    keep = ("case_id", "date", "marketplace", "sale_event", "gmv", "meta", "google", "tiktok", "claimed", "orders")
    payload = [{k: (round(v) if isinstance(v, float) else v) for k, v in c.items() if k in keep} for c in cases]
    out, pending, note = {}, {c["case_id"] for c in cases}, ""
    for attempt in range(2):
        if not pending or not llm.enabled:
            break
        try:
            data = llm.chat_json(SYSTEM_RECON, json.dumps([x for x in payload if x["case_id"] in pending], ensure_ascii=False) + note)
            items = data.get("diagnoses", data) if isinstance(data, dict) else data
            bad = []
            for it in items if isinstance(items, list) else []:
                try:
                    d = Diagnosis(**it)
                    if d.case_id in pending:
                        out[d.case_id] = d.model_dump(exclude={"case_id"}) | {"source": "llm" if attempt == 0 else "llm_self_corrected"}
                        pending.discard(d.case_id)
                except ValidationError as e:
                    bad.append(f"{it.get('case_id')}: {str(e).splitlines()[0]}")
            if pending:
                llm.stats.retries += 1
                note = f"\n\nLần trước thiếu hoặc sai schema ở các ca {sorted(pending)} ({'; '.join(bad[:5])}). Chỉ trả lại các ca này."
        except Exception:  # noqa: BLE001 - lỗi mạng / bị giới hạn → dùng luật
            break
    for c in cases:
        if c["case_id"] not in out:
            out[c["case_id"]] = _rule_recon(c) | {"source": "rule_fallback"}
    return out


def reconcile(data: dict, llm: LLMClient | None = None, progress: Callable | None = None) -> pd.DataFrame:
    ads, mk, pos = data["ads"], data["marketplace"], data["pos"]
    rows = []
    # 1) nền tảng nhận vượt doanh thu sàn
    e = ads[ads.account_role.isin(ROLE_TO_MK)].assign(marketplace=lambda x: x.account_role.map(ROLE_TO_MK))
    cl = e.pivot_table(index=["date", "marketplace"], columns="platform", values="revenue", aggfunc="sum", fill_value=0)
    cl = cl.reindex(columns=["meta", "google", "tiktok"], fill_value=0).reset_index()
    j = mk.merge(cl, on=["date", "marketplace"], how="left").fillna({"meta": 0, "google": 0, "tiktok": 0})
    j["claimed"] = j.meta + j.google + j.tiktok
    over = j[j.claimed > j.gross_gmv].sort_values("date")
    cases = []
    for i, r in enumerate(over.itertuples(), 1):
        cases.append(dict(case_id=f"MK-{i:03d}", date=r.date.strftime("%Y-%m-%d"), marketplace=MK_LABEL[r.marketplace],
                          sale_event=r.sale_event, gmv=float(r.gross_gmv), meta=float(r.meta), google=float(r.google),
                          tiktok=float(r.tiktok), claimed=float(r.claimed), orders=float(r.orders)))
    if llm and llm.enabled and cases:
        if progress:
            progress(0.3, f"Tác tử đối soát nhờ AI chẩn đoán {len(cases)} trường hợp…")
        dm = _llm_recon_batch(cases, llm)
        diags = [dm[c["case_id"]] for c in cases]
    else:
        diags = [_rule_recon(c) for c in cases]
    for c, d in zip(cases, diags):
        rows.append(dict(case_id=c["case_id"], flow="Doanh thu sàn", date=pd.Timestamp(c["date"]),
                         entity=c["marketplace"], amount=c["claimed"] - c["gmv"],
                         detail=f"Nền tảng nhận {c['claimed']/1e6:,.1f} tr / GMV thật {c['gmv']/1e6:,.1f} tr", **d))
    # 2) dòng POS xuất trùng
    dup = pos[pos.duplicated("txn_id", keep="first")]
    for i, r in enumerate(dup.itertuples(), 1):
        rows.append(dict(case_id=f"PD-{i:03d}", flow="Cửa hàng", date=r.date, entity=r.txn_id, amount=r.amount_vnd,
                         detail=f"{r.store_id} · {r.product_name}", error_type="duplicate_export",
                         explanation=f"Mã giao dịch {r.txn_id} xuất hiện 2 lần với cùng số tiền {r.amount_vnd/1e6:,.2f} tr.",
                         action="Loại dòng trùng trước khi tính doanh thu cửa hàng.", confidence=0.97, source="rule"))
    # 3) đơn trả hàng
    sales_ids = set(pos.loc[pos.txn_type == "sale", "txn_id"])
    ret = pos[pos.txn_type == "return"]
    for i, r in enumerate(ret.itertuples(), 1):
        ok = r.ref_txn_id in sales_ids
        rows.append(dict(case_id=f"RT-{i:03d}", flow="Cửa hàng", date=r.date, entity=r.txn_id, amount=r.amount_vnd,
                         detail=f"Trả cho đơn {r.ref_txn_id} · {r.product_name}", error_type="return",
                         explanation=("Đơn trả hàng có đơn gốc hợp lệ, cần trừ khỏi doanh thu và khỏi doanh thu gán cho chiến dịch."
                                      if ok else "Đơn trả hàng KHÔNG tìm thấy đơn gốc."),
                         action="Trừ doanh thu kỳ trả hàng." if ok else "Kiểm tra lại với cửa hàng.",
                         confidence=0.95 if ok else 0.5, source="rule"))
    df = pd.DataFrame(rows)
    if len(df):
        df["needs_review"] = df.confidence < HITL_THRESHOLD
        df["label"] = df.error_type.map(CASE_LABEL)
    return df


# ====================================================================== Marketing ROI / O2O Agent
SYSTEM_PICK = """Bạn là tác tử gán nguồn. Một đơn hàng tại cửa hàng có mã voucher hoặc số điện thoại bị gõ sai,
và khớp gần đúng với nhiều chiến dịch. Chọn chiến dịch hợp lý nhất dựa trên: ngày mua nằm trong thời gian hiệu lực,
tên cửa hàng/thành phố khớp với tên chiến dịch (vd. 'Crescent Mall' = cửa hàng Quận 7, 'Lotte Hà Nội' = cửa hàng Hà Nội),
chiến dịch đang chạy gần ngày mua. Nếu không đủ căn cứ, chọn "none".
Trả JSON: {"txn_id","choice","confidence","reason"} (reason tiếng Việt, 1 câu)."""


def attribute(data: dict, llm: LLMClient | None = None, progress: Callable | None = None) -> pd.DataFrame:
    pos = data["pos"].drop_duplicates("txn_id")
    pos = pos[pos.txn_type == "sale"].copy()
    for c in ("voucher_norm", "phone_norm", "voucher_code_raw", "customer_phone_raw"):
        pos[c] = pd.Series([x if isinstance(x, str) and x.strip() else None for x in pos[c]], index=pos.index, dtype=object)
    v, ld, stores = data["vouchers"], data["leads"], data["stores"]
    vmap = v.set_index("voucher_norm")
    store_name = stores.set_index("store_id")["store_name"].to_dict()
    ld = ld[[isinstance(x, str) for x in ld.phone_norm]]
    leads_by_phone = ld.groupby("phone_norm")
    res = {}

    def lead_hit(phone, day):
        if phone is None or phone not in leads_by_phone.groups:
            return None
        cand = leads_by_phone.get_group(phone)
        cand = cand[(cand.created_date < day) & (cand.created_date >= day - pd.Timedelta(days=LEAD_WINDOW_DAYS))]
        return None if cand.empty else cand.sort_values("created_date").iloc[-1]

    # ---------------- tầng 1: khớp chính xác (baseline)
    for r in pos.itertuples():
        if r.voucher_norm and r.voucher_norm in vmap.index:
            vv = vmap.loc[r.voucher_norm]
            if vv.valid_from <= r.date <= vv.valid_to:
                res[r.txn_id] = ("voucher_exact", vv.campaign_name, vv.platform, 1.0, f"Mã {vv.voucher_code}")
                continue
        hit = lead_hit(r.phone_norm, r.date)
        if hit is not None:
            res[r.txn_id] = ("lead_exact", hit.campaign_name, hit.platform, 1.0, f"Lead {hit.lead_id}")
    # ---------------- tầng 2-3: khớp mờ
    ambiguous = []
    for r in pos.itertuples():
        if r.txn_id in res:
            continue
        if r.voucher_norm:
            if r.voucher_norm in vmap.index:   # đúng mã nhưng ngoài thời hạn
                vv = vmap.loc[r.voucher_norm]
                late = (r.date - vv.valid_to).days
                if 0 < late <= VOUCHER_GRACE_DAYS:
                    res[r.txn_id] = ("voucher_expired", vv.campaign_name, vv.platform, 0.8,
                                     f"Mã {vv.voucher_code} hết hạn {late} ngày")
                    continue
            cands = []
            for code, vv in vmap.iterrows():
                dist = edit_distance(r.voucher_norm, code, 1)
                if dist <= 1 and vv.valid_from <= r.date <= vv.valid_to + pd.Timedelta(days=VOUCHER_GRACE_DAYS):
                    cands.append((dist, vv))
            best = min((d_ for d_, _ in cands), default=None)
            valid = [vv for d_, vv in cands if d_ == best]      # ưu tiên ứng viên gần đúng nhất (vd. chữ O ↔ số 0)
            if len(valid) == 1:
                vv = valid[0]
                res[r.txn_id] = ("voucher_fuzzy", vv.campaign_name, vv.platform, 0.85,
                                 f"'{r.voucher_code_raw.strip()}' ≈ {vv.voucher_code}")
                continue
            if len(valid) > 1:
                ambiguous.append(("voucher", r, valid))
                continue
        if r.phone_norm:
            win = ld[(ld.created_date < r.date) & (ld.created_date >= r.date - pd.Timedelta(days=LEAD_WINDOW_DAYS))]
            cands = [l for l in win.itertuples() if l.phone_norm and edit_distance(r.phone_norm, l.phone_norm, 1) <= 1]
            if len(cands) == 1:
                l = cands[0]
                res[r.txn_id] = ("lead_fuzzy", l.campaign_name, l.platform, 0.8, f"SĐT gần giống lead {l.lead_id}")
                continue
            if len(cands) > 1:
                ambiguous.append(("lead", r, cands))
    # ---------------- ca nhiều ứng viên: LLM chọn, nếu không có LLM → HITL
    def decide(item):
        kind, r, cands = item
        opts = ([{"id": c.voucher_code, "campaign": c.campaign_name, "valid": f"{c.valid_from:%d/%m}–{c.valid_to:%d/%m}"} for c in cands]
                if kind == "voucher" else
                [{"id": c.lead_id, "campaign": c.campaign_name, "lead_date": f"{c.created_date:%d/%m}"} for c in cands])
        if llm and llm.enabled:
            try:
                p = Pick(**llm.chat_json(SYSTEM_PICK, json.dumps(
                    {"txn_id": r.txn_id, "date": f"{r.date:%Y-%m-%d}", "store": store_name.get(r.store_id, r.store_id),
                     "typed": r.voucher_code_raw if kind == "voucher" else r.customer_phone_raw, "candidates": opts},
                    ensure_ascii=False)))
                pick = next((c for c, o in zip(cands, opts) if o["id"] == p.choice), None)
                if pick is not None:
                    return (f"{kind}_fuzzy", pick.campaign_name, pick.platform, p.confidence, "LLM: " + p.reason)
            except Exception:  # noqa: BLE001
                pass
        return ("unattributed", "", "", 0.5, f"{len(cands)} mã khớp gần đúng thuộc nhiều chiến dịch — chờ người duyệt")
    if ambiguous:
        for (kind, r, _), out in zip(ambiguous, _parallel(ambiguous, decide, progress=progress, label="Tác tử gán nguồn xử lý trường hợp mơ hồ")):
            res[r.txn_id] = out
    rows = []
    for r in pos.itertuples():
        m, camp, plat, conf, note = res.get(r.txn_id, ("unattributed", "", "", 1.0, ""))
        rows.append(dict(txn_id=r.txn_id, date=r.date, store_id=r.store_id, store_name=store_name.get(r.store_id, r.store_id),
                         product_name=r.product_name, amount_vnd=r.amount_vnd, voucher_code_raw=r.voucher_code_raw,
                         phone_raw=r.customer_phone_raw, method=m, campaign_name=camp, platform=plat, confidence=conf,
                         note=note, needs_review=(conf < HITL_THRESHOLD) or note.endswith("chờ người duyệt")))
    out = pd.DataFrame(rows)
    out["method_label"] = out.method.map(METHOD_LABEL)
    out["is_baseline"] = out.method.isin(EXACT_METHODS)
    return out


def offline_activity_roi(data: dict) -> pd.DataFrame:
    """Ước lượng doanh thu tăng thêm của hoạt động offline = thực tế − nền (TB 28 ngày trước, cùng cửa hàng)."""
    pos = data["pos"].drop_duplicates("txn_id")
    pos = pos[pos.txn_type == "sale"]
    daily = pos.groupby(["store_id", "date"]).amount_vnd.sum()
    short = {r.store_id: r.store_name.replace("Bose Store ", "").replace(" (gia dinh)", "") for r in data["stores"].itertuples()}
    names = lambda ids: ", ".join(short.get(i, i) for i in ids.split(","))  # noqa: E731
    rows = []
    for r in data["offline_costs"].itertuples():
        stores = r.store_ids.split(",")
        days = (r.period_end - r.period_start).days + 1
        if days > 70 or len(stores) > 1:      # POSM toàn chuỗi, kéo dài: không có nhóm so sánh
            rows.append(dict(invoice_id=r.invoice_id, activity=r.activity_type, stores="Cả 3 cửa hàng" if len(stores) == 3 else names(r.store_ids),
                             period=f"{r.period_start:%d/%m}–{r.period_end:%d/%m}", cost=r.amount_vnd,
                             actual=np.nan, baseline=np.nan, uplift=np.nan, roi=np.nan,
                             verdict="Không đo được — chạy toàn chuỗi, không có nhóm so sánh"))
            continue
        act = base = 0.0
        for s in stores:
            ser = daily.loc[s] if s in daily.index.get_level_values(0) else pd.Series(dtype=float)
            act += ser[(ser.index >= r.period_start) & (ser.index <= r.period_end)].sum()
            pre = ser[(ser.index < r.period_start) & (ser.index >= r.period_start - pd.Timedelta(days=28))]
            base += pre.sum() / 28 * days
        up = act - base
        rows.append(dict(invoice_id=r.invoice_id, activity=r.activity_type, stores=names(r.store_ids),
                         period=f"{r.period_start:%d/%m}–{r.period_end:%d/%m}", cost=r.amount_vnd, actual=act,
                         baseline=base, uplift=up, roi=up / r.amount_vnd,
                         verdict="✅ Có lãi" if up > r.amount_vnd else "❌ Lỗ — doanh thu tăng thêm thấp hơn chi phí"))
    return pd.DataFrame(rows)


# ====================================================================== Supervisor Agent
SYSTEM_SUM = """Bạn là tác tử tổng hợp, viết tóm tắt cho giám đốc marketing và kế toán trưởng của thương hiệu Bose tại Việt Nam.
Dựa trên số liệu JSON, viết bằng tiếng Việt, ngắn gọn, có số tiền (tỷ/triệu), 3 phần với tiêu đề in đậm:
**Tình hình**, **Rủi ro tài chính cần xử lý**, **Đề xuất cho tháng tới** (3-4 gạch đầu dòng, hành động cụ thể).
Phần đề xuất ngân sách phải bám đúng danh sách "de_xuat_ngan_sach" (tăng/giảm, mức %, lý do) — không tự đặt thêm mức khác.
Dùng thuật ngữ tiếng Việt: viết "mức khớp chính xác" thay cho baseline, "tiền thực nhận" thay cho payout, "chờ người duyệt" thay cho HITL.
Không bịa số ngoài dữ liệu."""


# ---------------------------------------------------------------- quy tắc đề xuất ngân sách (UC-10)
BUDGET_UP = 1.15        # ROAS gộp ≥ 1,15 × ROAS bình quân → tăng
BUDGET_DOWN = 0.75      # ROAS gộp ≤ 0,75 × ROAS bình quân → giảm
BUDGET_UP_PCT, BUDGET_DOWN_PCT = 15, -20
BUDGET_MIN_SHARE = 0.01  # chiến dịch chiếm < 1% chi phí: chưa đủ dữ liệu để đề xuất


def budget_plan(data: dict, attr: pd.DataFrame) -> pd.DataFrame:
    """Hiệu quả từng chiến dịch sau đối soát + đề xuất ngân sách theo quy tắc cố định.

    - Doanh thu trực tuyến sau đối soát: ngày nào tổng doanh thu các nền tảng tự báo vượt doanh thu sàn thì
      phần của mỗi nền tảng được thu nhỏ theo tỷ lệ doanh thu sàn / tổng tự báo (loại phần đếm trùng).
    - Doanh thu cửa hàng: các đơn đã gán cho chiến dịch (tác tử gán nguồn).
    - ROAS gộp = (doanh thu trực tuyến sau đối soát + doanh thu cửa hàng) / chi phí.
    - CAC = chi phí / (số đơn trực tuyến sau đối soát + số đơn cửa hàng).
    """
    ads, mk = data["ads"].copy(), data["marketplace"]
    ads["marketplace"] = ads.account_role.map(ROLE_TO_MK)
    claim = ads.dropna(subset=["marketplace"]).groupby(["date", "marketplace"]).revenue.sum().rename("claimed_day")
    gmv = mk.set_index(["date", "marketplace"]).gross_gmv
    factor = (gmv.reindex(claim.index) / claim).clip(upper=1).fillna(1).rename("factor")
    ads = ads.merge(factor.reset_index(), on=["date", "marketplace"], how="left")
    ads["factor"] = ads.factor.where(ads.marketplace.notna(), 1).fillna(1)
    ads["online_rev"] = ads.revenue * ads.factor
    ads["online_orders"] = ads.purchases * ads.factor
    g = ads.groupby(["platform", "campaign_name"]).agg(
        spend=("spend", "sum"), claimed=("revenue", "sum"), claimed_orders=("purchases", "sum"),
        online_rev=("online_rev", "sum"), online_orders=("online_orders", "sum")).reset_index()
    got = attr[attr.method.ne("unattributed")]
    st = got.groupby("campaign_name").agg(store_rev=("amount_vnd", "sum"), store_orders=("txn_id", "nunique"))
    g = g.join(st, on="campaign_name").fillna({"store_rev": 0, "store_orders": 0})
    pend = attr[attr.needs_review].groupby("campaign_name").size()
    g["pending"] = g.campaign_name.map(pend).fillna(0).astype(int)
    g = g[g.spend > 0].copy()
    g["revenue"] = g.online_rev + g.store_rev
    g["roas"] = g.revenue / g.spend
    g["roas_claimed"] = g.claimed / g.spend
    orders = g.online_orders + g.store_orders
    g["cac"] = np.where(orders > 0, g.spend / orders.where(orders > 0, 1), np.nan)
    avg = g.revenue.sum() / g.spend.sum() if g.spend.sum() else 0.0
    share = g.spend / g.spend.sum()
    acts, pcts, why = [], [], []
    for r, sh in zip(g.itertuples(), share):
        if r.revenue == 0:
            a, p, w = "Không đánh giá bằng ROAS", 0, "Không ghi nhận doanh thu trực tuyến hay đơn cửa hàng (chiến dịch nhận diện)"
        elif sh < BUDGET_MIN_SHARE:
            a, p, w = "Giữ nguyên", 0, f"Chi phí chỉ chiếm {sh:.1%} tổng, chưa đủ dữ liệu"
        elif r.roas >= avg * BUDGET_UP:
            a, p, w = "Tăng", BUDGET_UP_PCT, f"ROAS gộp {r.roas:.1f} ≥ {BUDGET_UP:.2f} × bình quân {avg:.1f}"
        elif r.roas <= avg * BUDGET_DOWN:
            a, p, w = "Giảm", BUDGET_DOWN_PCT, f"ROAS gộp {r.roas:.1f} ≤ {BUDGET_DOWN:.2f} × bình quân {avg:.1f}"
        else:
            a, p, w = "Giữ nguyên", 0, f"ROAS gộp {r.roas:.1f} gần mức bình quân {avg:.1f}"
        if r.pending:
            w += f"; còn {r.pending} đơn cửa hàng chờ duyệt"
        acts.append(a); pcts.append(p); why.append(w)
    g["action"], g["change_pct"], g["reason"] = acts, pcts, why
    g.attrs["avg_roas"] = avg
    return g.sort_values("spend", ascending=False).reset_index(drop=True)


def summarize(data: dict, recon: pd.DataFrame, attr: pd.DataFrame, off: pd.DataFrame) -> dict:
    ads, mk = data["ads"], data["marketplace"]
    store = attr.amount_vnd.sum()
    ext = attr[~attr.is_baseline & attr.method.ne("unattributed")]
    by_plat = ads.groupby("platform").agg(spend=("spend", "sum"), claimed=("revenue", "sum")).reset_index()
    st_plat = attr[attr.method.ne("unattributed")].groupby("platform").amount_vnd.sum()
    by_plat["store_revenue"] = by_plat.platform.map(st_plat).fillna(0)
    kpi = dict(
        ad_spend=ads.spend.sum(), affiliate_cost=ads.affiliate_cost.sum(), offline_cost=data["offline_costs"].amount_vnd.sum(),
        claimed_revenue=ads.revenue.sum(), marketplace_gmv=mk.gross_gmv.sum(), marketplace_payout=mk.net_payout.sum(),
        store_revenue=store, store_attributed=attr.loc[attr.method.ne("unattributed"), "amount_vnd"].sum(),
        store_attributed_baseline=attr.loc[attr.is_baseline, "amount_vnd"].sum(), recovered_by_agent=ext.amount_vnd.sum(),
        overclaim_days=int((recon.flow == "Doanh thu sàn").sum()) if len(recon) else 0,
        overclaim_amount=recon.loc[recon.flow == "Doanh thu sàn", "amount"].sum() if len(recon) else 0,
        duplicate_rows=int((recon.error_type == "duplicate_export").sum()) if len(recon) else 0,
        returns=recon.loc[recon.error_type == "return", "amount"].sum() if len(recon) else 0,
        hitl=int(recon.needs_review.sum() + attr.needs_review.sum()) if len(recon) else int(attr.needs_review.sum()),
        start=ads.date.min(), end=ads.date.max())
    plan = budget_plan(data, attr)
    kpi["avg_roas"] = plan.attrs.get("avg_roas", 0.0)
    insights = []
    sh = recon[(recon.flow == "Doanh thu sàn")]
    if len(sh):
        insights.append(("warning", f"{len(sh)} ngày các nền tảng nhận vượt doanh thu thật của sàn",
                         f"Phần nhận dư {sh.amount.sum()/1e6:,.0f} tr — chủ yếu Meta và Google CPAS cùng nhận một đơn Shopee. "
                         "ROAS tự báo của các tài khoản CPAS đang bị thổi phồng."))
    insights.append(("success", f"Tác tử tìm thêm {fmt(kpi['recovered_by_agent'])} doanh thu cửa hàng có nguồn quảng cáo",
                     f"Phương pháp khớp chính xác chỉ gán được {fmt(kpi['store_attributed_baseline'])}; tác tử khớp gần đúng mã voucher gõ sai, "
                     f"voucher quá hạn và SĐT gõ sai để nâng lên {fmt(kpi['store_attributed'])}."))
    loss = off[off.verdict.str.contains("Lỗ")]
    if len(loss):
        insights.append(("error", f"{len(loss)} hoạt động offline đang lỗ",
                         "; ".join(f"Roadshow {r.stores} ({r.period}): chi {r.cost/1e6:,.0f} tr, doanh thu tăng thêm ~{r.uplift/1e6:,.0f} tr"
                                   for r in loss.itertuples())))
    up, down = plan[plan.action == "Tăng"], plan[plan.action == "Giảm"]
    if len(up) or len(down):
        insights.append(("info", f"Đề xuất ngân sách: tăng {len(up)} chiến dịch, giảm {len(down)} chiến dịch",
                         f"Theo quy tắc ROAS gộp (trực tuyến sau đối soát + cửa hàng) so với mức bình quân {kpi['avg_roas']:.1f}. "
                         + ("Tăng: " + ", ".join(up.campaign_name.head(3)) + ". " if len(up) else "")
                         + ("Giảm: " + ", ".join(down.campaign_name.head(3)) + "." if len(down) else "")))
    return dict(kpi=kpi, by_platform=by_plat, insights=insights, budget=plan)


def llm_summary(summary: dict, llm: LLMClient | None) -> str | None:
    if not (llm and llm.enabled):
        return None
    payload = {k: (round(float(v)) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
               for k, v in summary["kpi"].items()}
    payload["theo_nen_tang"] = summary["by_platform"].round(0).to_dict("records")
    payload["diem_chu_y"] = [f"{t}: {d}" for _, t, d in summary["insights"]]
    if "budget" in summary:
        b = summary["budget"]
        payload["de_xuat_ngan_sach"] = b[b.action.isin(["Tăng", "Giảm"])][
            ["campaign_name", "platform", "spend", "roas", "cac", "action", "change_pct", "reason"]].round(2).to_dict("records")
    try:
        return llm.chat(SYSTEM_SUM, json.dumps(payload, ensure_ascii=False), temperature=0.3)
    except Exception:  # noqa: BLE001
        return None


def fmt(x: float) -> str:
    if abs(x) >= 1e9:
        return f"{x/1e9:,.2f} tỷ"
    if abs(x) >= 1e6:
        return f"{x/1e6:,.0f} tr"
    return f"{x:,.0f}đ"


# ====================================================================== chạy toàn bộ + chấm điểm
def run_all(data: dict, llm: LLMClient | None = None, progress: Callable | None = None) -> dict:
    trace, t0 = [], time.time()
    def step(name, fn):
        t = time.time()
        if progress:
            progress(0.0, name)
        r = fn()
        trace.append({"Bước": name, "Thời gian (giây)": round(time.time() - t, 2)})
        return r
    recon = step("Tác tử đối soát", lambda: reconcile(data, llm, progress))
    attr = step("Tác tử gán nguồn", lambda: attribute(data, llm, progress))
    off = step("Tác tử tổng hợp — đo hiệu quả ngoại tuyến", lambda: offline_activity_roi(data))
    summ = step("Tác tử tổng hợp — chỉ số và đề xuất ngân sách", lambda: summarize(data, recon, attr, off))
    summ["text"] = step("Tác tử tổng hợp — LLM viết tóm tắt", lambda: llm_summary(summ, llm))
    from . import verifier as V   # nhập tại chỗ: verifier dùng hằng số của module này
    check = step("Bộ kiểm chứng", lambda: V.verify(data, dict(recon=recon, attr=attr, summary=summ)))
    stats = llm.stats if llm else None
    return dict(recon=recon, attr=attr, offline=off, summary=summ, trace=trace, seconds=round(time.time() - t0, 1),
                verify=check, verified=V.passed(check), review_areas=V.failed_groups(check),
                llm_calls=stats.calls if stats else 0, llm_failures=stats.failures if stats else 0,
                llm_retries=stats.retries if stats else 0, llm_model=llm.model if llm else None,
                llm_rate_limited=bool(llm and getattr(llm, "tripped", False)))


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluate(data: dict, result: dict) -> dict:
    gt = data["pos_gt"][~data["pos_gt"].is_duplicate].drop_duplicates("txn_id")
    a = result["attr"].merge(gt[["txn_id", "true_source", "true_campaign", "voucher_quality", "phone_quality"]],
                             on="txn_id", how="left")
    traceable = a.true_source.isin(["voucher", "voucher_expired", "lead"])
    rows, detail = [], {}
    for name, mask in [("Phương pháp cũ (khớp chính xác)", a.is_baseline),
                       ("Đa tác tử", a.method.ne("unattributed"))]:
        correct = mask & (a.campaign_name == a.true_campaign)
        tp, fp, fn = int(correct.sum()), int((mask & ~correct).sum()), int((traceable & ~correct).sum())
        p, r, f = _prf(tp, fp, fn)
        rows.append({"Phương pháp": name, "Gán đúng": tp, "Gán sai": fp, "Bỏ sót": fn, "Precision": p, "Recall": r, "F1": f,
                     "Doanh thu gán đúng": a.loc[correct, "amount_vnd"].sum()})
        detail[name] = correct
    o2o = pd.DataFrame(rows)
    # theo loại lỗi dữ liệu
    def kind(rw):
        if rw.true_source == "voucher_expired":
            return "Voucher quá hạn"
        if rw.true_source == "voucher":
            return {"exact": "Voucher đúng", "format": "Voucher sai định dạng", "typo": "Voucher gõ sai"}.get(rw.voucher_quality, "Voucher")
        if rw.true_source == "lead":
            return {"exact": "SĐT đúng", "typo": "SĐT gõ sai", "other_phone": "Khách để lại SĐT khác"}.get(rw.phone_quality, "Lead")
        return None
    t = a[traceable].copy()
    t["Loại"] = t.apply(kind, axis=1)
    t["base_ok"] = detail["Phương pháp cũ (khớp chính xác)"][traceable]
    t["agent_ok"] = detail["Đa tác tử"][traceable]
    by_kind = t.groupby("Loại").agg(**{"Số đơn": ("txn_id", "size"), "Phương pháp cũ": ("base_ok", "sum"),
                                       "Đa tác tử": ("agent_ok", "sum")}).reset_index()
    # đối soát: phát hiện so với đáp án
    rc = result["recon"]
    truth_dup = int(data["pos_gt"].is_duplicate.sum())
    truth_ret = int((gt.true_source == "return").sum())
    mgt = data["marketplace_gt"]
    truth_over = int((mgt.claimed_total > mgt.gross_gmv).sum())
    found = lambda t_: int((rc.error_type == t_).sum()) if len(rc) else 0  # noqa: E731
    found_over = int((rc.flow == "Doanh thu sàn").sum()) if len(rc) else 0
    # baseline đối soát: kiểm tra từng nền tảng riêng lẻ (không cộng chéo) → chỉ bắt được ngày 1 nền tảng > GMV
    ads, mk = data["ads"], data["marketplace"]
    e = ads[ads.account_role.isin(ROLE_TO_MK)].assign(marketplace=lambda x: x.account_role.map(ROLE_TO_MK))
    single = e.groupby(["date", "marketplace", "platform"]).revenue.sum().reset_index().merge(mk, on=["date", "marketplace"])
    base_over = int(single[single.revenue > single.gross_gmv][["date", "marketplace"]].drop_duplicates().shape[0])
    recon_eval = pd.DataFrame([
        {"Loại chênh lệch": "Nền tảng nhận vượt doanh thu sàn", "Đáp án": truth_over, "Phương pháp cũ": base_over, "Đa tác tử": found_over},
        {"Loại chênh lệch": "Giao dịch POS xuất trùng", "Đáp án": truth_dup, "Phương pháp cũ": truth_dup, "Đa tác tử": found("duplicate_export")},
        {"Loại chênh lệch": "Đơn trả hàng", "Đáp án": truth_ret, "Phương pháp cũ": truth_ret, "Đa tác tử": found("return")},
    ])
    untracked = a[a.true_source.isin(["ad_untracked", "offline_event"])].amount_vnd.sum()
    return dict(o2o=o2o, by_kind=by_kind, recon=recon_eval, untracked=untracked, traceable=int(traceable.sum()))


def platform_compare(plan: pd.DataFrame) -> pd.DataFrame:
    """ROAS và CAC từng nền tảng: số nền tảng tự báo so với số sau đối soát (trả lời RQ4)."""
    if plan is None or not len(plan):
        return pd.DataFrame()
    g = plan.groupby("platform").agg(spend=("spend", "sum"), claimed=("claimed", "sum"),
                                     claimed_orders=("claimed_orders", "sum"), online_rev=("online_rev", "sum"),
                                     online_orders=("online_orders", "sum"), store_rev=("store_rev", "sum"),
                                     store_orders=("store_orders", "sum"))
    tot = g.sum().rename("Tổng")
    g = pd.concat([g, tot.to_frame().T])
    out = pd.DataFrame(index=g.index)
    out["Chi phí"] = g.spend
    out["Doanh thu tự báo"] = g.claimed
    out["Doanh thu trực tuyến sau đối soát"] = g.online_rev
    out["Doanh thu cửa hàng đã gán"] = g.store_rev
    out["ROAS tự báo"] = g.claimed / g.spend
    out["ROAS trực tuyến sau đối soát"] = g.online_rev / g.spend
    out["ROAS gộp O2O"] = (g.online_rev + g.store_rev) / g.spend
    out["Thay đổi ROAS (%)"] = (out["ROAS gộp O2O"] / out["ROAS tự báo"] - 1) * 100
    co = g.claimed_orders.where(g.claimed_orders > 0)
    vo = (g.online_orders + g.store_orders).where(lambda x: x > 0)
    out["CAC tự báo"] = g.spend / co
    out["CAC sau đối soát"] = g.spend / vo
    out["Thay đổi CAC (%)"] = (out["CAC sau đối soát"] / out["CAC tự báo"] - 1) * 100
    return out.reset_index(names="Nền tảng")
