"""
Financial Reconciliation Agent + pipeline rule-based đối chứng (baseline).

Luồng của agent:
  1. Phát hiện (detect): so khớp có dung sai + khớp mờ, sinh các ca chênh lệch kèm BẰNG CHỨNG.
  2. Chẩn đoán (diagnose): LLM đọc bằng chứng, phân loại nguyên nhân, giải thích, gợi ý xử lý.
     Đầu ra được kiểm bằng Pydantic; sai schema thì yêu cầu LLM tự sửa 1 lần (self-correction);
     vẫn lỗi hoặc không có key thì dùng bộ suy luận luật (heuristic) dự phòng.
  3. Ca có độ tin cậy thấp được đẩy sang hàng chờ con người duyệt (Human-in-the-Loop).

Baseline: khớp chính xác tuyệt đối (số tiền bằng nhau, mã khớp nguyên văn), không ngữ cảnh,
không phân loại nguyên nhân. Dùng để so sánh trong chương Đánh giá.
"""
from __future__ import annotations

import json
import re

import pandas as pd
from pydantic import ValidationError

from .llm import LLMClient
from .schemas import ERROR_LABEL_VI, Diagnosis, Discrepancy

HITL_THRESHOLD = 0.7


def tol(amount: float) -> float:
    """Dung sai làm tròn: tối đa(1.000đ, 0,01% số tiền)."""
    return max(1000.0, abs(amount) * 0.0001)


# =========================================================== 1. PHÁT HIỆN
def detect_cost(ads: pd.DataFrame, inv: pd.DataFrame, bank: pd.DataFrame,
                check_payments: bool = True) -> list[Discrepancy]:
    out: list[Discrepancy] = []
    rep = ads.groupby(["account_id", "period"])["spend"].sum()
    last_day = (ads[ads["date"].dt.is_month_end].groupby(["account_id", "period"])["spend"].sum())
    inv_idx = {(r.account_id, r.period): r for r in inv.itertuples()} if not inv.empty else {}

    # chênh lệch gộp theo tháng, để agent nhìn tháng liền kề
    diffs = {}
    for (acc, per), spend in rep.items():
        r = inv_idx.get((acc, per))
        if r is not None:
            diffs[(acc, per)] = r.subtotal - spend

    periods = sorted(ads["period"].unique())
    for (acc, per), spend in rep.items():
        key = f"{acc}|{per}"
        r = inv_idx.get((acc, per))
        if r is None:
            out.append(Discrepancy(case_id=f"C-{len(out)+1:03d}", flow="cost", key=key,
                                   detector="no_invoice", amount_diff=-spend,
                                   evidence={"report_spend": round(spend), "invoice": None}))
            continue
        d = r.subtotal - spend
        if abs(d) <= tol(spend):
            continue
        i = periods.index(per)
        prev_p = periods[i - 1] if i > 0 else None
        next_p = periods[i + 1] if i + 1 < len(periods) else None
        out.append(Discrepancy(
            case_id=f"C-{len(out)+1:03d}", flow="cost", key=key, detector="spend_vs_invoice",
            amount_diff=round(d),
            evidence={"report_spend": round(spend), "invoice_no": r.invoice_no,
                      "invoice_ad_spend_line": round(r.ad_spend), "invoice_adjustment_line": round(r.adjustment),
                      "invoice_subtotal": round(r.subtotal), "diff_subtotal_minus_report": round(d),
                      "diff_pct": round(d / spend * 100, 2),
                      "last_day_of_month_spend": round(last_day.get((acc, per), 0)),
                      "prev_month_diff": round(diffs[(acc, prev_p)]) if (acc, prev_p) in diffs else None,
                      "next_month_diff": round(diffs[(acc, next_p)]) if (acc, next_p) in diffs else None}))

    # ---- thanh toán: khớp mã hóa đơn trong nội dung chuyển khoản
    if not check_payments or inv.empty:
        return out
    debits = bank[bank["debit"] > 0]
    for r in inv.itertuples():
        key = f"{r.account_id}|{r.period}"
        pays = debits[debits["description"].str.contains(re.escape(r.invoice_no), na=False)]
        if pays.empty:
            out.append(Discrepancy(case_id=f"C-{len(out)+1:03d}", flow="cost", key=key, detector="no_payment",
                                   amount_diff=-r.total,
                                   evidence={"invoice_no": r.invoice_no, "invoice_total": round(r.total),
                                             "payments_found": 0}))
        elif len(pays) > 1:
            out.append(Discrepancy(case_id=f"C-{len(out)+1:03d}", flow="cost", key=key, detector="multi_payment",
                                   amount_diff=round(pays["debit"].sum() - r.total),
                                   evidence={"invoice_no": r.invoice_no, "invoice_total": round(r.total),
                                             "payments": pays[["date", "debit", "description", "ref"]]
                                             .astype(str).to_dict("records")}))
        else:
            p = pays.iloc[0]
            d = p["debit"] - r.total
            if abs(d) > tol(r.total):
                out.append(Discrepancy(case_id=f"C-{len(out)+1:03d}", flow="cost", key=key,
                                       detector="payment_amount", amount_diff=round(d),
                                       evidence={"invoice_no": r.invoice_no, "invoice_total": round(r.total),
                                                 "paid": round(p["debit"]), "diff": round(d),
                                                 "diff_pct": round(d / r.total * 100, 3),
                                                 "bank_description": p["description"]}))
    return out


CODE_RE = re.compile(r"\b(BX\d{12})\b")


def detect_revenue(pos: pd.DataFrame, bank: pd.DataFrame, fuzzy: bool = True) -> list[Discrepancy]:
    out: list[Discrepancy] = []
    qr = pos[pos["payment_method"] == "VietQR"].copy()
    cr = bank[(bank["credit"] > 0) & bank["description"].str.startswith("VIETQR", na=False)].copy()
    cr["code"] = cr["description"].str.extract(CODE_RE, expand=False)
    by_code = {c: i for i, c in cr["code"].dropna().items()}
    used_bank, matched = set(), {}
    for t in qr.itertuples():
        i = by_code.get(t.order_code)
        if i is not None:
            matched[t.txn_id] = i; used_bank.add(i)
    if fuzzy:  # vòng 2: tiền về thiếu mã -> khớp theo cửa hàng + ngày + số tiền
        free = cr[~cr.index.isin(used_bank) & cr["code"].isna()]
        for t in qr[~qr["txn_id"].isin(matched)].itertuples():
            cand = free[(free["date"] == t.date) & (free["credit"] == t.amount)
                        & free["description"].str.contains(t.store, na=False) & ~free.index.isin(used_bank)]
            if len(cand) >= 1:
                i = cand.index[0]
                matched[t.txn_id] = i; used_bank.add(i)
    for t in qr.itertuples():
        if t.txn_id not in matched:
            out.append(Discrepancy(case_id=f"R-{len(out)+1:03d}", flow="revenue", key=t.txn_id,
                                   detector="pos_without_settlement", amount_diff=-t.amount,
                                   evidence={"txn_id": t.txn_id, "date": str(t.date), "store": t.store,
                                             "amount": t.amount, "order_code": t.order_code}))
        else:
            b = cr.loc[matched[t.txn_id]]
            d = b["credit"] - t.amount
            if abs(d) > 0:
                out.append(Discrepancy(case_id=f"R-{len(out)+1:03d}", flow="revenue", key=t.txn_id,
                                       detector="settlement_amount", amount_diff=d,
                                       evidence={"txn_id": t.txn_id, "pos_amount": t.amount,
                                                 "bank_credit": b["credit"], "bank_description": b["description"]}))
    for i, b in cr[~cr.index.isin(used_bank)].iterrows():
        key = b["code"] if isinstance(b["code"], str) else b["ref"]
        out.append(Discrepancy(case_id=f"R-{len(out)+1:03d}", flow="revenue", key=key,
                               detector="settlement_without_pos", amount_diff=b["credit"],
                               evidence={"date": str(b["date"]), "credit": b["credit"],
                                         "bank_description": b["description"], "ref": b["ref"]}))
    return out


# =========================================================== 2. CHẨN ĐOÁN
def heuristic_diagnose(d: Discrepancy) -> Diagnosis:
    e, det = d.evidence, d.detector
    if det == "no_invoice":
        return Diagnosis(case_id=d.case_id, error_type="MISSING_INVOICE", confidence=0.95,
                         explanation=f"Có chi tiêu {e['report_spend']:,.0f}đ trên báo cáo nhưng không tìm thấy hóa đơn của kỳ này.",
                         suggested_action="Tải hóa đơn từ trang Billing của nền tảng hoặc liên hệ đại diện nền tảng.")
    if det == "spend_vs_invoice":
        diff, adj = e["diff_subtotal_minus_report"], e["invoice_adjustment_line"]
        t = tol(e["report_spend"])
        if adj and abs(diff - adj) <= t:
            return Diagnosis(case_id=d.case_id, error_type="CREDIT_ADJUSTMENT", confidence=0.9,
                             explanation=f"Chênh lệch {diff:,.0f}đ trùng khớp với dòng điều chỉnh tín dụng {adj:,.0f}đ trên hóa đơn.",
                             suggested_action="Ghi nhận khoản giảm trừ, không cần xử lý thêm.")
        for nb in ("prev_month_diff", "next_month_diff"):
            v = e.get(nb)
            if v is not None and v * diff < 0 and abs(v + diff) <= max(t * 3, abs(diff) * 0.02):
                return Diagnosis(case_id=d.case_id, error_type="PERIOD_CUTOFF", confidence=0.8,
                                 explanation=f"Chênh lệch {diff:,.0f}đ bù trừ gần đúng với tháng liền kề ({v:,.0f}đ): chi tiêu cuối kỳ bị ghi sang kỳ khác.",
                                 suggested_action="Đối soát theo quý hoặc điều chỉnh bút toán dồn tích giữa hai kỳ.")
        return Diagnosis(case_id=d.case_id, error_type="UNEXPLAINED_VARIANCE", confidence=0.5,
                         explanation=f"Hóa đơn lệch {diff:,.0f}đ ({e['diff_pct']}%) so với báo cáo, không có dòng điều chỉnh và không bù trừ với tháng liền kề.",
                         suggested_action="Chuyển kế toán kiểm tra; mở ticket với nền tảng nếu bị tính thừa.")
    if det == "no_payment":
        return Diagnosis(case_id=d.case_id, error_type="MISSING_PAYMENT", confidence=0.9,
                         explanation=f"Không thấy khoản chi nào trên sao kê ghi mã hóa đơn {e['invoice_no']}.",
                         suggested_action="Kiểm tra lịch thanh toán, tránh bị nền tảng khóa tài khoản do nợ.")
    if det == "multi_payment":
        return Diagnosis(case_id=d.case_id, error_type="DUPLICATE_PAYMENT", confidence=0.9,
                         explanation=f"Hóa đơn {e['invoice_no']} được thanh toán {len(e['payments'])} lần.",
                         suggested_action="Yêu cầu nền tảng hoàn tiền hoặc cấn trừ vào kỳ sau.")
    if det == "payment_amount":
        fee_kw = any(k in e["bank_description"].upper() for k in ("PHI", "FEE", "QUOC TE"))
        ok = fee_kw and 0 < e["diff_pct"] < 1
        return Diagnosis(case_id=d.case_id, error_type="BANK_FEE", confidence=0.85 if ok else 0.55,
                         explanation=f"Số tiền chi lệch {e['diff']:,.0f}đ ({e['diff_pct']}%)" +
                                     (", nội dung chuyển khoản có ghi phí chuyển tiền." if fee_kw else "."),
                         suggested_action="Hạch toán phần chênh vào chi phí ngân hàng.")
    if det == "pos_without_settlement":
        return Diagnosis(case_id=d.case_id, error_type="MISSING_SETTLEMENT", confidence=0.85,
                         explanation=f"Giao dịch VietQR {e['txn_id']} ({e['amount']:,.0f}đ) không có tiền về tương ứng.",
                         suggested_action="Đối chiếu với cửa hàng; có thể khách chưa chuyển hoặc thu ngân ghi sai phương thức.")
    if det == "settlement_amount":
        return Diagnosis(case_id=d.case_id, error_type="SETTLEMENT_AMOUNT_MISMATCH", confidence=0.85,
                         explanation=f"Tiền về {e['bank_credit']:,.0f}đ khác số tiền POS {e['pos_amount']:,.0f}đ.",
                         suggested_action="Kiểm tra khuyến mãi nhập tay hoặc khách chuyển thiếu.")
    return Diagnosis(case_id=d.case_id, error_type="UNRECORDED_SALE", confidence=0.8,
                     explanation=f"Có tiền về {e.get('credit', 0):,.0f}đ qua VietQR nhưng không có giao dịch POS tương ứng.",
                     suggested_action="Yêu cầu cửa hàng bổ sung hóa đơn bán hàng.")


SYSTEM_DIAG = """Bạn là Financial Reconciliation Agent cho phòng tài chính - marketing.
Mỗi ca chênh lệch có trường "detector" (luật đã phát hiện) và "evidence" (bằng chứng số liệu).
Hãy suy luận nguyên nhân gốc và chọn ĐÚNG MỘT error_type trong danh sách:
{types}
Gợi ý suy luận:
- Hóa đơn có dòng điều chỉnh mà chênh lệch ≈ dòng đó -> CREDIT_ADJUSTMENT.
- Chênh lệch tháng này bù trừ gần hết với tháng liền kề (ngược dấu, độ lớn gần bằng) -> PERIOD_CUTOFF.
- Lệch hóa đơn mà không có bằng chứng giải thích -> UNEXPLAINED_VARIANCE, confidence thấp (<0.6).
- Không có hóa đơn -> MISSING_INVOICE; không có thanh toán -> MISSING_PAYMENT; trả nhiều lần -> DUPLICATE_PAYMENT.
- Thanh toán lệch nhỏ (<1%) kèm chữ PHI/FEE -> BANK_FEE.
- Luồng doanh thu: POS không có tiền về -> MISSING_SETTLEMENT; tiền về lệch -> SETTLEMENT_AMOUNT_MISMATCH;
  tiền về không có POS -> UNRECORDED_SALE.
Trả về DUY NHẤT JSON: {{"diagnoses": [{{"case_id": str, "error_type": str, "confidence": 0-1,
"explanation": "1-2 câu tiếng Việt có dẫn số liệu", "suggested_action": "1 câu tiếng Việt"}}]}}"""


def _diagnose_chunk(chunk: list[Discrepancy], llm: LLMClient, system: str) -> tuple[dict, dict]:
    result, source = {}, {}
    payload = [{"case_id": c.case_id, "flow": c.flow, "key": c.key, "detector": c.detector,
                "amount_diff": c.amount_diff, "evidence": c.evidence} for c in chunk]
    user = json.dumps(payload, ensure_ascii=False, default=str)
    pending = {c.case_id for c in chunk}
    err_note = ""
    for attempt in range(2):
        try:
            data = llm.chat_json(system, user + err_note)
            items = data.get("diagnoses", data) if isinstance(data, dict) else data
            bad = []
            for it in items:
                try:
                    dg = Diagnosis(**it)
                    if dg.case_id in pending:
                        result[dg.case_id] = dg
                        source[dg.case_id] = "llm" if attempt == 0 else "llm_self_corrected"
                        pending.discard(dg.case_id)
                except ValidationError as ve:
                    bad.append(f"{it.get('case_id')}: {str(ve).splitlines()[0]}")
            if not pending:
                break
            err_note = ("\n\nLần trả lời trước bị lỗi/thiếu ở các ca: " + "; ".join(bad[:10]) +
                        f". Còn thiếu: {sorted(pending)}. Chỉ trả lại các ca này, đúng schema.")
            llm.stats.retries += 1
        except Exception as ex:  # noqa: BLE001
            err_note = f"\n\nLần trước lỗi: {str(ex)[:200]}. Trả về đúng JSON."
            llm.stats.retries += 1
    for c in chunk:
        if c.case_id in pending:
            result[c.case_id] = heuristic_diagnose(c)
            source[c.case_id] = "fallback_rule"
    return result, source


def llm_diagnose(cases: list[Discrepancy], llm: LLMClient, batch: int = 6) -> tuple[dict, dict]:
    """Trả về ({case_id: Diagnosis}, {case_id: nguồn}). Các lô chạy SONG SONG; ca LLM không xử lý được -> heuristic."""
    from concurrent.futures import ThreadPoolExecutor
    types = "\n".join(f"- {k}: {v}" for k, v in ERROR_LABEL_VI.items())
    system = SYSTEM_DIAG.format(types=types)
    chunks = [cases[s:s + batch] for s in range(0, len(cases), batch)]
    result, source = {}, {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for r, s_ in ex.map(lambda ch: _diagnose_chunk(ch, llm, system), chunks):
            result.update(r); source.update(s_)
    return result, source


def diagnose(cases: list[Discrepancy], llm: LLMClient | None) -> pd.DataFrame:
    if llm and llm.enabled and cases:
        dmap, src = llm_diagnose(cases, llm)
    else:
        dmap = {c.case_id: heuristic_diagnose(c) for c in cases}
        src = {c.case_id: "rule_reasoner" for c in cases}
    rows = []
    for c in cases:
        dg = dmap[c.case_id]
        rows.append({"case_id": c.case_id, "flow": c.flow, "key": c.key, "detector": c.detector,
                     "amount_diff": c.amount_diff, "error_type": dg.error_type,
                     "label_vi": ERROR_LABEL_VI[dg.error_type], "confidence": dg.confidence,
                     "explanation": dg.explanation, "suggested_action": dg.suggested_action,
                     "source": src[c.case_id],
                     "needs_review": dg.confidence < HITL_THRESHOLD or dg.error_type == "UNEXPLAINED_VARIANCE",
                     "evidence": json.dumps(c.evidence, ensure_ascii=False, default=str)})
    return pd.DataFrame(rows)


# =========================================================== BASELINE
def baseline(ads: pd.DataFrame, inv: pd.DataFrame, bank: pd.DataFrame, pos: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rep = ads.groupby(["account_id", "period"])["spend"].sum()
    inv_idx = {(r.account_id, r.period): r for r in inv.itertuples()}
    for (acc, per), spend in rep.items():
        r = inv_idx.get((acc, per))
        if r is None:
            rows.append(("cost", f"{acc}|{per}", "MISSING_INVOICE"))
        elif r.subtotal != spend:
            rows.append(("cost", f"{acc}|{per}", "MISMATCH"))
    debits = bank[bank["debit"] > 0]
    for r in inv.itertuples():
        exact = debits[(debits["debit"] == r.total) & debits["description"].str.contains(r.invoice_no, regex=False)]
        if len(exact) == 0:
            rows.append(("cost", f"{r.account_id}|{r.period}", "MISSING_PAYMENT"))
        elif len(exact) > 1:
            rows.append(("cost", f"{r.account_id}|{r.period}", "MISMATCH"))
    for d in detect_revenue(pos, bank, fuzzy=False):
        t = {"pos_without_settlement": "MISSING_SETTLEMENT", "settlement_without_pos": "UNRECORDED_SALE",
             "settlement_amount": "MISMATCH"}[d.detector]
        rows.append(("revenue", d.key, t))
    return pd.DataFrame(rows, columns=["flow", "key", "error_type"])
