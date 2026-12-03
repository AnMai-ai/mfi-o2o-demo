"""
Data Ingestion Agent.

- Đọc file export ads của Meta / TikTok / Google (CSV hoặc Excel), tự dò dòng header,
  ánh xạ tên cột (tiếng Anh + tiếng Việt), chuẩn hóa số và ngày, kiểm tra bằng Pydantic.
- Đọc hóa đơn PDF: regex trước, nếu không ra thì nhờ LLM trích xuất (nếu có key).
- Đọc sao kê, đơn online, POS, lead, voucher.
Mọi dòng lỗi được ghi lại thay vì làm hỏng cả luồng.
"""
from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import pdfplumber
from pydantic import ValidationError

from .llm import LLMClient
from .schemas import AdsRecord, Invoice

# ------------------------------------------------------------------ ánh xạ cột
ALIASES = {
    "date": ["day", "date", "by day", "ngày", "reporting starts", "bắt đầu báo cáo", "stat time day"],
    "campaign_name": ["campaign name", "campaign", "tên chiến dịch", "chiến dịch"],
    "account_name": ["account name", "account", "tên tài khoản", "tài khoản", "advertiser name"],
    "spend": ["amount spent (vnd)", "amount spent", "cost", "spend", "số tiền đã chi tiêu (vnd)",
              "số tiền đã chi tiêu", "chi phí", "total cost"],
    "impressions": ["impressions", "impression", "impr.", "lượt hiển thị"],
    "clicks": ["link clicks", "clicks (destination)", "clicks", "clicks (all)", "lượt click vào liên kết",
               "lượt nhấp", "số lần nhấp"],
    "platform_conv_value": ["purchases conversion value", "purchase value", "conv. value", "conversion value",
                            "total purchase value", "giá trị chuyển đổi mua hàng", "giá trị chuyển đổi",
                            "total complete payment value"],
}
PLATFORM_HINTS = {
    "meta": ["amount spent", "link clicks", "purchases conversion value", "số tiền đã chi tiêu"],
    "tiktok": ["by day", "clicks (destination)", "impression", "stat time day", "advertiser name"],
    "google": ["impr.", "conv. value", "currency code"],
}


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s).replace("\ufeff", "")).strip().lower()


def _to_number(v) -> float:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace("₫", "").replace("VND", "").replace(" ", "")
    if s in ("", "--", "-"):
        return 0.0
    # 1,234,567.00  |  1.234.567  |  1.234.567,50
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    return float(s)


def _to_date(v):
    if isinstance(v, (datetime, pd.Timestamp)):
        return v.date()
    s = str(v).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%b %d, %Y", "%Y%m%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return pd.to_datetime(s, dayfirst=False).date()


def _read_raw(name: str, data: bytes) -> pd.DataFrame:
    """Đọc toàn bộ dưới dạng chuỗi, không giả định dòng header."""
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data), header=None, dtype=str)
    import csv
    text = data.decode("utf-8-sig", errors="replace")
    sep = "\t" if text.count("\t") > text.count(",") else ","
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=sep) if any(c.strip() for c in r)]
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)


def _find_header(raw: pd.DataFrame) -> int:
    known = {a for v in ALIASES.values() for a in v}
    best, best_i = 0, 0
    for i in range(min(15, len(raw))):
        score = sum(_norm(c) in known for c in raw.iloc[i].tolist())
        if score > best:
            best, best_i = score, i
    return best_i


def detect_platform(cols: list[str], filename: str) -> str:
    fn = filename.lower()
    for p, keys in [("meta", ["meta", "facebook", "fb"]), ("tiktok", ["tiktok", "tt_"]),
                    ("google", ["google", "gg_", "adwords"])]:
        if any(k in fn for k in keys):
            return p
    ncols = [_norm(c) for c in cols]
    scores = {p: sum(any(h == c or h in c for c in ncols) for h in hs) for p, hs in PLATFORM_HINTS.items()}
    p = max(scores, key=scores.get)
    return p if scores[p] > 0 else "unknown"


def map_columns(cols: list[str]) -> dict:
    mapping = {}
    for c in cols:
        nc = _norm(c)
        for field, al in ALIASES.items():
            if field not in mapping.values() and nc in al:
                mapping[c] = field
                break
    return mapping


def ingest_ads_file(name: str, data: bytes, account_id: str | None = None) -> tuple[list[AdsRecord], dict]:
    raw = _read_raw(name, data)
    h = _find_header(raw)
    df = raw.iloc[h + 1:].copy()
    df.columns = [str(c) for c in raw.iloc[h].tolist()]
    mapping = map_columns(list(df.columns))
    platform = detect_platform(list(df.columns), name)
    acc = account_id or Path(name).stem
    report = {"file": name, "platform": platform, "account_id": acc, "header_row": h,
              "mapping": mapping, "rows_in": len(df), "rows_ok": 0, "errors": []}
    missing = [f for f in ("date", "campaign_name", "spend") if f not in mapping.values()]
    if missing:
        report["errors"].append(f"Thiếu cột bắt buộc: {missing}. Cột có: {list(df.columns)}")
        return [], report
    inv = {v: k for k, v in mapping.items()}
    out = []
    for idx, row in df.iterrows():
        first = _norm(row.iloc[0])
        if first.startswith("total") or first.startswith("tổng") or first in ("", "nan"):
            continue
        try:
            rec = AdsRecord(
                platform=platform, account_id=acc,
                campaign_name=str(row[inv["campaign_name"]]).strip(),
                date=_to_date(row[inv["date"]]),
                spend=_to_number(row[inv["spend"]]),
                impressions=int(_to_number(row[inv["impressions"]])) if "impressions" in inv else 0,
                clicks=int(_to_number(row[inv["clicks"]])) if "clicks" in inv else 0,
                platform_conv_value=_to_number(row[inv["platform_conv_value"]]) if "platform_conv_value" in inv else 0,
            )
            out.append(rec)
        except (ValidationError, ValueError, TypeError) as e:
            if len(report["errors"]) < 20:
                report["errors"].append(f"Dòng {idx + 1}: {str(e).splitlines()[0][:160]}")
    report["rows_ok"] = len(out)
    report["rows_failed"] = report["rows_in"] - len(out)
    return out, report


# ------------------------------------------------------------------ hóa đơn PDF
def _pdf_text(data: bytes) -> str:
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)


def _grab(pattern: str, text: str):
    m = re.search(pattern, text, re.I | re.M)
    return m.group(1).strip() if m else None


def parse_invoice_regex(text: str, fname: str) -> Invoice | None:
    inv_no = _grab(r"Invoice (?:number|no\.?|#)\s*:?\s*([A-Z0-9-]+)", text)
    acc = _grab(r"Account ID\s*:?\s*([A-Za-z0-9_-]+)", text)
    per = _grab(r"Billing period\s*:?\s*(\d{4}-\d{2})-\d{2}", text)
    ad = _grab(r"ad spend\s+(-?[\d,\.]+)", text)
    adj = _grab(r"(?:Credit adjustment|Adjustment)[^\n]*?\s(-[\d,\.]+)\s*$", text)
    sub = _grab(r"^Subtotal\s+(-?[\d,\.]+)", text)
    vat = _grab(r"VAT[^\n]*?\s(-?[\d,\.]+)\s*$", text)
    tot = _grab(r"Total amount due\s+(-?[\d,\.]+)", text)
    if not all([inv_no, acc, per, sub, tot]):
        return None
    return Invoice(invoice_no=inv_no, account_id=acc, period=per,
                   ad_spend=_to_number(ad) if ad else _to_number(sub),
                   adjustment=_to_number(adj) if adj else 0,
                   subtotal=_to_number(sub), vat=_to_number(vat) if vat else 0,
                   total=_to_number(tot), source_file=fname, extraction="regex")


INVOICE_PROMPT = """Bạn là agent trích xuất hóa đơn quảng cáo. Từ văn bản hóa đơn, trả về DUY NHẤT một JSON:
{"invoice_no": str, "account_id": str, "period": "YYYY-MM", "ad_spend": number,
 "adjustment": number (âm nếu là khoản giảm, 0 nếu không có), "subtotal": number, "vat": number, "total": number}
Số tiền là số thuần (không dấu phẩy). Nếu không chắc account_id thì dùng gợi ý từ tên file."""


def parse_invoice_llm(text: str, fname: str, llm: LLMClient) -> Invoice | None:
    last_err = ""
    for attempt in range(2):
        user = f"Tên file: {fname}\n\nVăn bản hóa đơn:\n{text[:6000]}"
        if last_err:
            user += f"\n\nLần trước JSON không hợp lệ: {last_err}. Hãy sửa lại."
            llm.stats.retries += 1
        try:
            d = llm.chat_json(INVOICE_PROMPT, user)
            return Invoice(**d, source_file=fname, extraction="llm")
        except Exception as e:  # noqa: BLE001
            last_err = str(e)[:300]
    return None


def ingest_invoice_pdf(name: str, data: bytes, llm: LLMClient | None = None) -> tuple[Invoice | None, dict]:
    rep = {"file": name, "method": None, "error": None}
    try:
        text = _pdf_text(data)
    except Exception as e:  # noqa: BLE001
        rep["error"] = f"Không đọc được PDF: {e}"
        return None, rep
    inv = parse_invoice_regex(text, name)
    if inv:
        rep["method"] = "regex"
        return inv, rep
    if llm and llm.enabled:
        inv = parse_invoice_llm(text, name, llm)
        if inv:
            rep["method"] = "llm"
            return inv, rep
    rep["error"] = "Không trích xuất được (regex thất bại" + ("" if llm and llm.enabled else ", chưa bật LLM") + ")"
    return None, rep


# ------------------------------------------------------------------ bảng phụ
def read_table(data: bytes | str | Path) -> pd.DataFrame:
    if isinstance(data, (str, Path)):
        return pd.read_csv(data, dtype={"phone": str, "voucher_code": str, "order_code": str})
    return pd.read_csv(io.BytesIO(data), dtype={"phone": str, "voucher_code": str, "order_code": str})


def ads_to_frame(records: list[AdsRecord]) -> pd.DataFrame:
    df = pd.DataFrame([r.model_dump() for r in records])
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df["period"] = df["date"].dt.strftime("%Y-%m")
    return df


def invoices_to_frame(invs: list[Invoice]) -> pd.DataFrame:
    return pd.DataFrame([i.model_dump() for i in invs])
