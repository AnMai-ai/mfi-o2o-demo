"""
Ẩn danh hóa dữ liệu THẬT trước khi đưa lên GitHub / Streamlit Cloud.
CHẠY TRÊN MÁY CỦA BẠN. Dữ liệu gốc không rời khỏi máy.

Chuẩn bị:
  data/raw/ads/       file export ads gốc, ĐỔI TÊN theo mã tài khoản:
                      META_1.csv, META_2.csv, META_3.csv, TT_1.csv, GG_1.csv, GG_2.csv (hoặc .xlsx)
  data/raw/invoices/  hóa đơn PDF gốc (tên file tùy ý)

Bước 1 – ẩn danh ads + trích xuất hóa đơn ra bảng để bạn kiểm tra:
  python tools/anonymize.py ads
  python tools/anonymize.py invoices
     -> data/raw/invoices_extracted.csv  (SỐ GỐC, chỉ nằm trên máy; mở ra sửa/điền ô trống)

Bước 2 – tạo hóa đơn PDF đã ẩn danh từ bảng đã kiểm tra:
  python tools/anonymize.py render

Bước 3 – sinh phần dữ liệu còn thiếu (sao kê, POS, đơn online...) khớp với ads thật đã ẩn danh:
  python data_gen/generate.py --from-ads data/anon/ads --out data/semireal

Kết quả để commit: data/anon/  và  data/semireal/
KHÔNG commit: data/raw/  và  anon_key.json  (đã có trong .gitignore)

Cách ẩn danh:
  - Tên tài khoản -> mã (META_1...), tên chiến dịch -> BRANDX_<tài khoản>_<chủ đề>_<số>
  - Mọi số tiền (chi tiêu, giá trị chuyển đổi, hóa đơn) nhân với hệ số bí mật K (0,55–1,75)
  - Lượt hiển thị, click nhân cùng hệ số K  -> giữ nguyên CTR, CPC, ROAS, tỷ lệ giữa các kênh
  - Số hóa đơn được thay bằng số giả
  K lưu trong anon_key.json — chỉ bạn biết, dùng để quy đổi ngược khi cần.
"""
from __future__ import annotations

import csv
import io
import json
import random
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.ingestion import _pdf_text, _to_number, ingest_ads_file, parse_invoice_regex  # noqa: E402

RAW = ROOT / "data" / "raw"
ANON = ROOT / "data" / "anon"
KEYFILE = ROOT / "anon_key.json"
BRAND = "BRANDX"

THEMES = [("brand", "Brand"), ("search", "Search"), ("pmax", "PMax"), ("performance max", "PMax"),
          ("youtube", "YouTube"), ("yt", "YouTube"), ("retarget", "Retargeting"), ("remarketing", "Retargeting"),
          ("lead", "Lead"), ("awareness", "Awareness"), ("reach", "Awareness"), ("traffic", "Traffic"),
          ("conversion", "Conversion"), ("sales", "Conversion"), ("purchase", "Conversion"), ("kol", "KOL"),
          ("spark", "Spark"), ("live", "Live"), ("catalog", "Catalog"), ("dpa", "Catalog"), ("video", "Video"),
          ("launch", "Launch"), ("store", "StoreVisit")]


def load_key() -> dict:
    if KEYFILE.exists():
        return json.loads(KEYFILE.read_text(encoding="utf-8"))
    k = {"K": round(random.uniform(0.55, 1.75), 4), "campaigns": {}, "invoices": {}}
    KEYFILE.write_text(json.dumps(k, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã tạo {KEYFILE.name} (hệ số bí mật). ĐỪNG commit file này.")
    return k


def save_key(k: dict):
    KEYFILE.write_text(json.dumps(k, ensure_ascii=False, indent=2), encoding="utf-8")


def theme_of(name: str) -> str:
    n = name.lower()
    for kw, t in THEMES:
        if kw in n:
            return t
    return "Camp"


def cmd_ads():
    k = load_key()
    K = k["K"]
    src = RAW / "ads"
    dst = ANON / "ads"
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(list(src.glob("*.csv")) + list(src.glob("*.xlsx")) + list(src.glob("*.xls")))
    if not files:
        sys.exit(f"Không thấy file trong {src}")
    for f in files:
        recs, rep = ingest_ads_file(f.name, f.read_bytes())
        acc = f.stem
        print(f"{f.name}: nền tảng={rep['platform']} dòng={rep['rows_ok']}/{rep['rows_in']} "
              f"cột={rep['mapping']} lỗi={rep['errors'][:2]}")
        if not recs:
            continue
        cmap = k["campaigns"].setdefault(acc, {})
        for r in recs:
            if r.campaign_name not in cmap:
                t = theme_of(r.campaign_name)
                n = sum(1 for v in cmap.values() if f"_{t}_" in v) + 1
                cmap[r.campaign_name] = f"{BRAND}_{acc}_{t}_{n}"
        with (dst / f"{acc}.csv").open("w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow(["Account name", "Campaign name", "Day", "Amount spent (VND)", "Impressions",
                        "Link clicks", "Purchases conversion value"])
            for r in recs:
                w.writerow([f"{BRAND} - {acc}", cmap[r.campaign_name], r.date.isoformat(), round(r.spend * K),
                            round(r.impressions * K), round(r.clicks * K), round(r.platform_conv_value * K)])
    save_key(k)
    print(f"Xong -> {dst}")


GENERIC = {
    "invoice_no": [r"Invoice (?:number|no\.?|#|ID)\s*:?\s*([A-Z0-9-]{5,})", r"Số hóa đơn\s*:?\s*([A-Z0-9-]{5,})",
                   r"Transaction ID\s*:?\s*([A-Z0-9-]{5,})"],
    "account": [r"Account ID\s*:?\s*([\d-]{6,})", r"Customer ID\s*:?\s*([\d-]{6,})", r"Advertiser ID\s*:?\s*(\d{6,})"],
    "subtotal": [r"Subtotal[^\d\n]*([\d.,]+)", r"Tạm tính[^\d\n]*([\d.,]+)"],
    "vat": [r"(?:VAT|Tax|Thuế)[^\d\n]*(?:\d+%\)?)?[^\d\n]*([\d.,]+)\s*$"],
    "total": [r"Total(?: amount)?(?: due| paid)?[^\d\n]*([\d.,]+)", r"Tổng cộng[^\d\n]*([\d.,]+)"],
    "adjustment": [r"(?:Adjustment|Credit|Coupon|Promotion|Điều chỉnh)[^\n]*?(-?[\d.,]{4,})\s*$"],
}


def _first(pats, text):
    for p in pats:
        m = re.search(p, text, re.I | re.M)
        if m:
            return m.group(1)
    return ""


def cmd_invoices():
    src = RAW / "invoices"
    rows = []
    for f in sorted(src.glob("*.pdf")):
        text = _pdf_text(f.read_bytes())
        inv = parse_invoice_regex(text, f.name)
        if inv:
            d = inv.model_dump()
            rows.append({"file": f.name, "account_id": d["account_id"], "period": d["period"],
                         "invoice_no": d["invoice_no"], "ad_spend": d["ad_spend"], "adjustment": d["adjustment"],
                         "subtotal": d["subtotal"], "vat": d["vat"], "total": d["total"], "check": "ok"})
            continue
        g = {k: _first(v, text) for k, v in GENERIC.items()}
        per = re.search(r"(20\d{2})[-/.](\d{1,2})", text)
        rows.append({"file": f.name, "account_id": "", "period": f"{per.group(1)}-{int(per.group(2)):02d}" if per else "",
                     "invoice_no": g["invoice_no"],
                     "ad_spend": _to_number(g["subtotal"]) if g["subtotal"] else "",
                     "adjustment": _to_number(g["adjustment"]) if g["adjustment"] else 0,
                     "subtotal": _to_number(g["subtotal"]) if g["subtotal"] else "",
                     "vat": _to_number(g["vat"]) if g["vat"] else "",
                     "total": _to_number(g["total"]) if g["total"] else "",
                     "check": f"KIỂM TRA TAY (mã TK gốc: {g['account']})"})
    out = RAW / "invoices_extracted.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    bad = sum(r["check"] != "ok" for r in rows)
    print(f"Đã trích {len(rows)} hóa đơn -> {out}\n{bad} dòng cần bạn mở file kiểm tra / điền: account_id "
          f"(META_1...), period (YYYY-MM), các số tiền. Xong thì chạy: python tools/anonymize.py render")


def cmd_render():
    from data_gen.generate import draw_invoice
    k = load_key()
    K = k["K"]
    src = RAW / "invoices_extracted.csv"
    dst = ANON / "invoices"
    dst.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    plat = {"META": "meta", "TT": "tiktok", "GG": "google"}
    n = 0
    for r in rows:
        if not r["account_id"] or not r["period"] or not r["total"]:
            print("BỎ QUA (thiếu dữ liệu):", r["file"]); continue
        y, m = map(int, r["period"].split("-"))
        import calendar
        fake_no = k["invoices"].setdefault(r["invoice_no"] or r["file"], f"AN{y%100:02d}{m:02d}{random.randint(10000, 99999)}")
        s = lambda c: round(float(r[c] or 0) * K)  # noqa: E731
        ad, adj = s("ad_spend") or s("subtotal"), s("adjustment")
        sub = s("subtotal") or ad + adj
        inv = {"invoice_no": fake_no, "invoice_date": date(y + (m == 12), m % 12 + 1, 2),
               "account_id": r["account_id"], "account_name": f"{BRAND} - {r['account_id']}",
               "platform": plat.get(r["account_id"].split("_")[0], "meta"),
               "period_start": date(y, m, 1), "period_end": date(y, m, calendar.monthrange(y, m)[1]),
               "ad_spend": ad, "adjustment": adj, "adjustment_note": "Credit adjustment" if adj else "",
               "subtotal": sub, "vat": s("vat"), "total": s("total")}
        draw_invoice(dst / f"{r['account_id']}_{r['period']}.pdf", inv)
        n += 1
    save_key(k)
    print(f"Đã tạo {n} hóa đơn PDF ẩn danh -> {dst}")


if __name__ == "__main__":
    cmds = {"ads": cmd_ads, "invoices": cmd_invoices, "render": cmd_render}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__); sys.exit(1)
    cmds[sys.argv[1]]()
