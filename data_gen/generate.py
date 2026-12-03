"""
Sinh bộ dữ liệu giả lập cho demo MFI-O2O.

Mô phỏng một thương hiệu tai nghe cao cấp ("BRANDX") với 6 tài khoản quảng cáo
(3 Meta, 1 TikTok, 2 Google) trong 12 tháng, kèm:
  - file export báo cáo ads theo đúng định dạng từng nền tảng (header khác nhau)
  - hóa đơn PDF hàng tháng cho từng tài khoản
  - sao kê ngân hàng (chi trả hóa đơn + tiền về qua VietQR)
  - đơn online (website / sàn) có UTM, giao dịch POS cửa hàng, danh sách lead
  - bảng đáp án ground_truth.csv cho các sai lệch được cài sẵn

Chạy:  python data_gen/generate.py  [--out data/sample] [--seed 42]
"""
from __future__ import annotations

import argparse
import calendar
import csv
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

START = date(2025, 12, 1)
END = date(2026, 11, 30)
BRAND = "BRANDX"
VAT = 0.10


@dataclass
class Account:
    account_id: str
    platform: str          # meta | tiktok | google
    name: str
    base_daily: float      # VND / ngày cho cả tài khoản
    inflate: float         # hệ số thổi phồng doanh thu nền tảng tự báo cáo
    campaigns: list = field(default_factory=list)


ACCOUNTS = [
    Account("META_1", "meta", f"{BRAND} VN - Meta Prospecting", 9_500_000, 1.55),
    Account("META_2", "meta", f"{BRAND} VN - Meta Retargeting", 6_000_000, 1.70),
    Account("META_3", "meta", f"{BRAND} VN - Meta Lead Ads", 4_500_000, 1.40),
    Account("TT_1", "tiktok", f"{BRAND} VN - TikTok", 7_000_000, 1.85),
    Account("GG_1", "google", f"{BRAND} VN - Google Search", 8_000_000, 1.20),
    Account("GG_2", "google", f"{BRAND} VN - Google PMax/YouTube", 6_500_000, 1.45),
]

CAMPAIGN_THEMES = {
    "meta": ["QC45_Launch", "Ultra_Earbuds", "Always_On", "Lead_Store_Visit"],
    "tiktok": ["Spark_Ads_KOL", "Live_Shopping", "Ultra_Earbuds"],
    "google": ["Brand_Search", "Generic_Headphones", "PMax_All", "YouTube_Awareness"],
}
CPM = {"meta": 45_000, "tiktok": 30_000, "google": 60_000}
CTR = {"meta": 0.012, "tiktok": 0.009, "google": 0.035}

STORES = ["STORE_HCM_Q1", "STORE_HCM_Q7", "STORE_HN_HK"]
PRODUCTS = [("QC Ultra Headphones", 10_990_000), ("QC Headphones", 7_490_000),
            ("QC Ultra Earbuds", 7_990_000), ("QC Earbuds II", 5_490_000),
            ("SoundLink Flex", 3_490_000), ("SoundLink Max", 9_990_000)]


def season(d: date) -> float:
    m = {12: 1.25, 1: 1.45, 2: 0.95, 3: 0.85, 4: 0.9, 5: 0.95, 6: 1.1,
         7: 0.9, 8: 0.95, 9: 1.1, 10: 1.05, 11: 1.4}[d.month]
    if (d.month, d.day) in {(6, 6), (9, 9), (10, 10), (11, 11), (12, 12)}:
        m *= 1.8
    if d.month == 11 and 24 <= d.day <= 30:   # Black Friday
        m *= 1.5
    return m


def months():
    d = START
    while d <= END:
        yield d.year, d.month
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def daterange(a: date, b: date):
    for i in range((b - a).days + 1):
        yield a + timedelta(i)


def phone(rng: random.Random) -> str:
    return "09" + "".join(str(rng.randint(0, 9)) for _ in range(8))


def vnd(x: float) -> int:
    return int(round(x))


# --------------------------------------------------------------------------- ads
def build_campaigns(rng: random.Random):
    for acc in ACCOUNTS:
        themes = CAMPAIGN_THEMES[acc.platform]
        k = 3 if acc.platform == "tiktok" else rng.choice([3, 4])
        for i, t in enumerate(themes[:k]):
            cid = f"{acc.account_id}_C{i+1}"
            acc.campaigns.append({
                "campaign_id": cid,
                "campaign_name": f"{BRAND}_{acc.account_id}_{t}",
                "weight": rng.uniform(0.6, 1.4),
                "voucher": f"{BRAND[:2]}{acc.account_id.replace('_', '')}{i+1}",
            })


def gen_ads(rng: random.Random, np_rng):
    rows = []
    for acc in ACCOUNTS:
        wsum = sum(c["weight"] for c in acc.campaigns)
        for d in daterange(START, END):
            for c in acc.campaigns:
                spend = acc.base_daily * season(d) * c["weight"] / wsum * np_rng.lognormal(0, 0.18)
                spend = vnd(spend)
                imp = int(spend / CPM[acc.platform] * 1000 * np_rng.uniform(0.85, 1.15))
                clk = int(imp * CTR[acc.platform] * np_rng.uniform(0.8, 1.2))
                rows.append({"account": acc, "campaign": c, "date": d,
                             "spend": spend, "impressions": imp, "clicks": clk})
    return rows


def write_ads_exports(rows, out: Path, platform_value: dict):
    """Mỗi tài khoản một file, header theo kiểu export của từng nền tảng."""
    ads_dir = out / "ads"
    ads_dir.mkdir(parents=True, exist_ok=True)
    by_acc = {}
    for r in rows:
        by_acc.setdefault(r["account"].account_id, []).append(r)
    for acc_id, rs in by_acc.items():
        acc = rs[0]["account"]
        path = ads_dir / f"{acc_id}.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if acc.platform == "meta":
                w.writerow(["Account name", "Campaign name", "Day", "Amount spent (VND)",
                            "Impressions", "Link clicks", "Purchases conversion value"])
                for r in rs:
                    pv = platform_value.get((r["campaign"]["campaign_id"], r["date"]), 0)
                    w.writerow([acc.name, r["campaign"]["campaign_name"], r["date"].isoformat(),
                                r["spend"], r["impressions"], r["clicks"], vnd(pv)])
            elif acc.platform == "tiktok":
                w.writerow(["Campaign name", "By Day", "Cost", "Impression",
                            "Clicks (Destination)", "Purchase value"])
                for r in rs:
                    pv = platform_value.get((r["campaign"]["campaign_id"], r["date"]), 0)
                    w.writerow([r["campaign"]["campaign_name"], r["date"].strftime("%Y/%m/%d"),
                                f"{r['spend']:.2f}", r["impressions"], r["clicks"], f"{pv:.2f}"])
            else:  # google: 2 dòng tiêu đề + số có dấu phẩy + dòng Total
                w.writerow(["Campaign report"])
                w.writerow([f"{START.strftime('%B %-d, %Y')} - {END.strftime('%B %-d, %Y')}"])
                w.writerow(["Day", "Account", "Campaign", "Currency code", "Cost",
                            "Impr.", "Clicks", "Conv. value"])
                tot = 0
                for r in rs:
                    pv = platform_value.get((r["campaign"]["campaign_id"], r["date"]), 0)
                    tot += r["spend"]
                    w.writerow([r["date"].isoformat(), acc.name, r["campaign"]["campaign_name"], "VND",
                                f"{r['spend']:,.2f}", f"{r['impressions']:,}", f"{r['clicks']:,}",
                                f"{pv:,.2f}"])
                w.writerow(["Total: Account", "", "", "VND", f"{tot:,.2f}", "", "", ""])


# ----------------------------------------------------------------------- invoices
def draw_invoice(path: Path, inv: dict):
    c = canvas.Canvas(str(path), pagesize=A4)
    W, H = A4
    y = H - 60
    issuer = {"meta": "Meta Platforms Ireland Ltd. (simulated)",
              "tiktok": "TikTok Pte. Ltd. (simulated)",
              "google": "Google Asia Pacific Pte. Ltd. (simulated)"}[inv["platform"]]
    c.setFont("Helvetica-Bold", 16); c.drawString(50, y, "TAX INVOICE"); y -= 22
    c.setFont("Helvetica", 10); c.drawString(50, y, issuer); y -= 30
    lines = [("Invoice number", inv["invoice_no"]),
             ("Invoice date", inv["invoice_date"].isoformat()),
             ("Account ID", inv["account_id"]),
             ("Account name", inv["account_name"]),
             ("Billing period", f"{inv['period_start'].isoformat()} to {inv['period_end'].isoformat()}"),
             ("Currency", "VND")]
    for k, v in lines:
        c.drawString(50, y, f"{k}:"); c.drawString(180, y, str(v)); y -= 16
    y -= 16
    c.setFont("Helvetica-Bold", 10)
    c.drawString(50, y, "Description"); c.drawRightString(540, y, "Amount (VND)"); y -= 6
    c.line(50, y, 540, y); y -= 16
    c.setFont("Helvetica", 10)
    items = [("Advertising services - ad spend", inv["ad_spend"])]
    if inv["adjustment"]:
        items.append((inv["adjustment_note"], inv["adjustment"]))
    for d, a in items:
        c.drawString(50, y, d); c.drawRightString(540, y, f"{a:,.0f}"); y -= 16
    c.line(50, y + 6, 540, y + 6); y -= 6
    for k, v in [("Subtotal", inv["subtotal"]), (f"VAT ({int(VAT*100)}%)", inv["vat"]),
                 ("Total amount due", inv["total"])]:
        c.setFont("Helvetica-Bold" if k.startswith("Total") else "Helvetica", 10)
        c.drawString(330, y, k); c.drawRightString(540, y, f"{v:,.0f}"); y -= 16
    y -= 30
    c.setFont("Helvetica-Oblique", 8)
    c.drawString(50, y, "Simulated invoice generated for academic demo purposes. Not a real document.")
    c.save()


# ----------------------------------------------------------------------- main gen
def load_real_ads(ads_dir: Path):
    """Chế độ bán thực: dùng file ads THẬT đã ẩn danh (tools/anonymize.py) thay cho ads giả lập."""
    global START, END
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from core.ingestion import ingest_ads_file
    ACCOUNTS.clear()
    rows = []
    inflate = {"meta": 1.5, "tiktok": 1.8, "google": 1.25, "unknown": 1.3}
    for f in sorted(list(ads_dir.glob("*.csv")) + list(ads_dir.glob("*.xlsx"))):
        recs, rep = ingest_ads_file(f.name, f.read_bytes())
        if not recs:
            print("BỎ QUA", f.name, rep["errors"][:1]); continue
        acc = Account(f.stem, recs[0].platform, f"{BRAND} - {f.stem}", 0, inflate[recs[0].platform])
        names = sorted({r.campaign_name for r in recs})
        for i, n in enumerate(names):
            acc.campaigns.append({"campaign_id": f"{acc.account_id}_C{i+1}", "campaign_name": n, "weight": 1,
                                  "voucher": f"{BRAND[:2]}{acc.account_id.replace('_', '')}{i+1}"})
        cmap = {c["campaign_name"]: c for c in acc.campaigns}
        ACCOUNTS.append(acc)
        for r in recs:
            rows.append({"account": acc, "campaign": cmap[r.campaign_name], "date": r.date, "spend": r.spend,
                         "impressions": r.impressions, "clicks": r.clicks})
    START = min(r["date"] for r in rows)
    END = max(r["date"] for r in rows)
    START = date(START.year, START.month, 1)
    return rows


def generate(out: Path, seed: int = 42, from_ads: Path | None = None):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    if from_ads:
        ads = load_real_ads(from_ads)
    else:
        build_campaigns(rng)
        ads = gen_ads(rng, np_rng)
    camp_index = {c["campaign_id"]: (acc, c) for acc in ACCOUNTS for c in acc.campaigns}
    gt = []  # ground truth

    # ------------------------------------------------ revenue: leads, online, POS
    leads, online, pos = [], [], []
    customers = [phone(rng) for _ in range(9000)]
    lead_by_phone = {}
    # leads từ META_3 (lead ads) và một phần META_1
    for r in ads:
        acc = r["account"]
        if acc.account_id in ("META_3", "META_1") and rng.random() < (0.9 if acc.account_id == "META_3" else 0.15):
            for _ in range(np_rng.poisson(r["spend"] / 350_000)):
                p = rng.choice(customers)
                lid = f"L{len(leads)+1:06d}"
                leads.append({"lead_id": lid, "date": r["date"], "account_id": acc.account_id,
                              "campaign_name": r["campaign"]["campaign_name"], "phone": p})
                lead_by_phone.setdefault(p, []).append((r["date"], r["campaign"]["campaign_id"]))

    platform_value = {}
    utm_src = {"meta": "facebook", "tiktok": "tiktok", "google": "google"}
    for r in ads:
        acc, c = r["account"], r["campaign"]
        roas_true = {"META_1": 2.4, "META_2": 3.6, "META_3": 0.6, "TT_1": 1.7,
                     "GG_1": 4.2, "GG_2": 1.9}.get(acc.account_id,
                                                   {"meta": 2.4, "tiktok": 1.7, "google": 3.2}.get(acc.platform, 2.5)) * np_rng.uniform(0.75, 1.25)
        # xu hướng: TikTok tăng dần, GG_2 giảm dần trong năm
        k = (r["date"] - START).days / 365
        roas_true *= {"TT_1": 0.8 + 0.5 * k, "GG_2": 1.2 - 0.5 * k}.get(acc.account_id, 1.0)
        target = r["spend"] * roas_true
        got = 0
        for _ in range(np_rng.poisson(target / 7_400_000)):
            name, price = rng.choice(PRODUCTS)
            amt = price * rng.choice([1, 1, 1, 1, 2])
            got += amt
            online.append({"order_id": f"ON{len(online)+1:07d}", "date": r["date"],
                           "channel": rng.choice(["Website", "Website", "Shopee", "TikTok Shop"]),
                           "utm_source": utm_src[acc.platform], "utm_campaign": c["campaign_name"],
                           "product": name, "phone": rng.choice(customers), "amount": amt})
        platform_value[(c["campaign_id"], r["date"])] = got * acc.inflate
    # đơn online organic/direct
    for d in daterange(START, END):
        for _ in range(np_rng.poisson(6 * season(d))):
            name, price = rng.choice(PRODUCTS)
            online.append({"order_id": f"ON{len(online)+1:07d}", "date": d,
                           "channel": rng.choice(["Website", "Shopee", "Shopee"]),
                           "utm_source": rng.choice(["organic", "direct", "(none)"]),
                           "utm_campaign": "", "product": name, "phone": rng.choice(customers),
                           "amount": price})

    # POS
    all_camps = list(camp_index.values())
    for d in daterange(START, END):
        for store in STORES:
            for _ in range(np_rng.poisson(3.5 * season(d))):
                name, price = rng.choice(PRODUCTS)
                amt = price - rng.choice([0, 0, 0, 200_000, 500_000])
                voucher, p = "", rng.choice(customers)
                u = rng.random()
                if u < 0.18:
                    acc, c = rng.choice(all_camps)
                    voucher = c["voucher"]
                elif u < 0.32 and leads:
                    # khách từng để lại lead trong 30 ngày trước
                    cand = [l for l in leads[-4000:] if 0 <= (d - l["date"]).days <= 30]
                    if cand:
                        p = rng.choice(cand)["phone"]
                method = rng.choices(["VietQR", "Card", "Cash"], [0.5, 0.35, 0.15])[0]
                tid = f"POS{len(pos)+1:07d}"
                pos.append({"txn_id": tid, "date": d, "store": store, "product": name,
                            "amount": amt, "payment_method": method, "voucher_code": voucher,
                            "phone": p if rng.random() < 0.85 else "",
                            "order_code": f"BX{d.strftime('%y%m%d')}{len(pos)+1:06d}"})

    # ------------------------------------------------ monthly spend & invoices
    monthly = {}
    for r in ads:
        k = (r["account"].account_id, r["date"].year, r["date"].month)
        monthly[k] = monthly.get(k, 0) + r["spend"]
    last_day_spend = {}
    for r in ads:
        y, m = r["date"].year, r["date"].month
        if r["date"].day == calendar.monthrange(y, m)[1]:
            k = (r["account"].account_id, y, m)
            last_day_spend[k] = last_day_spend.get(k, 0) + r["spend"]

    keys = sorted(monthly)
    ym_list = list(months())
    # chọn ô cài lỗi (không trùng nhau)
    used = set()

    def pick(n, cond=lambda k: True):
        pool = [k for k in keys if k not in used and cond(k)]
        sel = rng.sample(pool, n)
        used.update(sel)
        return sel

    def next_ym(y, m):
        return (y + (m == 12), m % 12 + 1)

    cutoff_pairs = []
    pool = [k for k in keys if (k[1], k[2]) != ym_list[-1]]
    rng.shuffle(pool)
    for k in pool:
        nk = (k[0],) + next_ym(k[1], k[2])
        if k not in used and nk not in used and len(cutoff_pairs) < 3:
            used.update({k, nk}); cutoff_pairs.append((k, nk))
    credit = pick(4)
    promo_credit = pick(1)   # ca khó: dòng giảm trừ ghi tên khác, regex không bắt được
    overbill = pick(2)
    missing_inv = pick(2, lambda k: (k[1], k[2]) != ym_list[-1])

    invoices = []
    adj = {k: 0 for k in keys}
    for k, nk in cutoff_pairs:
        y_amt = last_day_spend[k]
        adj[k] -= y_amt; adj[nk] += y_amt
        gt.append({"flow": "cost", "key": f"{k[0]}|{k[1]}-{k[2]:02d}", "error_type": "PERIOD_CUTOFF"})
        gt.append({"flow": "cost", "key": f"{nk[0]}|{nk[1]}-{nk[2]:02d}", "error_type": "PERIOD_CUTOFF"})

    inv_dir = out / "invoices"
    inv_dir.mkdir(parents=True, exist_ok=True)
    for k in keys:
        acc_id, y, m = k
        acc = next(a for a in ACCOUNTS if a.account_id == acc_id)
        key = f"{acc_id}|{y}-{m:02d}"
        if k in missing_inv:
            gt.append({"flow": "cost", "key": key, "error_type": "MISSING_INVOICE"})
            continue
        ad_spend = monthly[k] + adj[k] + rng.randint(-450, 450)   # nhiễu làm tròn nhỏ
        adjustment, note = 0, ""
        if k in credit:
            adjustment = -vnd(monthly[k] * rng.uniform(0.02, 0.06))
            note = "Credit adjustment - invalid activity"
            gt.append({"flow": "cost", "key": key, "error_type": "CREDIT_ADJUSTMENT"})
        if k in promo_credit:
            adjustment = -vnd(monthly[k] * rng.uniform(0.02, 0.05))
            note = "Promotional coupon applied"
            gt.append({"flow": "cost", "key": key, "error_type": "CREDIT_ADJUSTMENT"})
        if k in overbill:
            ad_spend += vnd(monthly[k] * rng.uniform(0.03, 0.08))
            gt.append({"flow": "cost", "key": key, "error_type": "UNEXPLAINED_VARIANCE"})
        subtotal = ad_spend + adjustment
        vat = vnd(subtotal * VAT)
        ny, nm = next_ym(y, m)
        inv = {"invoice_no": f"{acc.platform[:2].upper()}{y%100:02d}{m:02d}{rng.randint(10000,99999)}",
               "invoice_date": date(ny, nm, 2), "account_id": acc_id, "account_name": acc.name,
               "platform": acc.platform, "period_start": date(y, m, 1),
               "period_end": date(y, m, calendar.monthrange(y, m)[1]),
               "ad_spend": ad_spend, "adjustment": adjustment, "adjustment_note": note,
               "subtotal": subtotal, "vat": vat, "total": subtotal + vat}
        invoices.append(inv)
        draw_invoice(inv_dir / f"{acc_id}_{y}-{m:02d}.pdf", inv)

    # ------------------------------------------------ bank statement
    bank = []

    def add_bank(d, desc, debit=0, credit=0):
        bank.append({"date": d, "description": desc, "debit": debit, "credit": credit,
                     "ref": f"FT{d.strftime('%y%m%d')}{rng.randint(100000, 999999)}"})

    pay_sel = rng.sample(invoices, 8)
    dup, miss, fee, fee_silent = pay_sel[:2], pay_sel[2:4], pay_sel[4:7], pay_sel[7:]
    for inv in invoices:
        key = f"{inv['account_id']}|{inv['period_start'].year}-{inv['period_start'].month:02d}"
        pay_d = inv["invoice_date"] + timedelta(rng.randint(3, 10))
        if pay_d > END + timedelta(20):
            continue
        desc = f"TT HOA DON {inv['invoice_no']} {inv['platform'].upper()} ADS"
        if inv in miss:
            gt.append({"flow": "cost", "key": key, "error_type": "MISSING_PAYMENT"}); continue
        amt = inv["total"]
        if inv in fee:
            f_amt = vnd(amt * 0.002)
            amt += f_amt
            desc += " KEM PHI CK QUOC TE"
            gt.append({"flow": "cost", "key": key, "error_type": "BANK_FEE"})
        if inv in fee_silent:   # ca khó: có phí nhưng nội dung CK không ghi chữ "phí"
            amt += vnd(amt * 0.0015)
            gt.append({"flow": "cost", "key": key, "error_type": "BANK_FEE"})
        add_bank(pay_d, desc, debit=amt)
        if inv in dup:
            add_bank(pay_d + timedelta(rng.randint(1, 4)), desc, debit=amt)
            gt.append({"flow": "cost", "key": key, "error_type": "DUPLICATE_PAYMENT"})

    # tiền về VietQR cho giao dịch POS
    vietqr = [p for p in pos if p["payment_method"] == "VietQR"]
    sel = rng.sample(vietqr, 23)
    miss_set = {p["txn_id"] for p in sel[:5]}
    amt_set = {p["txn_id"] for p in sel[5:9]}
    nocode_set = {p["txn_id"] for p in sel[9:23]}   # khớp được nhưng thiếu mã trong nội dung CK
    for p in vietqr:
        if p["txn_id"] in miss_set:
            gt.append({"flow": "revenue", "key": p["txn_id"], "error_type": "MISSING_SETTLEMENT"}); continue
        amt = p["amount"]
        if p["txn_id"] in amt_set:
            amt -= rng.choice([100_000, 200_000, 500_000])
            gt.append({"flow": "revenue", "key": p["txn_id"], "error_type": "SETTLEMENT_AMOUNT_MISMATCH"})
        desc = (f"VIETQR {p['store']} THANH TOAN" if p["txn_id"] in nocode_set
                else f"VIETQR {p['order_code']} {p['store']}")
        add_bank(p["date"], desc, credit=amt)
    # tiền về không có giao dịch POS tương ứng
    for i in range(4):
        d = START + timedelta(rng.randint(0, (END - START).days))
        store = rng.choice(STORES)
        code = f"BX{d.strftime('%y%m%d')}9{i:05d}"
        add_bank(d, f"VIETQR {code} {store}", credit=rng.choice(PRODUCTS)[1])
        gt.append({"flow": "revenue", "key": code, "error_type": "UNRECORDED_SALE"})

    bank.sort(key=lambda b: b["date"])

    # ------------------------------------------------ write files
    def wcsv(name, rows, cols):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({c: (r[c].isoformat() if isinstance(r[c], date) else r[c]) for c in cols})

    if from_ads:   # giữ nguyên file ads thật đã ẩn danh (kể cả giá trị chuyển đổi nền tảng tự báo)
        import shutil
        (out / "ads").mkdir(parents=True, exist_ok=True)
        for f in list(from_ads.glob("*.csv")) + list(from_ads.glob("*.xlsx")):
            shutil.copy(f, out / "ads" / f.name)
    else:
        write_ads_exports(ads, out, platform_value)
    wcsv("bank_statement.csv", bank, ["date", "description", "debit", "credit", "ref"])
    wcsv("online_orders.csv", online, ["order_id", "date", "channel", "utm_source", "utm_campaign",
                                       "product", "phone", "amount"])
    wcsv("pos_transactions.csv", pos, ["txn_id", "date", "store", "product", "amount",
                                       "payment_method", "voucher_code", "phone", "order_code"])
    wcsv("leads.csv", leads, ["lead_id", "date", "account_id", "campaign_name", "phone"])
    vouchers = [{"voucher_code": c["voucher"], "campaign_name": c["campaign_name"],
                 "account_id": acc.account_id} for acc in ACCOUNTS for c in acc.campaigns]
    wcsv("vouchers.csv", vouchers, ["voucher_code", "campaign_name", "account_id"])
    wcsv("ground_truth.csv", gt, ["flow", "key", "error_type"])
    print(f"ads rows={len(ads)} invoices={len(invoices)} bank={len(bank)} online={len(online)} "
          f"pos={len(pos)} leads={len(leads)} ground_truth={len(gt)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--from-ads", default=None,
                    help="Thư mục ads thật ĐÃ ẩn danh -> sinh phần còn lại (hóa đơn, sao kê, POS...) khớp theo")
    a = ap.parse_args()
    generate(Path(a.out), a.seed, Path(a.from_ads) if a.from_ads else None)
