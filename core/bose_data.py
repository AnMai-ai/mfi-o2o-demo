"""
Lớp dữ liệu Bose: đọc các bảng `raw` từ BigQuery (trên Streamlit Cloud) hoặc từ thư mục CSV
(chạy thử cục bộ: biến môi trường BOSE_LOCAL_DIR). Hai nguồn đi qua cùng một hàm chuẩn hóa,
nên agent luôn nhận dữ liệu cùng kiểu.

Nguồn gốc: quảng cáo Meta / Google / TikTok / GMV Max là SỐ THẬT; doanh thu sàn, POS,
voucher, lead, chi phí offline là MÔ PHỎNG (có bảng đáp án *_gt để chấm điểm).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

TABLES = ["meta_ads_daily", "google_ads_daily", "tiktok_ads_daily", "tiktok_gmvmax_daily",
          "marketplace_sales_daily", "marketplace_sales_gt", "stores", "vouchers", "leads",
          "pos_transactions", "pos_gt", "offline_marketing_costs"]
GT_TABLES = {"marketplace_sales_gt", "pos_gt"}   # chỉ dùng để chấm điểm, agent không được đọc


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0.0)


def norm_phone(v) -> str | None:
    """'+84 912…', '0912 345 678', 84912345678 (số) → '0912345678'."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    d = "".join(ch for ch in str(v) if ch.isdigit())
    if not d:
        return None
    if d.startswith("84") and len(d) in (10, 11):
        d = "0" + d[2:]
    return d


def norm_code(v) -> str | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = "".join(ch for ch in str(v).upper() if ch.isalnum())
    return s or None


def load_raw(source: str = "auto", local_dir: str | None = None, query=None) -> dict[str, pd.DataFrame]:
    """source: 'bq' (cần hàm query(sql)->DataFrame), 'local', hoặc 'auto'."""
    local_dir = local_dir or os.getenv("BOSE_LOCAL_DIR")
    if source == "local" or (source == "auto" and local_dir):
        d = Path(local_dir)
        raw = {t: pd.read_csv(d / f"{t}.csv", dtype={"customer_phone_raw": str, "phone": str,
                                                      "voucher_code_raw": str, "account_id": str})
               for t in TABLES}
    else:
        raw = {t: query(f"SELECT * FROM `mfi-o2o-thesis.raw.{t}`") for t in TABLES}
    return prepare(raw)


def control_totals(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Số kiểm soát lấy THẲNG từ bảng gốc (trước khi chuẩn hóa): số dòng và tổng chi phí từng nguồn.
    Verifier dùng để đối chiếu với dữ liệu sau khi nạp — phát hiện mất dòng hoặc nhân đôi dòng."""
    spend_col = {"meta_ads_daily": "amount_spent_vnd", "google_ads_daily": "cost",
                 "tiktok_ads_daily": "spend", "tiktok_gmvmax_daily": "cost"}
    rows = [{"source": t, "rows": len(raw[t]), "spend": float(_num(raw[t][c]).sum())} for t, c in spend_col.items()]
    rows += [{"source": t, "rows": len(raw[t]), "spend": 0.0}
             for t in ("marketplace_sales_daily", "pos_transactions", "vouchers", "leads")]
    return pd.DataFrame(rows)


def prepare(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {"control": control_totals(raw)}
    # ---------------------------------------------------------------- quảng cáo hợp nhất (giống staging.ads_daily_unified)
    m, g, t, x = (raw[k].copy() for k in ["meta_ads_daily", "google_ads_daily", "tiktok_ads_daily", "tiktok_gmvmax_daily"])
    meta = pd.DataFrame({
        "date": m["date"], "platform": "meta", "channel": "ads_campaign", "account_name": m["account_name"],
        "account_role": m["account_role"], "campaign_name": m["campaign_name"], "spend": _num(m["amount_spent_vnd"]),
        "impressions": _num(m["impressions"]), "clicks": _num(m["link_clicks"]),
        "purchases": _num(m["purchases_with_shared_items"]),
        "revenue": _num(m["purchases_conversion_value_for_shared_items_only"]),
        "engagements": _num(m["post_engagements"]), "follows": _num(m["facebook_likes"]) + _num(m["instagram_follows"]),
        "affiliate_cost": 0.0})
    ecom = g["account_role"].eq("ecom_shopee")
    goog = pd.DataFrame({
        "date": g["date"], "platform": "google", "channel": "ads_campaign", "account_name": g["account_name"],
        "account_role": g["account_role"], "campaign_name": g["campaign"], "spend": _num(g["cost"]),
        "impressions": _num(g["impr"]), "clicks": _num(g["clicks"]),
        "purchases": _num(g["conversions"]).where(ecom, 0.0), "revenue": _num(g["conv_value"]).where(ecom, 0.0),
        "engagements": 0.0, "follows": 0.0, "affiliate_cost": 0.0})
    tt = pd.DataFrame({
        "date": t["date"], "platform": "tiktok", "channel": "ads_campaign", "account_name": t["account_name"],
        "account_role": t["account_role"], "campaign_name": t["campaign_name"], "spend": _num(t["spend"]),
        "impressions": _num(t["impressions"]), "clicks": _num(t["clicks_destination"]),
        "purchases": _num(t["purchases_shop"]), "revenue": _num(t["gross_revenue_shop"]),
        "engagements": 0.0, "follows": _num(t["paid_follows"]), "affiliate_cost": 0.0})
    gm = pd.DataFrame({
        "date": x["date"], "platform": "tiktok", "channel": "gmv_max", "account_name": x["account_name"],
        "account_role": x["account_role"], "campaign_name": x["campaign_name"], "spend": _num(x["cost"]),
        "impressions": 0.0, "clicks": 0.0, "purchases": _num(x["sku_orders"]), "revenue": _num(x["gross_revenue"]),
        "engagements": 0.0, "follows": 0.0, "affiliate_cost": _num(x["cost_affiliate"])})
    ads = pd.concat([meta, goog, tt, gm], ignore_index=True)
    ads["date"] = pd.to_datetime(ads["date"]).dt.normalize()
    out["ads"] = ads.sort_values(["date", "platform", "campaign_name"]).reset_index(drop=True)

    # ---------------------------------------------------------------- sàn TMĐT
    mk = raw["marketplace_sales_daily"].copy()
    mk["date"] = pd.to_datetime(mk["date"]).dt.normalize()
    for c in ["orders", "gross_gmv", "cancelled_returned_value", "net_gmv", "platform_fee", "net_payout"]:
        mk[c] = _num(mk[c])
    mk["sale_event"] = mk["sale_event"].fillna("").astype(str).replace("nan", "")
    out["marketplace"] = mk.sort_values(["date", "marketplace"]).reset_index(drop=True)   # BigQuery không giữ thứ tự

    # ---------------------------------------------------------------- cửa hàng
    pos = raw["pos_transactions"].copy()
    pos["date"] = pd.to_datetime(pos["date"]).dt.normalize()
    pos["amount_vnd"] = _num(pos["amount_vnd"])
    pos["voucher_code_raw"] = pos["voucher_code_raw"].where(pos["voucher_code_raw"].notna(), None)
    pos["phone_norm"] = pos["customer_phone_raw"].map(norm_phone)
    pos["voucher_norm"] = pos["voucher_code_raw"].map(norm_code)
    pos["ref_txn_id"] = pos["ref_txn_id"].fillna("").astype(str).replace("nan", "")
    out["pos"] = pos.sort_values(["date", "txn_id"]).reset_index(drop=True)

    v = raw["vouchers"].copy()
    v["valid_from"] = pd.to_datetime(v["valid_from"]).dt.normalize()
    v["valid_to"] = pd.to_datetime(v["valid_to"]).dt.normalize()
    v["voucher_norm"] = v["voucher_code"].map(norm_code)
    out["vouchers"] = v

    ld = raw["leads"].copy()
    ld["created_date"] = pd.to_datetime(ld["created_date"]).dt.normalize()
    ld["phone_norm"] = ld["phone"].map(norm_phone)
    out["leads"] = ld

    stv = raw["stores"].copy()
    stv["store_name"] = (stv["store_name"].astype(str).str.replace(" (gia dinh)", "", regex=False)
                         .str.replace("Quan ", "Quận ", regex=False).str.replace("Ha Noi", "Hà Nội", regex=False))
    stv["city"] = stv["city"].astype(str).str.replace("Ha Noi", "Hà Nội", regex=False)
    out["stores"] = stv
    oc = raw["offline_marketing_costs"].copy()
    for c in ["invoice_date", "period_start", "period_end"]:
        oc[c] = pd.to_datetime(oc[c]).dt.normalize()
    oc["amount_vnd"] = _num(oc["amount_vnd"])
    out["offline_costs"] = oc

    # ---------------------------------------------------------------- đáp án (chỉ để chấm điểm)
    gt = raw["pos_gt"].copy()
    gt["is_duplicate"] = gt["is_duplicate"].astype(str).str.lower().eq("true")
    out["pos_gt"] = gt
    mgt = raw["marketplace_sales_gt"].copy()
    mgt["date"] = pd.to_datetime(mgt["date"]).dt.normalize()
    out["marketplace_gt"] = mgt
    return out
