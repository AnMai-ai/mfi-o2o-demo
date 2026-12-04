"""
Kết nối BigQuery (project mfi-o2o-thesis) cho trang "📊 Bose (BigQuery)".

Khóa service account KHÔNG nằm trong code. Trên Streamlit Cloud, dán vào Settings → Secrets:

    GCP_SA_JSON = '''
    { ...toàn bộ nội dung file .json tải từ Google Cloud... }
    '''

(hoặc dạng bảng TOML [gcp_service_account] với từng trường của file JSON).
Service account chỉ có quyền BigQuery Data Viewer + BigQuery Job User (chỉ đọc).
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

PROJECT = "mfi-o2o-thesis"
LOCATION = "US"


def _sa_info() -> dict | None:
    try:
        raw = st.secrets.get("GCP_SA_JSON")
        if raw:
            return json.loads(raw) if isinstance(raw, str) else dict(raw)
        if "gcp_service_account" in st.secrets:
            return dict(st.secrets["gcp_service_account"])
    except Exception:  # noqa: BLE001 - không có secrets.toml hoặc JSON hỏng
        return None
    return None


def available() -> bool:
    return _sa_info() is not None


@st.cache_resource(show_spinner=False)
def client():
    from google.cloud import bigquery
    from google.oauth2 import service_account

    info = _sa_info()
    creds = service_account.Credentials.from_service_account_info(
        info, scopes=["https://www.googleapis.com/auth/bigquery"])
    return bigquery.Client(project=info.get("project_id", PROJECT), credentials=creds, location=LOCATION)


@st.cache_data(ttl=600, show_spinner="Đang đọc BigQuery…")
def query(sql: str) -> pd.DataFrame:
    df = client().query(sql).to_dataframe()
    for c in df.columns:  # Int64/dbdate → kiểu pandas thường cho plotly
        if str(df[c].dtype) in ("Int64", "Float64"):
            df[c] = df[c].astype(float)
        elif str(df[c].dtype) == "dbdate":
            df[c] = pd.to_datetime(df[c])
    return df


# ------------------------------------------------------------------ các truy vấn của dashboard
SQL_MONTHLY = """
SELECT month, ad_spend, offline_marketing_cost, platform_claimed_revenue, marketplace_gmv,
       marketplace_payout, store_revenue, store_returns, store_attributed_revenue
FROM `mfi-o2o-thesis.mart.monthly_summary` ORDER BY month"""

SQL_ACCOUNTS = """
SELECT platform, channel, account_name, account_role, COUNT(*) AS days, SUM(spend) AS spend,
       SUM(revenue) AS claimed_revenue, SUM(purchases) AS purchases
FROM `mfi-o2o-thesis.staging.ads_daily_unified` GROUP BY 1, 2, 3, 4 ORDER BY spend DESC"""

# đối soát: doanh thu nền tảng tự nhận vs doanh thu thật của shop trên sàn (hệ thống KHÔNG dùng bảng đáp án)
SQL_OVERCLAIM = """
WITH claims AS (
  SELECT date,
    CASE account_role WHEN 'ecom_shopee' THEN 'shopee' WHEN 'ecom_lazada' THEN 'lazada'
                      WHEN 'ecom_tiktokshop' THEN 'tiktokshop' END AS marketplace,
    SUM(IF(platform = 'meta', revenue, 0)) AS claimed_meta,
    SUM(IF(platform = 'google', revenue, 0)) AS claimed_google,
    SUM(IF(platform = 'tiktok', revenue, 0)) AS claimed_tiktok
  FROM `mfi-o2o-thesis.staging.ads_daily_unified`
  WHERE account_role IN ('ecom_shopee', 'ecom_lazada', 'ecom_tiktokshop') GROUP BY 1, 2)
SELECT m.date, m.marketplace, m.orders, m.gross_gmv, m.net_payout, m.sale_event,
       IFNULL(c.claimed_meta, 0) AS claimed_meta, IFNULL(c.claimed_google, 0) AS claimed_google,
       IFNULL(c.claimed_tiktok, 0) AS claimed_tiktok,
       IFNULL(c.claimed_meta, 0) + IFNULL(c.claimed_google, 0) + IFNULL(c.claimed_tiktok, 0) AS claimed_total
FROM `mfi-o2o-thesis.raw.marketplace_sales_daily` m
LEFT JOIN claims c USING (date, marketplace) ORDER BY date, marketplace"""

SQL_CAMPAIGNS = """
SELECT platform, account_name, account_role, campaign_name, spend, online_claimed_revenue,
       voucher_orders, voucher_revenue, lead_orders, lead_revenue, store_revenue, o2o_roas
FROM `mfi-o2o-thesis.mart.campaign_o2o_roi` ORDER BY spend DESC"""

SQL_STORE_DAILY = """
SELECT p.date, s.store_name, p.attr_method, COUNT(*) AS orders, SUM(p.amount_vnd) AS revenue
FROM `mfi-o2o-thesis.staging.pos_attributed_rule` p
JOIN `mfi-o2o-thesis.raw.stores` s USING (store_id) GROUP BY 1, 2, 3"""

SQL_OFFLINE_COSTS = "SELECT * FROM `mfi-o2o-thesis.raw.offline_marketing_costs` ORDER BY invoice_date"

# chấm điểm baseline (khớp chính xác) với đáp án — chỉ dùng ở trang đánh giá
SQL_BASELINE_EVAL = """
SELECT g.true_source, a.attr_method, COUNT(*) AS orders, SUM(a.amount_vnd) AS revenue,
       COUNTIF(a.attr_campaign = g.true_campaign) AS campaign_correct
FROM `mfi-o2o-thesis.staging.pos_attributed_rule` a
JOIN (SELECT * FROM `mfi-o2o-thesis.raw.pos_gt` WHERE NOT is_duplicate) g USING (txn_id)
GROUP BY 1, 2"""

SQL_MARKETPLACE_GT = """
SELECT marketplace, SUM(gross_gmv) AS gross_gmv, SUM(claimed_total) AS claimed_total,
       SUM(ad_driven_gmv_true) AS ad_driven_true, SUM(non_ad_gmv_true) AS non_ad_true,
       COUNTIF(claimed_total > gross_gmv) AS overclaim_days
FROM `mfi-o2o-thesis.raw.marketplace_sales_gt` GROUP BY 1 ORDER BY 1"""
