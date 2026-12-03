"""
Marketing ROI Analytics Agent: phân bổ doanh thu Online + Offline (O2O) về tài khoản quảng cáo
và tính các chỉ số hợp nhất.

Thứ tự ưu tiên khớp cho giao dịch cửa hàng (POS):
  1. Mã voucher của chiến dịch      (chắc chắn nhất)
  2. SĐT trùng lead trong 30 ngày   (lead ads -> mua tại cửa hàng)
  3. Không khớp -> organic / không xác định
Đơn online: khớp theo utm_campaign -> chiến dịch -> tài khoản.
"""
from __future__ import annotations

import pandas as pd

LOOKBACK_DAYS = 30


def attribute(ads: pd.DataFrame, online: pd.DataFrame, pos: pd.DataFrame,
              leads: pd.DataFrame, vouchers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    camp2acc = ads.drop_duplicates("campaign_name").set_index("campaign_name")[["account_id", "platform"]]

    on = online.copy()
    on["date"] = pd.to_datetime(on["date"])
    on["campaign_name"] = on["utm_campaign"].fillna("")
    on = on.join(camp2acc, on="campaign_name")
    on["match_method"] = on["account_id"].notna().map({True: "UTM", False: "Organic"})
    on["channel_type"] = "Online"

    p = pos.copy()
    p["date"] = pd.to_datetime(p["date"])
    v = vouchers.set_index("voucher_code")
    p["campaign_name"] = p["voucher_code"].map(v["campaign_name"])
    p["match_method"] = p["campaign_name"].notna().map({True: "Voucher", False: None})

    # khớp SĐT với lead trong 30 ngày trước ngày mua (lead gần nhất)
    ld = leads.copy()
    ld["date"] = pd.to_datetime(ld["date"])
    need = p[p["campaign_name"].isna() & p["phone"].notna() & (p["phone"] != "")]
    m = need.reset_index().merge(ld[["phone", "date", "campaign_name"]].rename(
        columns={"date": "lead_date", "campaign_name": "lead_campaign"}), on="phone", how="inner")
    m = m[(m["date"] >= m["lead_date"]) & ((m["date"] - m["lead_date"]).dt.days <= LOOKBACK_DAYS)]
    m = m.sort_values("lead_date").groupby("index").tail(1).set_index("index")
    p.loc[m.index, "campaign_name"] = m["lead_campaign"]
    p.loc[m.index, "match_method"] = "SĐT-Lead"
    p["match_method"] = p["match_method"].fillna("Organic")
    p = p.join(camp2acc, on="campaign_name")
    p["channel_type"] = "Offline"

    cols = ["date", "channel_type", "match_method", "campaign_name", "account_id", "platform", "phone", "amount"]
    sales = pd.concat([on[cols], p[cols]], ignore_index=True)
    sales["period"] = sales["date"].dt.strftime("%Y-%m")
    return sales, camp2acc.reset_index()


def metrics(ads: pd.DataFrame, sales: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    spend = ads.groupby(by).agg(spend=("spend", "sum"), impressions=("impressions", "sum"),
                                clicks=("clicks", "sum"), platform_value=("platform_conv_value", "sum"))
    att = sales[sales["account_id"].notna()]
    rev = att.pivot_table(index=by, columns="channel_type", values="amount", aggfunc="sum", fill_value=0)
    rev = rev.reindex(columns=["Online", "Offline"], fill_value=0)
    rev.columns = ["online_revenue", "offline_revenue"]
    # khách mới: lần mua đầu tiên của mỗi SĐT
    first = att.dropna(subset=["phone"]).sort_values("date").drop_duplicates("phone")
    newc = first.groupby(by).size().rename("new_customers")
    df = spend.join(rev, how="left").join(newc, how="left").fillna(0)
    df["verified_revenue"] = df["online_revenue"] + df["offline_revenue"]
    df["platform_roas"] = df["platform_value"] / df["spend"]
    df["verified_roas"] = df["verified_revenue"] / df["spend"]
    df["offline_share"] = df["offline_revenue"] / df["verified_revenue"].where(df["verified_revenue"] > 0)
    df["inflation_gap"] = df["platform_roas"] / df["verified_roas"].where(df["verified_roas"] > 0) - 1
    df["cac"] = df["spend"] / df["new_customers"].where(df["new_customers"] > 0)
    df["ctr"] = df["clicks"] / df["impressions"].where(df["impressions"] > 0)
    df["cpc"] = df["spend"] / df["clicks"].where(df["clicks"] > 0)
    return df.reset_index()


def blended(ads: pd.DataFrame, sales: pd.DataFrame) -> dict:
    total_spend = ads["spend"].sum()
    total_rev = sales["amount"].sum()
    att = sales[sales["account_id"].notna()]["amount"].sum()
    return {"spend": total_spend, "revenue_all": total_rev, "revenue_attributed": att,
            "mer": total_rev / total_spend, "verified_roas": att / total_spend,
            "platform_roas": ads["platform_conv_value"].sum() / total_spend,
            "offline_attributed": sales[(sales["channel_type"] == "Offline") & sales["account_id"].notna()]["amount"].sum()}


def recommend(acc_metrics: pd.DataFrame, trend: pd.DataFrame, recon: pd.DataFrame) -> list[dict]:
    """Gợi ý ngân sách theo luật minh bạch; LLM (nếu có) sẽ viết lại thành bản tóm tắt cho C-level."""
    recs = []
    avg = acc_metrics["verified_revenue"].sum() / acc_metrics["spend"].sum()
    last3 = sorted(trend["period"].unique())[-3:]
    for r in acc_metrics.itertuples():
        t = trend[(trend["account_id"] == r.account_id) & trend["period"].isin(last3)]["verified_roas"].tolist()
        slope = (t[-1] - t[0]) if len(t) >= 2 else 0
        if r.verified_roas >= avg * 1.15 and slope >= -0.2:
            act, pct = "Tăng ngân sách", 15
        elif r.verified_roas <= avg * 0.75:
            act, pct = "Giảm ngân sách", -20
        else:
            act, pct = "Giữ nguyên", 0
        notes = []
        if r.inflation_gap > 0.4:
            notes.append(f"nền tảng báo ROAS cao hơn thực tế {r.inflation_gap:.0%}")
        if r.inflation_gap < -0.3:
            notes.append("nền tảng không thấy doanh thu cửa hàng nên báo ROAS thấp hơn thực tế")
        if r.offline_share > 0.4:
            notes.append(f"{r.offline_share:.0%} doanh thu đến từ cửa hàng — đừng đánh giá chỉ bằng số online")
        open_issues = recon[(recon["flow"] == "cost") & recon["key"].str.startswith(r.account_id + "|")
                            & recon["needs_review"]] if not recon.empty else recon
        if len(open_issues):
            notes.append(f"{len(open_issues)} chênh lệch chi phí cần kế toán duyệt")
        recs.append({"account_id": r.account_id, "platform": r.platform, "action": act, "change_pct": pct,
                     "verified_roas": r.verified_roas, "platform_roas": r.platform_roas,
                     "trend_3m": slope, "notes": "; ".join(notes)})
    return recs
