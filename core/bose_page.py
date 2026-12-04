"""Trang "📊 Bose (BigQuery)": dashboard trên kho dữ liệu thật (ads) + mô phỏng (sàn, cửa hàng)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

MK_LABEL = {"shopee": "Shopee", "lazada": "Lazada", "tiktokshop": "TikTok Shop"}
SRC_LABEL = {"organic": "Khách vãng lai", "voucher": "Voucher", "voucher_expired": "Voucher quá hạn",
             "lead": "Lead (SĐT)", "ad_untracked": "QC tác động, không dấu vết", "offline_event": "Roadshow / LCD"}
METHOD_LABEL = {"voucher": "Khớp voucher", "lead": "Khớp SĐT lead", "unattributed": "Không xác định"}
VND = st.column_config.NumberColumn(format="%,.0f")


def _setup_help():
    st.warning("Chưa có khóa BigQuery trong Secrets nên chưa đọc được dữ liệu Bose.")
    st.markdown(
        "**Cách bật:** Streamlit Cloud → app → **⋮ → Settings → Secrets**, thêm vào cuối:\n"
        "```toml\nGCP_SA_JSON = '''\n{ …dán toàn bộ nội dung file .json của service account streamlit-reader… }\n'''\n```\n"
        "Bấm **Save**, đợi app khởi động lại khoảng 1 phút.")


def render(bq, fmt_vnd):
    st.header("📊 Bose — kho dữ liệu BigQuery (Jun – Dec 2026)")
    st.caption("Chi phí & chỉ số quảng cáo: **số thật** từ Meta, Google, TikTok. Doanh thu sàn và dữ liệu cửa hàng: "
               "**mô phỏng** bám theo quảng cáo thật (có bảng đáp án để chấm điểm).")
    if not bq.available():
        _setup_help()
        return
    try:
        monthly = bq.query(bq.SQL_MONTHLY)
    except Exception as e:  # noqa: BLE001
        st.error(f"Không kết nối được BigQuery: {e}")
        st.caption("Kiểm tra lại Secrets (đúng toàn bộ file JSON), và service account có quyền BigQuery Data Viewer + Job User.")
        return

    t1, t2, t3, t4 = st.tabs(["Tổng quan", "Đối soát sàn TMĐT", "O2O cửa hàng", "🧪 Chấm điểm baseline"])

    # ------------------------------------------------------------ tổng quan
    with t1:
        m = monthly.copy()
        m["Tháng"] = pd.to_datetime(m["month"]).dt.strftime("%m/%Y")
        tot = m.sum(numeric_only=True)
        k = st.columns(5)
        k[0].metric("Chi quảng cáo online", fmt_vnd(tot.ad_spend))
        k[1].metric("Chi marketing offline", fmt_vnd(tot.offline_marketing_cost))
        k[2].metric("Nền tảng tự báo doanh thu", fmt_vnd(tot.platform_claimed_revenue))
        k[3].metric("GMV thật 3 sàn", fmt_vnd(tot.marketplace_gmv))
        k[4].metric("Doanh thu cửa hàng", fmt_vnd(tot.store_revenue))
        fig = go.Figure()
        fig.add_bar(name="GMV 3 sàn", x=m["Tháng"], y=m.marketplace_gmv, marker_color="#4F46E5")
        fig.add_bar(name="Doanh thu cửa hàng", x=m["Tháng"], y=m.store_revenue, marker_color="#F59E0B")
        fig.add_scatter(name="Nền tảng tự báo", x=m["Tháng"], y=m.platform_claimed_revenue, mode="lines+markers",
                        line=dict(color="#DC2626", dash="dot"))
        fig.update_layout(barmode="stack", title="Doanh thu theo tháng: thực tế vs nền tảng tự báo", yaxis_title="VND")
        st.plotly_chart(fig, width="stretch")
        acc = bq.query(bq.SQL_ACCOUNTS)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(px.bar(acc, x="spend", y="account_name", color="platform", orientation="h",
                                   title="Chi phí theo tài khoản quảng cáo", labels={"spend": "VND", "account_name": ""}),
                            width="stretch")
        with c2:
            acc["roas_tu_bao"] = acc.claimed_revenue / acc.spend
            st.dataframe(acc[["platform", "account_name", "account_role", "spend", "claimed_revenue", "roas_tu_bao"]],
                         hide_index=True, width="stretch",
                         column_config={"spend": VND, "claimed_revenue": VND,
                                        "roas_tu_bao": st.column_config.NumberColumn("ROAS tự báo", format="%.1f")})

    # ------------------------------------------------------------ đối soát sàn
    with t2:
        st.subheader("Doanh thu nền tảng quảng cáo tự nhận vs doanh thu thật của shop")
        st.caption("Đơn CPAS / GMV Max là đơn thật của shop. Ngày nào các nền tảng **cộng lại** nhận nhiều hơn tổng doanh "
                   "thu shop thì chắc chắn có đơn bị tính trùng giữa Meta và Google.")
        oc = bq.query(bq.SQL_OVERCLAIM)
        oc["Sàn"] = oc.marketplace.map(MK_LABEL)
        oc["over"] = oc.claimed_total > oc.gross_gmv
        g = oc.groupby("Sàn").agg(gmv=("gross_gmv", "sum"), claimed=("claimed_total", "sum"),
                                  days_over=("over", "sum")).reset_index()
        g["claimed_share"] = g.claimed / g.gmv
        k = st.columns(len(g))
        for i, r in g.iterrows():
            k[i].metric(r["Sàn"], f"{r.claimed_share:.0%} GMV do QC nhận",
                        f"{int(r.days_over)} ngày nhận vượt tổng" if r.days_over else "không có ngày vượt",
                        delta_color="inverse" if r.days_over else "off")
        mk = st.selectbox("Sàn", list(MK_LABEL.values()))
        d = oc[oc["Sàn"] == mk]
        fig = go.Figure()
        fig.add_scatter(name="GMV thật của shop", x=d.date, y=d.gross_gmv, line=dict(color="#111827"))
        for col, name, color in [("claimed_meta", "Meta CPAS", "#2563EB"), ("claimed_google", "Google CPAS", "#16A34A"),
                                 ("claimed_tiktok", "GMV Max", "#DB2777")]:
            if d[col].sum() > 0:
                fig.add_bar(name=name, x=d.date, y=d[col], marker_color=color)
        fig.update_layout(barmode="stack", title=f"{mk}: doanh thu từng nền tảng nhận theo ngày", yaxis_title="VND")
        st.plotly_chart(fig, width="stretch")
        flag = d[d.over][["date", "sale_event", "gross_gmv", "claimed_meta", "claimed_google", "claimed_tiktok", "claimed_total"]]
        if len(flag):
            flag = flag.assign(vuot=flag.claimed_total - flag.gross_gmv)
            st.markdown(f"**{len(flag)} ngày cần đối soát** (nền tảng nhận vượt tổng doanh thu shop)")
            st.dataframe(flag, hide_index=True, width="stretch",
                         column_config={c: VND for c in ["gross_gmv", "claimed_meta", "claimed_google", "claimed_tiktok",
                                                         "claimed_total", "vuot"]})

    # ------------------------------------------------------------ O2O cửa hàng
    with t3:
        st.subheader("Doanh thu cửa hàng quy về chiến dịch (khớp voucher → SĐT lead)")
        sd = bq.query(bq.SQL_STORE_DAILY)
        sd["Cách khớp"] = sd.attr_method.map(METHOD_LABEL)
        c1, c2 = st.columns([1, 2])
        with c1:
            st.plotly_chart(px.pie(sd, names="Cách khớp", values="revenue", hole=0.5, title="Doanh thu cửa hàng theo cách khớp"),
                            width="stretch")
        with c2:
            sm = sd.assign(month=pd.to_datetime(sd.date).dt.to_period("M").astype(str)) \
                   .groupby(["month", "store_name"]).revenue.sum().reset_index()
            st.plotly_chart(px.bar(sm, x="month", y="revenue", color="store_name", title="Doanh thu theo cửa hàng",
                                   labels={"month": "", "revenue": "VND", "store_name": ""}), width="stretch")
        camp = bq.query(bq.SQL_CAMPAIGNS)
        camp = camp[camp.store_revenue > 0].sort_values("store_revenue", ascending=False)
        st.markdown("**Chiến dịch mang khách ra cửa hàng** (ROAS O2O = doanh thu online tự báo + cửa hàng) / chi phí")
        st.dataframe(camp, hide_index=True, width="stretch",
                     column_config={c: VND for c in ["spend", "online_claimed_revenue", "voucher_revenue", "lead_revenue",
                                                     "store_revenue"]} |
                                   {"o2o_roas": st.column_config.NumberColumn("ROAS O2O", format="%.1f")})
        st.markdown("**Chi phí marketing offline**")
        st.dataframe(bq.query(bq.SQL_OFFLINE_COSTS)[["invoice_id", "invoice_date", "vendor", "activity_type", "store_ids",
                                                     "amount_vnd", "period_start", "period_end"]],
                     hide_index=True, width="stretch", column_config={"amount_vnd": VND})

    # ------------------------------------------------------------ chấm điểm baseline
    with t4:
        st.subheader("Phương pháp cũ (khớp chính xác) đúng được bao nhiêu?")
        st.caption("So với bảng đáp án của dữ liệu mô phỏng. Đây là mốc để so với hệ thống Multi-Agent.")
        ev = bq.query(bq.SQL_BASELINE_EVAL)
        ev["Nguồn thật"] = ev.true_source.map(SRC_LABEL)
        traceable = ev[ev.true_source.isin(["voucher", "voucher_expired", "lead"])]
        tp = traceable[traceable.attr_method != "unattributed"].campaign_correct.sum()
        fp = (ev[ev.attr_method != "unattributed"].orders.sum() - tp)
        fn = traceable.orders.sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        untracked = ev[ev.true_source.isin(["ad_untracked", "offline_event"])].revenue.sum()
        k = st.columns(4)
        k[0].metric("Precision", f"{prec:.1%}")
        k[1].metric("Recall", f"{rec:.1%}")
        k[2].metric("F1", f"{f1:.1%}")
        k[3].metric("Doanh thu QC/offline không truy vết được", fmt_vnd(untracked))
        piv = ev.pivot_table(index="Nguồn thật", columns="attr_method", values="orders", aggfunc="sum", fill_value=0) \
                .rename(columns=METHOD_LABEL)
        st.dataframe(piv, width="stretch")
        st.markdown("**Doanh thu sàn: quảng cáo thật mang lại bao nhiêu?** (đáp án)")
        gt = bq.query(bq.SQL_MARKETPLACE_GT)
        gt["Sàn"] = gt.marketplace.map(MK_LABEL)
        gt["Nền tảng nhận / thật"] = gt.claimed_total / gt.ad_driven_true
        st.dataframe(gt[["Sàn", "gross_gmv", "claimed_total", "ad_driven_true", "non_ad_true", "Nền tảng nhận / thật",
                         "overclaim_days"]], hide_index=True, width="stretch",
                     column_config={c: VND for c in ["gross_gmv", "claimed_total", "ad_driven_true", "non_ad_true"]} |
                                   {"Nền tảng nhận / thật": st.column_config.NumberColumn(format="%.2fx")})
