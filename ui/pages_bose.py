"""Các trang cho khách hàng: Tổng quan · Đối soát · Hiệu quả O2O · Khuyến nghị (dữ liệu Bose)."""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.bose_agents import CASE_LABEL, MK_LABEL, ROLE_TO_MK

from . import bose_state as S
from . import period as P
from .common import (PLATFORM_COLOR, account_label, chart_layout, fmt, insight, make_llm, platform_label, source_pills, ss)

TR = 1e6


def _get():
    if not S.data_available():
        S.setup_help()
        return None
    res = S.result()
    if S.mode_banner(res):
        S.result(force_ai=True)
        st.rerun()
    out = dict(res)
    out.update(P.view(res))          # lọc theo khoảng thời gian chọn ở thanh bên
    return out


def held_banner(res) -> bool:
    """Bộ kiểm chứng phát hiện lệch → giữ báo cáo, hiện các kiểm tra bị lệch. Trả True nếu đang giữ."""
    if res.get("verified", True):
        return False
    from core.verifier import AREA_LABEL
    bad = res["verify"][res["verify"]["Trạng thái"] == "Lệch"]
    areas = ", ".join(AREA_LABEL.get(a, a) for a in res.get("review_areas", []))
    st.error(f"⛔ **Báo cáo đang bị giữ lại** — bộ kiểm chứng phát hiện {len(bad)} kiểm tra bị lệch. "
             f"Cần người duyệt xem lại: {areas}.")
    with st.expander("Các kiểm tra bị lệch"):
        st.dataframe(bad, hide_index=True, width="stretch")
    return True


def _div(a, b):
    return a / b if b else 0.0


def _full_months(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """Bỏ tháng chưa đủ dữ liệu (12/2026 mới có 3 ngày) khỏi biểu đồ theo tháng."""
    m = df[col].dt.to_period("M")
    counts = df.groupby(m)[col].nunique()
    full = counts[counts >= 25].index
    return df[m.isin(full)]


# ===================================================================== TỔNG QUAN
def overview():
    st.title("Bose Việt Nam — hiệu quả marketing Online + Offline")
    source_pills()
    res = _get()
    if not res:
        return
    data = res["data"]
    k = res["summary"]["kpi"]
    st.caption(f"Giai đoạn {k['start']:%d/%m/%Y} – {k['end']:%d/%m/%Y}")
    held_banner(res)

    mkt = k["ad_spend"] + k["offline_cost"] + k["affiliate_cost"]
    rev = k["marketplace_gmv"] + k["store_revenue"]
    c = st.columns(4)
    c[0].metric("Tổng chi marketing", fmt(mkt), help="Quảng cáo online + phí affiliate TikTok + hoạt động offline",
                border=True)
    c[1].metric("Doanh thu thật (sàn + cửa hàng)", fmt(rev), border=True)
    c[2].metric("Doanh thu / chi marketing", f"{_div(rev, mkt):.1f} lần", help="MER: mỗi đồng marketing đi kèm bao nhiêu đồng doanh thu",
                border=True)
    c[3].metric(f"Nền tảng QC tự báo ({_div(k['claimed_revenue'], k['marketplace_gmv']):.0%} GMV sàn)", fmt(k["claimed_revenue"]),
                help="Tổng doanh thu Meta CPAS, Google CPAS và GMV Max tự nhận là do quảng cáo mang lại", border=True)

    st.subheader("Điểm cần chú ý")
    links = {"warning": ("ui_reconcile", "Xem các trường hợp đối soát →"), "success": ("ui_o2o", "Xem cách tác tử gán nguồn →"),
             "error": ("ui_o2o", "Xem hiệu quả hoạt động offline →")}
    cols = st.columns(len(res["summary"]["insights"]))
    for col, (lvl, title, body) in zip(cols, res["summary"]["insights"]):
        with col:
            insight(lvl, title, body)
            target = links.get(lvl)
            if target:
                st.page_link(_PAGES[target[0]], label=target[1])

    days = (res["end"] - res["start"]).days + 1
    weekly = days <= 62
    st.subheader("Doanh thu và chi phí theo " + ("tuần" if weekly else "tháng"))
    if weekly:
        key = lambda df: df.date.dt.to_period("W-SUN").dt.start_time  # noqa: E731
        mk, pos, ads = data["marketplace"], res["attr"], data["ads"]
    else:
        key = lambda df: df.date.dt.to_period("M")  # noqa: E731
        mk = _full_months(data["marketplace"])
        months = set(key(mk))
        pos = res["attr"][key(res["attr"]).isin(months)]
        ads = data["ads"][key(data["ads"]).isin(months)]
    mm = pd.DataFrame({"GMV 3 sàn": mk.groupby(key(mk)).gross_gmv.sum(), "Cửa hàng": pos.groupby(key(pos)).amount_vnd.sum(),
                       "Nền tảng tự báo": ads.groupby(key(ads)).revenue.sum()}).fillna(0)
    mm.index = [f"Tuần {i:%d/%m}" for i in mm.index] if weekly else mm.index.strftime("%m/%Y")
    fig = go.Figure()
    fig.add_bar(name="Doanh thu 3 sàn", x=mm.index, y=mm["GMV 3 sàn"] / TR, marker_color="#4F46E5")
    fig.add_bar(name="Doanh thu cửa hàng", x=mm.index, y=mm["Cửa hàng"] / TR, marker_color="#F59E0B")
    fig.add_scatter(name="Nền tảng QC tự báo", x=mm.index, y=mm["Nền tảng tự báo"] / TR, mode="lines+markers",
                    line=dict(color="#DC2626", dash="dot", width=2))
    fig.update_layout(barmode="stack", yaxis_title="Triệu đồng", yaxis_tickformat=",")
    fig.update_traces(hovertemplate="%{y:,.0f} tr")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(chart_layout(fig, 380), width="stretch")
    sp = data["ads"].assign(Kênh=lambda x: [account_label(p, r) for p, r in zip(x.platform, x.account_role)],
                            Nền=lambda x: x.platform.map(platform_label))
    sp = sp.groupby(["Kênh", "Nền"]).spend.sum().reset_index().sort_values("spend")
    off = data["offline_costs"].amount_vnd.sum()
    sp = pd.concat([pd.DataFrame([{"Kênh": "Offline · POSM, LCD, roadshow", "Nền": "Offline", "spend": off}]), sp]) if off else sp
    fig2 = px.bar(sp, x=sp.spend / TR, y="Kênh", color="Nền", orientation="h", color_discrete_map=PLATFORM_COLOR,
                  title="Chi phí theo kênh (triệu đồng)", labels={"x": "", "Kênh": ""})
    fig2.update_traces(hovertemplate="%{x:,.1f} tr")
    c2.plotly_chart(chart_layout(fig2, 380), width="stretch")
    if not weekly:
        st.caption("Tháng chưa đủ dữ liệu (vd. 12/2026 mới có 3 ngày) không đưa vào biểu đồ theo tháng.")


# ===================================================================== ĐỐI SOÁT
def reconcile():
    st.title("Đối soát tài chính")
    st.caption("Tác tử đối soát so doanh thu các nền tảng quảng cáo tự báo với doanh thu thật trên sàn, và kiểm tra dữ liệu "
               "bán hàng tại cửa hàng. Trường hợp chắc chắn được xử lý tự động; trường hợp có độ tin cậy dưới 70% chờ người duyệt.")
    res = _get()
    if not res:
        return
    rc = res["recon"].copy()
    ss.setdefault("review", {})
    rc["Trạng thái"] = [ss["review"].get(cid, "⏳ Chờ duyệt" if nr else "✅ Tự động xử lý")
                        for cid, nr in zip(rc.case_id, rc.needs_review)]
    c = st.columns(4)
    c[0].metric("Số trường hợp phát hiện", len(rc), border=True)
    c[1].metric("Doanh thu sàn bị nhận dư", fmt(rc.loc[rc.flow == "Doanh thu sàn", "amount"].sum()), border=True)
    c[2].metric("Doanh thu cửa hàng cần điều chỉnh",
                fmt(rc.loc[rc.flow == "Cửa hàng", "amount"].abs().sum()), help="Dòng xuất trùng + đơn trả hàng", border=True)
    c[3].metric("Trường hợp chờ duyệt", int((rc["Trạng thái"] == "⏳ Chờ duyệt").sum()), border=True)

    f1, f2 = st.columns([3, 1], vertical_alignment="bottom")
    flow = f1.segmented_control("Luồng", ["Tất cả", "Doanh thu sàn", "Cửa hàng"], default="Tất cả")
    only = f2.toggle("Chỉ trường hợp chờ duyệt")
    v = rc if flow in (None, "Tất cả") else rc[rc.flow == flow]
    if only:
        v = v[v["Trạng thái"] == "⏳ Chờ duyệt"]
    src = {"llm": "AI", "llm_self_corrected": "AI (tự sửa)", "rule": "Luật", "rule_fallback": "Luật (AI lỗi)"}
    table = pd.DataFrame({"Mã": v.case_id, "Ngày": v.date.dt.strftime("%d/%m/%Y"), "Đối tượng": v.entity,
                          "Nguyên nhân": v.label, "Số tiền (tr)": v.amount / TR, "Tin cậy": v.confidence,
                          "Trạng thái": v["Trạng thái"], "Chẩn đoán bởi": v.source.map(src)})
    st.dataframe(table, hide_index=True, width="stretch", height=320,
                 column_config={"Số tiền (tr)": st.column_config.NumberColumn(format="%,.1f", width="small"),
                                "Mã": st.column_config.TextColumn(width="small"),
                                "Nguyên nhân": st.column_config.TextColumn(width="large"),
                                "Tin cậy": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})

    st.subheader("Chi tiết trường hợp")
    if len(v):
        cid = st.selectbox("Chọn trường hợp", v.case_id, format_func=lambda x: f"{x} · {rc.set_index('case_id').loc[x, 'label']}")
        r = rc.set_index("case_id").loc[cid]
        with st.container(border=True):
            st.markdown(f"**{r.label}** · {r.entity} · {r.date:%d/%m/%Y} · {r.detail}")
            st.markdown(f"**Giải thích:** {r.explanation}")
            st.markdown(f"**Đề xuất xử lý:** {r.action}")
            st.caption(f"Độ tin cậy {r.confidence:.0%} · chẩn đoán bởi {src.get(r.source, r.source)}")
            b1, b2, _ = st.columns([1, 1.2, 4])
            if b1.button("✅ Đồng ý", key=f"ok_{cid}"):
                ss["review"][cid] = "👍 Đã duyệt"
                st.rerun()
            if b2.button("✋ Cần xem lại", key=f"no_{cid}"):
                ss["review"][cid] = "🔁 Trả lại kế toán"
                st.rerun()

    with st.expander("📈 Ngày nào nền tảng quảng cáo nhận vượt doanh thu thật?", expanded=True):
        data = res["data"]
        ads, mk = data["ads"], data["marketplace"]
        e = ads[ads.account_role.isin(ROLE_TO_MK)].assign(marketplace=lambda x: x.account_role.map(ROLE_TO_MK))
        name = st.segmented_control("Sàn", list(MK_LABEL.values()), default="Shopee", key="mk_sel") or "Shopee"
        code = {v_: k_ for k_, v_ in MK_LABEL.items()}[name]
        d = mk[mk.marketplace == code].sort_values("date").set_index("date")
        cl = (e[e.marketplace == code].pivot_table(index="date", columns="platform", values="revenue", aggfunc="sum")
              .reindex(d.index).fillna(0))
        claimed = cl.sum(axis=1)
        share = (claimed / d.gross_gmv.where(d.gross_gmv > 0)).fillna(0) * 100
        over = share > 100
        detail = [" + ".join(f"{platform_label(p)} {cl.loc[i, p]/TR:,.1f} tr" for p in cl.columns if cl.loc[i, p] > 0) or "không nhận"
                  for i in d.index]
        fig = go.Figure()
        fig.add_bar(x=d.index, y=share, marker_color=["#DC2626" if o else "#93C5FD" for o in over],
                    customdata=list(zip(d.gross_gmv / TR, claimed / TR, detail)), name="% doanh thu thật bị nền tảng nhận",
                    hovertemplate="%{x|%d/%m/%Y}<br>Nền tảng nhận <b>%{y:.0f}%</b> doanh thu thật<br>"
                                  "Doanh thu thật: %{customdata[0]:,.1f} tr<br>Nền tảng nhận: %{customdata[1]:,.1f} tr"
                                  "<br>(%{customdata[2]})<extra></extra>")
        fig.add_hline(y=100, line_dash="dash", line_color="#DC2626", line_width=2, layer="above",
                      annotation_text="<b>100% = toàn bộ doanh thu thật của shop</b>", annotation_position="top right",
                      annotation_font_color="#DC2626", annotation_bgcolor="rgba(255,255,255,0.85)")
        fig.update_layout(yaxis_title="% doanh thu thật", yaxis_ticksuffix="%", showlegend=False, bargap=0.15,
                          title=f"{name}: mỗi cột là một ngày — cột đỏ là ngày nền tảng nhận nhiều hơn cả doanh thu thật")
        st.plotly_chart(chart_layout(fig, 380, legend_bottom=False), width="stretch")
        if over.any():
            st.markdown(f"🔴 **{int(over.sum())} ngày** vượt 100%: không thể có chuyện quảng cáo mang về nhiều hơn tổng doanh thu, "
                        "nên chắc chắn có đơn bị **hai nền tảng cùng tính** (Meta và Google cùng nhận một đơn). "
                        f"Cao nhất: **{share.max():.0f}%** vào ngày {share.idxmax():%d/%m}.")
        else:
            st.markdown(f"✅ {name} không có ngày nào nền tảng nhận vượt doanh thu thật. "
                        f"Trung bình nền tảng nhận {share[share > 0].mean():.0f}% doanh thu những ngày có quảng cáo.")


# ===================================================================== HIỆU QUẢ O2O
def o2o():
    st.title("Hiệu quả Online → Offline (O2O)")
    st.caption("Đơn tại cửa hàng được gán về chiến dịch quảng cáo theo thứ tự: mã voucher → số điện thoại đã để lại khi nhắn tin. "
               "Tác tử gán nguồn xử lý thêm các trường hợp nhập sai mà cách khớp chính xác bỏ sót.")
    res = _get()
    if not res:
        return
    data = res["data"]
    a, k = res["attr"], res["summary"]["kpi"]
    c = st.columns(4)
    c[0].metric("Doanh thu cửa hàng", fmt(k["store_revenue"]), border=True)
    c[1].metric("Có nguồn từ quảng cáo", fmt(k["store_attributed"]),
                f"+{fmt(k['recovered_by_agent'])} nhờ tác tử", border=True)
    c[2].metric("Tỷ lệ xác định được nguồn", f"{_div(k['store_attributed'], k['store_revenue']):.1%}", border=True)
    c[3].metric("Đơn chờ người duyệt", int(a.needs_review.sum()), border=True)

    c1, c2 = st.columns([2, 3])
    mth = a[a.method != "unattributed"].groupby(["method_label", "is_baseline"]).amount_vnd.sum().reset_index()
    mth["Cách"] = mth.is_baseline.map({True: "Khớp chính xác (cách cũ)", False: "Tác tử tìm thêm"})
    fig = px.bar(mth.sort_values("amount_vnd"), x=mth.sort_values("amount_vnd").amount_vnd / TR, y="method_label", color="Cách",
                 orientation="h", color_discrete_map={"Khớp chính xác (cách cũ)": "#94A3B8", "Tác tử tìm thêm": "#16A34A"},
                 title="Doanh thu cửa hàng có nguồn, theo cách xác định (tr)", labels={"x": "", "method_label": ""})
    fig.update_traces(hovertemplate="%{x:,.1f} tr")
    c1.plotly_chart(chart_layout(fig, 340), width="stretch")
    ads = data["ads"]
    plat = ads.groupby("platform").agg(spend=("spend", "sum")).reset_index()
    plat["store"] = plat.platform.map(a[a.method != "unattributed"].groupby("platform").amount_vnd.sum()).fillna(0)
    plat["Nền"] = plat.platform.map(platform_label)
    plat["x"] = plat.store / plat.spend
    fig2 = go.Figure()
    fig2.add_bar(name="Chi quảng cáo", x=plat["Nền"], y=plat.spend / TR, marker_color="#CBD5E1",
                 text=[fmt(v) for v in plat.spend], textposition="outside")
    fig2.add_bar(name="Doanh thu cửa hàng do quảng cáo mang lại", x=plat["Nền"], y=plat.store / TR, marker_color="#F59E0B",
                 text=[f"{fmt(v)} ({x:.1f}×)" for v, x in zip(plat.store, plat.x)], textposition="outside")
    fig2.update_layout(barmode="group", title="Mỗi nền tảng: chi bao nhiêu, mang khách ra cửa hàng bao nhiêu", yaxis_title="Triệu đồng",
                       yaxis_tickformat=",")
    fig2.update_traces(hovertemplate="%{y:,.1f} tr", cliponaxis=False)
    c2.plotly_chart(chart_layout(fig2, 340), width="stretch")

    st.subheader("Chiến dịch mang khách ra cửa hàng")
    camp = ads.groupby(["platform", "account_role", "campaign_name"]).agg(spend=("spend", "sum"), online=("revenue", "sum")).reset_index()
    st_c = a[a.method != "unattributed"].groupby("campaign_name").agg(orders=("txn_id", "size"), store=("amount_vnd", "sum"))
    camp = camp.merge(st_c, left_on="campaign_name", right_index=True)
    camp = camp.sort_values("store", ascending=False)
    camp["roas"] = (camp.online + camp.store) / camp.spend
    st.dataframe(pd.DataFrame({"Chiến dịch": camp.campaign_name, "Doanh thu cửa hàng (tr)": camp.store / TR,
                               "Đơn": camp.orders, "Chi phí (tr)": camp.spend / TR, "ROAS gộp O2O": camp.roas,
                               "Kênh": [account_label(p, r) for p, r in zip(camp.platform, camp.account_role)]}),
                 hide_index=True, width="stretch", height=300,
                 column_config={"Chiến dịch": st.column_config.TextColumn(width="large"),
                                "Đơn": st.column_config.NumberColumn(width="small"),
                                "Chi phí (tr)": st.column_config.NumberColumn(format="%,.1f", width="small"),
                                "Doanh thu cửa hàng (tr)": st.column_config.NumberColumn(format="%,.1f"),
                                "ROAS gộp O2O": st.column_config.NumberColumn(format="%.1f",
                                                                             help="(Doanh thu online nền tảng báo + doanh thu cửa hàng) / chi phí")})

    st.subheader("Hoạt động marketing offline có đáng tiền?")
    off = res["offline"]
    st.dataframe(pd.DataFrame({"Hoạt động": off.activity.map({"POSM": "POSM tại quầy", "LCD_mall": "Màn hình LCD TTTM",
                                                               "roadshow": "Roadshow"}).fillna(off.activity),
                               "Cửa hàng": off.stores, "Thời gian": off.period, "Chi phí (tr)": off.cost / TR,
                               "Doanh thu tăng thêm ước tính (tr)": pd.to_numeric(off.uplift, errors="coerce") / TR, "Kết luận": off.verdict}),
                 hide_index=True, width="stretch",
                 column_config={"Chi phí (tr)": st.column_config.NumberColumn(format="%,.0f", width="small"),
                                "Doanh thu tăng thêm ước tính (tr)": st.column_config.NumberColumn(format="%,.0f"),
                                "Kết luận": st.column_config.TextColumn(width="large")})
    st.caption("Doanh thu tăng thêm = doanh thu cửa hàng trong thời gian chạy − mức nền (trung bình 28 ngày trước đó, cùng cửa hàng).")

    with st.expander(f"🔍 {int((~a.is_baseline & a.method.ne('unattributed')).sum())} đơn tác tử tìm thêm — xem tác tử đã khớp thế nào"):
        ext = a[~a.is_baseline & a.method.ne("unattributed")]
        st.dataframe(pd.DataFrame({"Mã đơn": ext.txn_id, "Ngày": ext.date.dt.strftime("%d/%m"), "Cửa hàng": ext.store_name,
                                   "Khách nhập": ext.voucher_code_raw.fillna(ext.phone_raw), "Cách khớp": ext.method_label,
                                   "Chiến dịch": ext.campaign_name, "Ghi chú": ext.note, "Tin cậy": ext.confidence,
                                   "Doanh thu (tr)": ext.amount_vnd / TR}),
                     hide_index=True, width="stretch",
                     column_config={"Doanh thu (tr)": st.column_config.NumberColumn(format="%,.2f"),
                                    "Tin cậy": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent")})
    rv = a[a.needs_review]
    if len(rv):
        with st.expander(f"⏳ {len(rv)} đơn có nhiều chiến dịch cùng khớp — chờ người chọn"):
            st.dataframe(pd.DataFrame({"Mã đơn": rv.txn_id, "Ngày": rv.date.dt.strftime("%d/%m"), "Cửa hàng": rv.store_name,
                                       "Khách nhập": rv.voucher_code_raw.fillna(rv.phone_raw), "Ghi chú": rv.note}),
                         hide_index=True, width="stretch")


# ===================================================================== KHUYẾN NGHỊ
def recommend():
    st.title("Khuyến nghị cho lãnh đạo")
    res = _get()
    if not res:
        return
    summ = res["summary"]
    held = held_banner(res)
    with st.container(border=True):
        if summ.get("text") and not held:
            st.markdown(summ["text"])
            st.caption("Do tác tử tổng hợp (AI) viết dựa trên kết quả của các tác tử.")
        else:
            for lvl, t, d in summ["insights"]:
                insight(lvl, t, d)
            st.caption("Bản tóm tắt AI được viết cho **toàn giai đoạn** — chọn *Toàn giai đoạn* ở thanh bên để xem."
                       if not res["full"] and res.get("summary_full_text") else
                       "Bấm **🧠 Phân tích bằng AI** ở trên để tác tử tổng hợp viết bản tóm tắt và đề xuất.")

    b = summ.get("budget")
    if b is not None and len(b):
        st.subheader("Đề xuất ngân sách theo quy tắc")
        st.caption(f"ROAS gộp = (doanh thu trực tuyến sau đối soát + doanh thu cửa hàng đã gán) / chi phí. "
                   f"Bình quân: {summ['kpi'].get('avg_roas', 0):.1f}. Tăng 15% nếu ≥ 1,15 × bình quân; "
                   "giảm 20% nếu ≤ 0,75 × bình quân; chiến dịch chiếm dưới 1% chi phí thì giữ nguyên.")
        view = b[["platform", "campaign_name", "spend", "roas_claimed", "roas", "cac", "action", "change_pct", "reason"]].rename(columns={
            "platform": "Nền tảng", "campaign_name": "Chiến dịch", "spend": "Chi phí", "roas_claimed": "ROAS tự báo",
            "roas": "ROAS gộp", "cac": "CAC", "action": "Đề xuất", "change_pct": "Mức (%)", "reason": "Lý do"})
        st.dataframe(view, hide_index=True, width="stretch",
                     column_config={"Chi phí": st.column_config.NumberColumn(format="%,.0f"),
                                    "CAC": st.column_config.NumberColumn(format="%,.0f"),
                                    "ROAS tự báo": st.column_config.NumberColumn(format="%.2f"),
                                    "ROAS gộp": st.column_config.NumberColumn(format="%.2f")})

    st.subheader("💬 Hỏi đáp trên dữ liệu")
    llm = make_llm()
    if not llm:
        st.info("Cần bật AI (trang Cài đặt AI) để dùng hỏi đáp.")
        return
    ss.setdefault("chat_bose", [])
    for role, msg in ss["chat_bose"]:
        st.chat_message(role).markdown(msg)
    q = st.chat_input("Ví dụ: Chiến dịch nào kéo khách ra cửa hàng hiệu quả nhất? Có nên tiếp tục roadshow không?")
    if q:
        st.chat_message("user").markdown(q)
        data = res["data"]
        a = res["attr"]
        ctx = {"kpi": {k: (round(float(v)) if not hasattr(v, "strftime") else str(v.date())) for k, v in summ["kpi"].items()},
               "theo_nen_tang": summ["by_platform"].round(0).to_dict("records"),
               "chien_dich_cua_hang": a[a.method != "unattributed"].groupby("campaign_name").amount_vnd.agg(["size", "sum"])
                                      .sort_values("sum", ascending=False).head(15).reset_index().to_dict("records"),
               "chi_phi_chien_dich": data["ads"].groupby("campaign_name").spend.sum().sort_values(ascending=False).head(20).round(0).to_dict(),
               "doi_soat": res["recon"][["case_id", "label", "entity", "amount", "confidence"]].head(40).to_dict("records"),
               "de_xuat_ngan_sach": summ["budget"][["campaign_name", "spend", "roas", "cac", "action", "change_pct"]].round(2).to_dict("records")
                                    if "budget" in summ else [],
               "hoat_dong_offline": res["offline"].drop(columns=["actual", "baseline"]).round(2).to_dict("records")}
        sys_p = (f"Khoảng thời gian đang xem: {P.label()}. "
                 "Bạn là trợ lý phân tích tài chính - marketing cho Bose Việt Nam. Chỉ trả lời dựa trên dữ liệu JSON; "
                 "nếu dữ liệu không có thì nói rõ. Tiếng Việt, ngắn gọn, dẫn số liệu (tỷ/triệu đồng).\n\nDỮ LIỆU:\n"
                 + json.dumps(ctx, ensure_ascii=False, default=str))
        hist = "\n".join(f"{x}: {y}" for x, y in ss["chat_bose"][-6:])
        try:
            ans = llm.chat(sys_p, (hist + "\nuser: " + q) if hist else q, temperature=0.2)
        except Exception as e:  # noqa: BLE001
            ans = ("⏳ Dịch vụ AI đang quá tải (giới hạn số lượt gọi). Bạn đợi khoảng 30 giây rồi hỏi lại nhé."
                   if "429" in str(e) else f"⚠️ Gọi AI lỗi: {str(e)[:200]}")
        st.chat_message("assistant").markdown(ans)
        ss["chat_bose"] += [("user", q), ("assistant", ans)]


_PAGES: dict = {}   # app.py điền st.Page để dùng cho st.page_link
