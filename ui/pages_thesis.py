"""Các trang cho hội đồng luận văn: Đánh giá · Kiến trúc hệ thống · Cài đặt AI."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from core.llm import DEFAULT_MODEL

from . import bose_state as S
from .common import chart_layout, fmt, llm_config, secret, ss


def evaluation():
    st.title("Đánh giá: Multi-Agent so với phương pháp cũ")
    st.caption("Dữ liệu cửa hàng và sàn là mô phỏng có **bảng đáp án** (biết trước nguồn thật của từng đơn), "
               "nên đo được chính xác mỗi phương pháp đúng bao nhiêu. Phương pháp cũ = khớp chính xác mã voucher / số điện thoại.")
    if not S.data_available():
        S.setup_help()
        return
    res = S.result()
    if S.mode_banner(res):
        S.result(force_ai=True)
        st.rerun()
    ev = res["eval"]
    o = ev["o2o"].set_index("Phương pháp")
    base, agent = o.iloc[0], o.iloc[1]
    st.subheader("1. Gán nguồn đơn cửa hàng về chiến dịch quảng cáo")
    c = st.columns(4)
    c[0].metric("F1 — Multi-Agent", f"{agent.F1:.1%}", f"{(agent.F1-base.F1)*100:+.1f} điểm so với cách cũ", border=True)
    c[1].metric(f"Recall — cách cũ {base.Recall:.1%}", f"{agent.Recall:.1%}",
                help="Trong các đơn thật sự đến từ quảng cáo (có dấu vết), bắt được bao nhiêu phần trăm", border=True)
    c[2].metric(f"Precision — cách cũ {base.Precision:.1%}", f"{agent.Precision:.1%}",
                help="Trong các đơn đã gán, bao nhiêu phần trăm gán đúng chiến dịch", border=True)
    c[3].metric("Doanh thu gán đúng thêm", fmt(agent["Doanh thu gán đúng"] - base["Doanh thu gán đúng"]), border=True)
    c1, c2 = st.columns([1, 1])
    m = ev["o2o"].melt(id_vars="Phương pháp", value_vars=["Precision", "Recall", "F1"], var_name="Chỉ số", value_name="Giá trị")
    fig = px.bar(m, x="Chỉ số", y="Giá trị", color="Phương pháp", barmode="group", text_auto=".1%",
                 color_discrete_sequence=["#94A3B8", "#4F46E5"])
    fig.update_yaxes(range=[0, 1.08], tickformat=".0%", title="")
    fig.update_xaxes(title="")
    c1.plotly_chart(chart_layout(fig, 340), width="stretch")
    c2.markdown(f"**Theo từng loại dữ liệu** ({ev['traceable']} đơn có dấu vết)")
    c2.dataframe(ev["by_kind"], hide_index=True, width="stretch")
    st.dataframe(ev["o2o"], hide_index=True, width="stretch",
                 column_config={"Precision": st.column_config.NumberColumn(format="percent"),
                                "Recall": st.column_config.NumberColumn(format="percent"),
                                "F1": st.column_config.NumberColumn(format="percent"),
                                "Doanh thu gán đúng": st.column_config.NumberColumn(format="%,.0f")})
    st.info(f"Giới hạn: {fmt(ev['untracked'])} doanh thu cửa hàng chịu tác động của quảng cáo hoặc roadshow nhưng khách "
            "không để lại voucher/số điện thoại — không phương pháp gán theo đơn nào xác định được. Phần này cần mô hình "
            "đo lường tăng thêm (incrementality / MMM), là hướng phát triển của đề tài.")

    st.subheader("2. Phát hiện chênh lệch đối soát")
    st.dataframe(ev["recon"], hide_index=True, width="stretch")
    st.caption("Phương pháp cũ kiểm tra từng nền tảng riêng lẻ (doanh thu Meta ≤ GMV? Google ≤ GMV?) nên không thấy ngày "
               "hai nền tảng cùng nhận một đơn; agent cộng chéo các nguồn nên phát hiện được.")

    st.subheader("3. Vận hành")
    c = st.columns(4)
    c[0].metric("Thời gian chạy", f"{res['seconds']} giây", border=True)
    c[1].metric("Lượt gọi AI", res["llm_calls"], border=True)
    c[2].metric("Lần AI tự sửa JSON sai", res["llm_retries"], border=True)
    rc, a = res["recon"], res["attr"]
    c[3].metric("Tỷ lệ chuyển người duyệt", f"{(rc.needs_review.sum() + a.needs_review.sum()) / (len(rc) + (a.method != 'unattributed').sum() + a.needs_review.sum()):.1%}",
                border=True)
    st.dataframe(pd.DataFrame(res["trace"]), hide_index=True, width="stretch")
    st.subheader("4. Bộ kiểm chứng độc lập")
    if "verify" in res:
        v = res["verify"]
        n_ok = int((v["Trạng thái"] == "Đạt").sum())
        c = st.columns(2)
        c[0].metric("Kiểm tra đạt", f"{n_ok}/{len(v)}", border=True)
        f = res.get("faults")
        if f is not None and len(f):
            app = f[f["Phát hiện"] != "Không áp dụng"]
            c[1].metric("Lỗi cài sẵn bị phát hiện", f"{int((app['Phát hiện'] == 'Có').sum())}/{len(app)}", border=True)
        st.dataframe(v, hide_index=True, width="stretch")
        if f is not None:
            st.markdown("**Thử khả năng phát hiện: cố ý làm sai kết quả theo 10 kiểu, mỗi lần một kiểu**")
            st.dataframe(f, hide_index=True, width="stretch")
    st.page_link(_PAGES["ui_legacy"], label="Xem thêm: benchmark trên bộ dữ liệu mẫu 12 tháng (đối soát hóa đơn, sao kê) →")


ARCH = """
digraph G { rankdir=TB; bgcolor="transparent"; nodesep=0.6; ranksep=0.35;
 node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=16, fillcolor="#EEF2FF", color="#6366F1", margin="0.25,0.12"];
 edge [fontname="Helvetica", fontsize=11, color="#64748B"];
 SRC [label="Nguồn dữ liệu\\nMeta · Google · TikTok (thật)\\nSàn · POS · voucher · lead", fillcolor="#F1F5F9", color="#94A3B8"];
 BQ  [label="BigQuery\\nraw → staging → mart", fillcolor="#F1F5F9", color="#94A3B8"];
 I [label="Data Ingestion Agent\\nđọc, chuẩn hóa, kiểm tra"];
 R [label="Financial Reconciliation Agent\\nphát hiện → AI chẩn đoán\\n→ kiểm tra schema → tự sửa"];
 A [label="Marketing ROI / O2O Agent\\nkhớp chính xác → khớp mờ\\n→ AI chọn ca mơ hồ"];
 P [label="Supervisor Agent\\nđiều phối, tổng hợp, khuyến nghị"];
 H [label="Người duyệt\\n(độ tin cậy < 70%)", fillcolor="#FEF3C7", color="#F59E0B"];
 D [label="Dashboard\\nlãnh đạo · kế toán · marketer", fillcolor="#DCFCE7", color="#16A34A"];
 {rank=same; R; H;}
 SRC -> BQ -> I -> R -> A -> P -> D; R -> H [style=dashed, label=" tin cậy < 70%"]; A -> H [style=dashed]; H -> P [style=dashed];
}"""


def architecture():
    st.title("Kiến trúc hệ thống")
    c1, c2 = st.columns([1, 1.25])
    with c1:
        st.graphviz_chart(ARCH, width="stretch")
    with c2:
        st.subheader("Vai trò từng agent")
        for name, what, ai in [
            ("📥 Data Ingestion", "Đọc file xuất từ nền tảng, hóa đơn PDF và bảng BigQuery; nhận diện nền tảng, ánh xạ cột Anh/Việt, "
             "chuẩn hóa số và ngày, ghi lại dòng lỗi.", "Hóa đơn PDF không đọc được bằng mẫu cố định."),
            ("🧾 Financial Reconciliation", "So doanh thu các nền tảng quảng cáo tự báo với doanh thu thật trên sàn; phát hiện "
             "đếm trùng, dòng POS xuất trùng, đơn trả hàng; đề xuất cách xử lý.",
             "Giải thích nguyên nhân từng ca. Kết quả được kiểm tra bằng Pydantic, sai thì AI tự sửa, lỗi mạng thì dùng luật."),
            ("🏬 Marketing ROI / O2O", "Gán đơn cửa hàng về chiến dịch: khớp chính xác → khớp mờ voucher và số điện thoại gõ sai; "
             "đo hiệu quả roadshow, màn hình LCD.", "Một đơn khớp nhiều chiến dịch → chọn theo ngày, cửa hàng, tên chiến dịch."),
            ("🧭 Supervisor", "Điều phối thứ tự chạy, gom các ca cần người duyệt, rút ra điểm cần chú ý.",
             "Viết tóm tắt cho lãnh đạo và trả lời hỏi đáp trên dữ liệu."),
        ]:
            with st.container(border=True):
                st.markdown(f"**{name}**  \n{what}")
                st.caption("Dùng AI khi: " + ai)
    st.subheader("Nguồn dữ liệu")
    st.dataframe(pd.DataFrame([
        {"Bảng": "Quảng cáo Meta (3 tài khoản), Google (2), TikTok (2) + GMV Max", "Nguồn": "Thật — xuất từ nền tảng",
         "Giai đoạn": "06–12/2026"},
        {"Bảng": "Doanh thu theo ngày Shopee, Lazada, TikTok Shop", "Nguồn": "Mô phỏng bám theo doanh thu quảng cáo thật",
         "Giai đoạn": "06–12/2026"},
        {"Bảng": "Giao dịch POS 3 cửa hàng, voucher, lead nhắn tin", "Nguồn": "Mô phỏng, cài sẵn lỗi nhập liệu thực tế",
         "Giai đoạn": "06–12/2026"},
        {"Bảng": "Chi phí POSM, LCD, roadshow", "Nguồn": "Mô phỏng", "Giai đoạn": "06–11/2026"},
        {"Bảng": "Bảng đáp án (nguồn thật của từng đơn, phần doanh thu do quảng cáo)", "Nguồn": "Sinh cùng dữ liệu mô phỏng",
         "Giai đoạn": "Chỉ dùng để chấm điểm"},
    ]), hide_index=True, width="stretch")
    st.caption("Công nghệ: Python · LangGraph · Pydantic · OpenRouter (DeepSeek V4.1 Flash) · Google BigQuery · Streamlit Community Cloud.")


def settings():
    st.title("Cài đặt AI")
    cfg = llm_config()
    has_secret = bool(secret("OPENROUTER_API_KEY"))
    ss["cfg_llm_on"] = st.toggle("Cho các agent dùng AI (LLM)", value=ss.get("cfg_llm_on", True),
                                 help="Tắt: agent dùng bộ luật dự phòng, chạy offline, không tốn phí.")
    if has_secret:
        st.caption("🔐 Đã có khóa OpenRouter trong Secrets của app (không hiển thị).")
    ss["cfg_llm_key"] = st.text_input("Dùng khóa OpenRouter khác (tùy chọn)", type="password", value=ss.get("cfg_llm_key", ""))
    ss["cfg_llm_model"] = st.text_input("Model", value=ss.get("cfg_llm_model") or secret("OPENROUTER_MODEL", DEFAULT_MODEL))
    st.caption("Trạng thái: " + ("🧠 AI đang bật" if llm_config()["on"] else "⚙️ Chế độ luật"))
    if cfg["key"] and st.button("🔌 Kiểm tra kết nối"):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", timeout=30,
                              headers={"Authorization": f"Bearer {cfg['key']}"},
                              json={"model": cfg["model"], "max_tokens": 5, "messages": [{"role": "user", "content": "ping"}]})
            (st.success if r.ok else st.error)(f"HTTP {r.status_code}" + ("" if r.ok else f": {r.text[:300]}"))
        except Exception as e:  # noqa: BLE001
            st.error(f"Lỗi mạng: {str(e)[:300]}")
    st.divider()
    st.markdown("**Dữ liệu**")
    st.caption("Kho dữ liệu: " + ("✅ đã kết nối BigQuery (project mfi-o2o-thesis)" if S.data_available() else "❌ chưa kết nối"))
    if st.button("Tải lại dữ liệu từ BigQuery"):
        S.get_data.clear()
        S._RESULTS.clear()
        st.success("Đã xóa bộ nhớ đệm, các trang sẽ đọc lại dữ liệu.")


_PAGES: dict = {}
