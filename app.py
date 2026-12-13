"""
MFI-O2O — Multi-Agent đối soát & phân tích hiệu quả chi phí marketing Online–Offline.
Demo luận văn thạc sĩ MIS (HCMUT) — Mai Xuân An. Bối cảnh: Bose Việt Nam.
Chạy:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="MFI-O2O · Bose", page_icon="📊", layout="wide")

from ui import pages_bose as B  # noqa: E402
from ui import pages_thesis as T  # noqa: E402
from ui import period as P  # noqa: E402
from ui.common import inject_css, llm_config  # noqa: E402

inject_css()

pages = {
    "Bose Việt Nam": [
        st.Page(B.overview, title="Tổng quan", icon="🏠", url_path="tong-quan", default=True),
        st.Page(B.reconcile, title="Đối soát tài chính", icon="🧾", url_path="doi-soat"),
        st.Page(B.o2o, title="Hiệu quả Online → Offline", icon="🏬", url_path="o2o"),
        st.Page(B.recommend, title="Khuyến nghị & hỏi đáp", icon="💡", url_path="khuyen-nghi"),
    ],
    "Luận văn": [
        st.Page(T.evaluation, title="Đánh giá độ chính xác", icon="🧪", url_path="danh-gia"),
        st.Page(T.architecture, title="Kiến trúc hệ thống", icon="🧩", url_path="kien-truc"),
    ],
    "Công cụ": [
        st.Page("ui/legacy_demo.py", title="Thử với dữ liệu mẫu / tải file", icon="📂", url_path="thu-nghiem"),
        st.Page(T.settings, title="Cài đặt AI", icon="⚙️", url_path="cai-dat"),
    ],
}
ids = {"ui_overview": 0, "ui_reconcile": 1, "ui_o2o": 2}
B._PAGES.update({k: pages["Bose Việt Nam"][i] for k, i in ids.items()})
T._PAGES.update({"ui_legacy": pages["Công cụ"][0]})

nav = st.navigation(pages)
with st.sidebar:
    P.picker()
    st.divider()
    st.markdown("### 📊 MFI-O2O")
    st.caption("Hệ thống đa tác tử đối soát & đo hiệu quả marketing Online–Offline · Luận văn MIS, ĐH Bách Khoa TP.HCM")
    st.caption("AI: " + ("🧠 đang bật" if llm_config()["on"] else "⚙️ chế độ quy tắc"))
nav.run()
