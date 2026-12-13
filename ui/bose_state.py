"""
Nạp dữ liệu Bose và chạy các agent, có bộ nhớ đệm DÙNG CHUNG cho mọi người xem:
- Lần đầu mở app: agent chạy chế độ luật (vài giây) để có số ngay.
- Bấm "Phân tích bằng AI": agent gọi LLM song song (có thanh tiến độ); kết quả được giữ lại cho mọi phiên
  đến khi app khởi động lại, nên người xem sau mở ra là có ngay.
"""
from __future__ import annotations

import os
import threading
import time

import streamlit as st

from core import bose_agents as A
from core.bose_data import load_raw

from .common import llm_config, make_llm

_LOCK = threading.Lock()
_RESULTS: dict = {}          # {"rule": {...}, "llm:<model>": {...}}  dùng chung giữa các phiên


def data_available() -> bool:
    if os.getenv("BOSE_LOCAL_DIR"):
        return True
    from core import bq
    return bq.available()


@st.cache_data(ttl=3600, show_spinner="Đang đọc dữ liệu từ BigQuery…")
def get_data() -> dict:
    if os.getenv("BOSE_LOCAL_DIR"):
        return load_raw("local")
    from core import bq
    return load_raw("bq", query=bq.query)


def _run(mode_key: str, llm) -> dict:
    data = get_data()
    bar = st.progress(0.0, text="Đang khởi động các tác tử…") if llm else None

    def cb(frac, text):
        if bar:
            bar.progress(min(max(frac, 0.0), 1.0), text=text)
    res = A.run_all(data, llm, progress=cb)
    res["eval"] = A.evaluate(data, res)
    from core import verifier as V
    res["faults"] = V.inject_faults(data, res)   # thử 10 kiểu lỗi cài sẵn (trang Đánh giá)
    res["mode"] = "AI (LLM)" if llm else "Luật (không dùng AI)"
    from datetime import datetime, timedelta, timezone
    res["finished_at"] = (datetime.now(timezone.utc) + timedelta(hours=7)).strftime("%H:%M %d/%m")
    if bar:
        bar.empty()
    with _LOCK:
        _RESULTS[mode_key] = res
    return res


def result(force_ai: bool = False) -> dict | None:
    """Kết quả tốt nhất đang có; nếu chưa có thì chạy chế độ luật (nhanh)."""
    if not data_available():
        return None
    cfg = llm_config()
    ai_key = f"llm:{cfg['model']}"
    if force_ai and cfg["on"]:
        with st.status("Các tác tử đang phân tích bằng AI…", expanded=True) as s:
            res = _run(ai_key, make_llm())
            s.update(label=f"Xong trong {res['seconds']} giây · {res['llm_calls']} lượt gọi AI", state="complete")
        return res
    if ai_key in _RESULTS and cfg["on"]:
        return _RESULTS[ai_key]
    if "rule" not in _RESULTS:
        with st.spinner("Các tác tử đang xử lý dữ liệu…"):
            _run("rule", None)
    return _RESULTS["rule"]


def setup_help():
    st.warning("Chưa kết nối được kho dữ liệu BigQuery.")
    st.markdown("Quản trị viên cần dán khóa service account vào **Settings → Secrets** của app:\n"
                "```toml\nGCP_SA_JSON = '''\n{ …nội dung file .json… }\n'''\n```")


def mode_banner(res: dict):
    """Dòng trạng thái nhỏ: đang dùng AI hay luật, kèm nút chạy AI."""
    cfg = llm_config()
    c1, c2 = st.columns([5, 1.4], vertical_alignment="center")
    if res["mode"].startswith("AI"):
        c1.caption(f"🧠 Phân tích bằng AI ({res['llm_model']}) lúc {res['finished_at']} · "
                   f"{res['llm_calls']} lượt gọi · {res['seconds']} giây")
        if res.get("llm_rate_limited"):
            c1.caption("⚠️ Dịch vụ AI đang giới hạn số lượt gọi nên một phần trường hợp dùng quy tắc dự phòng. Thử **Chạy lại** sau ít phút.")
        return c2.button("🔄 Chạy lại", width="stretch", help="Cho các tác tử phân tích lại từ đầu")
    if cfg["on"]:
        c1.caption("⚙️ Đang hiển thị kết quả chẩn đoán bằng quy tắc. Bấm để các tác tử dùng AI giải thích từng trường hợp "
                   "và xử lý trường hợp mơ hồ (khoảng 20–40 giây).")
        return c2.button("🧠 Phân tích bằng AI", type="primary", width="stretch")
    c1.caption("⚙️ Chế độ luật (chưa bật AI — xem trang Cài đặt AI).")
    return False
