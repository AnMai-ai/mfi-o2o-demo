"""Bộ chọn khoảng thời gian (thanh bên) và hàm lọc kết quả agent theo khoảng đó."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from core import bose_agents as A

from . import bose_state as S
from .common import ss

PRESETS = ["Toàn giai đoạn", "30 ngày gần nhất", "90 ngày gần nhất", "Chọn theo tháng", "Tự chọn khoảng ngày"]


def _bounds() -> tuple[date, date] | None:
    if not S.data_available():
        return None
    try:
        ads = S.get_data()["ads"]
    except Exception:  # noqa: BLE001
        return None
    return ads.date.min().date(), ads.date.max().date()


def picker():
    """Vẽ bộ chọn trong thanh bên; lưu (start, end) vào ss['period']."""
    b = _bounds()
    if not b:
        return
    lo, hi = b
    st.markdown("**🗓️ Khoảng thời gian**")
    mode = st.selectbox("Khoảng thời gian", PRESETS, key="period_mode", label_visibility="collapsed")
    if mode == "30 ngày gần nhất":
        start, end = max(lo, hi - timedelta(days=29)), hi
    elif mode == "90 ngày gần nhất":
        start, end = max(lo, hi - timedelta(days=89)), hi
    elif mode == "Chọn theo tháng":
        months = pd.period_range(lo, hi, freq="M")
        labels = [f"{m.month:02d}/{m.year}" for m in months]
        pick = st.multiselect("Tháng", labels, default=labels[-2:-1] or labels[-1:], key="period_months")
        if not pick:
            pick = labels
        chosen = [months[labels.index(x)] for x in pick]
        start = max(lo, min(m.start_time.date() for m in chosen))
        end = min(hi, max(m.end_time.date() for m in chosen))
    elif mode == "Tự chọn khoảng ngày":
        r = st.date_input("Từ ngày – đến ngày", value=ss.get("period_custom", (lo, hi)), min_value=lo, max_value=hi,
                          format="DD/MM/YYYY", key="period_custom")
        start, end = (r[0], r[1]) if isinstance(r, (tuple, list)) and len(r) == 2 else (lo, hi)
    else:
        start, end = lo, hi
    ss["period"] = (start, end)
    ss["period_full"] = (start, end) == (lo, hi)
    st.caption(f"{start:%d/%m/%Y} – {end:%d/%m/%Y} · {(end - start).days + 1} ngày · áp dụng cho các trang Bose")


def current() -> tuple[pd.Timestamp, pd.Timestamp, bool]:
    b = _bounds()
    start, end = ss.get("period", b or (date(2000, 1, 1), date(2100, 1, 1)))
    return pd.Timestamp(start), pd.Timestamp(end), ss.get("period_full", True)


def label() -> str:
    s, e, full = current()
    return "toàn giai đoạn" if full else f"{s:%d/%m/%Y} – {e:%d/%m/%Y}"


def view(res: dict) -> dict:
    """Lọc dữ liệu + kết quả agent theo khoảng đã chọn; tính lại chỉ số và điểm cần chú ý cho khoảng đó."""
    s, e, full = current()
    data = S.get_data()
    if full:
        return {"data": data, "recon": res["recon"], "attr": res["attr"], "offline": res["offline"],
                "summary": res["summary"], "full": True, "start": s, "end": e}
    inr = lambda df, c="date": df[(df[c] >= s) & (df[c] <= e)]  # noqa: E731
    d = dict(data)
    for k in ("ads", "marketplace", "pos"):
        d[k] = inr(data[k])
    oc = data["offline_costs"]
    oc = oc[(oc.period_end >= s) & (oc.period_start <= e)].copy()
    # phân bổ chi phí theo số ngày của hoạt động nằm trong khoảng đã chọn
    total_days = (oc.period_end - oc.period_start).dt.days + 1
    in_days = (oc.period_end.clip(upper=e) - oc.period_start.clip(lower=s)).dt.days + 1
    oc["amount_vnd"] = oc.amount_vnd * (in_days / total_days)
    d["offline_costs"] = oc
    recon = inr(res["recon"]) if len(res["recon"]) else res["recon"]
    attr = inr(res["attr"])
    off = res["offline"][res["offline"].invoice_id.isin(d["offline_costs"].invoice_id)]
    summ = A.summarize(d, recon, attr, off)
    summ["text"] = None
    return {"summary_full_text": res["summary"].get("text"),"data": d, "recon": recon, "attr": attr, "offline": off, "summary": summ, "full": False,
            "start": s, "end": e}
