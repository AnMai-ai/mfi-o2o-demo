"""Phần dùng chung của giao diện: cài đặt AI, định dạng số, CSS, nhãn tiếng Việt."""
from __future__ import annotations

import os

import streamlit as st

from core.llm import DEFAULT_MODEL, LLMClient

ss = st.session_state

PLATFORM_LABEL = {"meta": "Meta", "google": "Google", "tiktok": "TikTok", "offline": "Offline"}
PLATFORM_COLOR = {"Meta": "#2563EB", "Google": "#16A34A", "TikTok": "#DB2777", "Offline": "#F59E0B"}
ROLE_LABEL = {"social": "Tương tác & cộng đồng", "ecom_shopee": "CPAS Shopee", "ecom_lazada": "CPAS Lazada",
              "traffic": "Traffic & ghé cửa hàng", "awareness": "Video nhận diện", "ecom_tiktokshop": "GMV Max (TikTok Shop)"}


def secret(name: str, default: str = "") -> str:
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:  # noqa: BLE001
        return os.getenv(name, default)


def llm_config() -> dict:
    """Cấu hình AI hiện tại (key trong Secrets không bao giờ hiện ra giao diện)."""
    key = (ss.get("cfg_llm_key") or secret("OPENROUTER_API_KEY")).strip()
    model = (ss.get("cfg_llm_model") or secret("OPENROUTER_MODEL", DEFAULT_MODEL)).strip()
    on = ss.get("cfg_llm_on", True) and bool(key)
    return {"key": key, "model": model, "on": on}


def make_llm() -> LLMClient | None:
    c = llm_config()
    return LLMClient(api_key=c["key"], model=c["model"]) if c["on"] else None


def fmt(x: float, unit: bool = True) -> str:
    if x is None:
        return "–"
    if abs(x) >= 1e9:
        return f"{x/1e9:,.2f} tỷ"
    if abs(x) >= 1e6:
        return f"{x/1e6:,.0f} tr" if abs(x) >= 1e8 else f"{x/1e6:,.1f} tr"
    return f"{x:,.0f}đ" if unit else f"{x:,.0f}"


def platform_label(p: str) -> str:
    return PLATFORM_LABEL.get(p, p.title() if isinstance(p, str) else p)


def account_label(platform: str, role: str) -> str:
    return f"{platform_label(platform)} · {ROLE_LABEL.get(role, role)}"


def inject_css():
    st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
[data-testid="stMetricValue"] {font-size: 1.65rem;}
[data-testid="stMetricLabel"] p {white-space: normal !important; overflow: visible !important; font-size: .9rem;}
[data-testid="stMetricLabel"] div {overflow: visible !important;}
.src-pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; margin-right:6px;}
.src-real {background:#DCFCE7; color:#166534;} .src-sim {background:#FEF3C7; color:#92400E;}
.insight {border-left:4px solid var(--c); background:#F8FAFC; padding:.7rem 1rem; border-radius:6px; margin-bottom:.6rem;}
.insight b {display:block; margin-bottom:.2rem;}
</style>""", unsafe_allow_html=True)


def source_pills():
    st.markdown('<span class="src-pill src-real">● Quảng cáo Meta · Google · TikTok: số thật</span>'
                '<span class="src-pill src-sim">● Doanh thu sàn, cửa hàng, voucher, lead: mô phỏng</span>',
                unsafe_allow_html=True)


def insight(level: str, title: str, body: str):
    color = {"warning": "#F59E0B", "success": "#16A34A", "error": "#DC2626", "info": "#2563EB"}.get(level, "#64748B")
    st.markdown(f'<div class="insight" style="--c:{color}"><b>{title}</b>{body}</div>', unsafe_allow_html=True)


def chart_layout(fig, height: int = 360, legend_bottom: bool = True):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(size=13), title_font=dict(size=15), hoverlabel=dict(font_size=13))
    if legend_bottom:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, title_text=""))
    return fig
