"""
Supervisor Agent: điều phối luồng bằng LangGraph StateGraph.

  START -> ingest -> (lỗi nghiêm trọng?) -> reconcile -> analyze_roi -> recommend -> END
                         └──────────── halt ─────────────────────────────────────┘
Mỗi node ghi vết (trace) thời gian chạy và số ca chuyển con người duyệt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from . import ingestion as ing
from . import o2o
from .llm import LLMClient
from .reconciliation import detect_cost, detect_revenue, diagnose


class State(TypedDict, total=False):
    inputs: dict            # {"ads": [(name, bytes)], "invoices": [(name, bytes)], "bank": bytes, ...}
    llm: Any
    ads: pd.DataFrame
    invoices: pd.DataFrame
    bank: pd.DataFrame
    online: pd.DataFrame
    pos: pd.DataFrame
    leads: pd.DataFrame
    vouchers: pd.DataFrame
    ingest_report: dict
    recon: pd.DataFrame
    sales: pd.DataFrame
    acc_metrics: pd.DataFrame
    trend: pd.DataFrame
    blended: dict
    recs: list
    summary: str
    trace: list
    halt_reason: str


def _trace(state, node, t0, **kw):
    state.setdefault("trace", []).append({"node": node, "seconds": round(time.time() - t0, 2), **kw})


def node_ingest(state: State) -> State:
    t0 = time.time()
    inp, llm = state["inputs"], state.get("llm")
    ads_recs, ads_reps = [], []
    for name, data in inp["ads"]:
        recs, rep = ing.ingest_ads_file(name, data)
        ads_recs += recs; ads_reps.append(rep)
    invs, inv_reps = [], []
    for name, data in inp["invoices"]:
        inv, rep = ing.ingest_invoice_pdf(name, data, llm)
        if inv:
            invs.append(inv)
        inv_reps.append(rep)
    bank = ing.read_table(inp["bank"])
    bank["date"] = pd.to_datetime(bank["date"])
    pos = ing.read_table(inp["pos"]); pos["date"] = pd.to_datetime(pos["date"])
    state.update(ads=ing.ads_to_frame(ads_recs), invoices=ing.invoices_to_frame(invs), bank=bank,
                 online=ing.read_table(inp["online"]), pos=pos, leads=ing.read_table(inp["leads"]),
                 vouchers=ing.read_table(inp["vouchers"]),
                 ingest_report={"ads": ads_reps, "invoices": inv_reps})
    if state["ads"].empty:
        state["halt_reason"] = "Không đọc được dòng dữ liệu ads nào — cần người kiểm tra file đầu vào."
    _trace(state, "Data Ingestion Agent", t0, ads_rows=len(ads_recs), invoices=len(invs),
           invoice_failed=sum(1 for r in inv_reps if r["error"]))
    return state


def route_after_ingest(state: State) -> str:
    return "halt" if state.get("halt_reason") else "reconcile"


def node_reconcile(state: State) -> State:
    t0 = time.time()
    cases = detect_cost(state["ads"], state["invoices"], state["bank"],
                        state["inputs"].get("check_payments", True)) + detect_revenue(state["pos"], state["bank"])
    state["recon"] = diagnose(cases, state.get("llm"))
    _trace(state, "Financial Reconciliation Agent", t0, cases=len(cases),
           needs_review=int(state["recon"]["needs_review"].sum()) if len(cases) else 0)
    return state


def node_analyze(state: State) -> State:
    t0 = time.time()
    sales, _ = o2o.attribute(state["ads"], state["online"], state["pos"], state["leads"], state["vouchers"])
    state["sales"] = sales
    state["acc_metrics"] = o2o.metrics(state["ads"], sales, ["account_id", "platform"])
    state["trend"] = o2o.metrics(state["ads"], sales, ["account_id", "platform", "period"])
    state["blended"] = o2o.blended(state["ads"], sales)
    _trace(state, "Marketing ROI Analytics Agent", t0, sales_rows=len(sales))
    return state


SUMMARY_PROMPT = """Bạn là Supervisor Agent báo cáo cho Giám đốc (C-level) và Marketing Manager.
Dựa trên dữ liệu JSON, viết bản tóm tắt tiếng Việt ngắn gọn (tối đa 180 từ), gồm 3 phần có tiêu đề in đậm:
**Tình hình**, **Rủi ro tài chính cần xử lý**, **Đề xuất ngân sách tháng tới**. Dẫn số liệu cụ thể, không bịa số."""


def node_recommend(state: State) -> State:
    t0 = time.time()
    recs = o2o.recommend(state["acc_metrics"], state["trend"], state["recon"])
    state["recs"] = recs
    llm: LLMClient | None = state.get("llm")
    b = state["blended"]
    rc = state["recon"]
    fallback = (f"**Tình hình**: tổng chi {b['spend']/1e9:,.2f} tỷ, ROAS xác minh {b['verified_roas']:.2f} "
                f"(nền tảng tự báo {b['platform_roas']:.2f}), MER {b['mer']:.2f}.\n\n"
                f"**Rủi ro**: {len(rc)} ca chênh lệch, {int(rc['needs_review'].sum()) if len(rc) else 0} ca cần duyệt.\n\n"
                "**Đề xuất**: " + "; ".join(f"{r['account_id']}: {r['action']} ({r['change_pct']:+d}%)" for r in recs))
    summary = fallback
    if llm and llm.enabled:
        try:
            payload = {"blended": {k: round(v, 2) for k, v in b.items()},
                       "accounts": [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in recs],
                       "discrepancies": rc.groupby("label_vi").agg(so_ca=("case_id", "count"),
                                                                  tong_lech=("amount_diff", "sum")).reset_index()
                       .to_dict("records") if len(rc) else []}
            summary = llm.chat(SUMMARY_PROMPT, json.dumps(payload, ensure_ascii=False, default=str), temperature=0.3)
        except Exception:  # noqa: BLE001
            summary = fallback + "\n\n_(LLM lỗi, đang hiển thị bản tóm tắt tự động theo luật)_"
    state["summary"] = summary
    _trace(state, "Supervisor Agent (tổng hợp)", t0, recommendations=len(recs))
    return state


def node_halt(state: State) -> State:
    _trace(state, "Human-in-the-Loop", time.time(), reason=state.get("halt_reason"))
    return state


def build_graph():
    g = StateGraph(State)
    g.add_node("ingest", node_ingest)
    g.add_node("reconcile", node_reconcile)
    g.add_node("analyze_roi", node_analyze)
    g.add_node("recommend", node_recommend)
    g.add_node("halt", node_halt)
    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", route_after_ingest, {"reconcile": "reconcile", "halt": "halt"})
    g.add_edge("reconcile", "analyze_roi")
    g.add_edge("analyze_roi", "recommend")
    g.add_edge("recommend", END)
    g.add_edge("halt", END)
    return g.compile()


def load_sample_inputs(folder: str | Path) -> dict:
    f = Path(folder)
    return {"ads": [(p.name, p.read_bytes()) for p in sorted((f / "ads").glob("*.csv"))],
            "invoices": [(p.name, p.read_bytes()) for p in sorted((f / "invoices").glob("*.pdf"))],
            **{k: (f / f"{n}.csv").read_bytes() for k, n in
               [("bank", "bank_statement"), ("online", "online_orders"), ("pos", "pos_transactions"),
                ("leads", "leads"), ("vouchers", "vouchers")]}}


def run(inputs: dict, llm: LLMClient | None = None) -> State:
    return build_graph().invoke({"inputs": inputs, "llm": llm, "trace": []})


MERMAID = """graph LR
  S((START)) --> I[Data Ingestion Agent]
  I -->|dữ liệu hợp lệ| R[Financial Reconciliation Agent]
  I -->|lỗi nghiêm trọng| H[Human-in-the-Loop]
  R --> A[Marketing ROI Analytics Agent]
  A --> P[Supervisor: Tổng hợp & Khuyến nghị]
  P --> E((END))
  H --> E
  R -. ca tin cậy thấp .-> Q[(Hàng chờ duyệt)]"""
