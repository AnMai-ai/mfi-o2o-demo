"""So sánh Multi-Agent với baseline rule-based trên bộ đáp án (ground truth)."""
from __future__ import annotations

import pandas as pd


def _prf(pred: set, gold: set) -> dict:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"TP": tp, "FP": len(pred - gold), "FN": len(gold - pred), "Precision": p, "Recall": r, "F1": f}


def score(pred: pd.DataFrame, gt: pd.DataFrame, flow: str | None = None) -> dict:
    if flow:
        pred, gt = pred[pred["flow"] == flow], gt[gt["flow"] == flow]
    det = _prf(set(zip(pred["flow"], pred["key"])), set(zip(gt["flow"], gt["key"])))
    cls = _prf(set(zip(pred["flow"], pred["key"], pred["error_type"])),
               set(zip(gt["flow"], gt["key"], gt["error_type"])))
    return {"detection": det, "classification": cls}


def per_type(pred: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    P = set(zip(pred["key"], pred["error_type"]))
    for t, g in gt.groupby("error_type"):
        gold = set(zip(g["key"], g["error_type"]))
        rows.append({"error_type": t, "số ca đáp án": len(gold), "agent bắt đúng": len(gold & P)})
    return pd.DataFrame(rows)


def compare_table(agent: pd.DataFrame, base: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, pred in [("Multi-Agent", agent), ("Baseline rule-based", base)]:
        s = score(pred, gt)
        for lvl, lab in [("detection", "Phát hiện (đúng ca)"), ("classification", "Phân loại (đúng ca + đúng nguyên nhân)")]:
            m = s[lvl]
            rows.append({"Pipeline": name, "Mức đánh giá": lab, "TP": m["TP"], "FP": m["FP"], "FN": m["FN"],
                         "Precision": round(m["Precision"], 3), "Recall": round(m["Recall"], 3),
                         "F1": round(m["F1"], 3)})
    return pd.DataFrame(rows)
