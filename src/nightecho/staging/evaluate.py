"""Staging evaluation (steps 4.6 and 4.8): kappa, recall per stage, confusion per group."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from ..datasets.night import CLASS_NAMES

MIMIC = {"plm", "sdb", "nfle", "insomnia"}


def group_of(diagnosis: str) -> str:
    if diagnosis == "rbd":
        return "rbd"
    if diagnosis in MIMIC:
        return "mimic"
    if diagnosis == "control":
        return "healthy"
    return "other"


def staging_report(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict:
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    ok = y_true >= 0
    out = {}
    for g in ["all", "rbd", "mimic", "healthy", "other"]:
        m = ok if g == "all" else ok & (groups == g)
        if m.sum() == 0:
            continue
        cm = confusion_matrix(y_true[m], y_pred[m], labels=[0, 1, 2])
        recall = {CLASS_NAMES[i]: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else float("nan") for i in range(3)}
        out[g] = {"n_epochs": int(m.sum()), "kappa": float(cohen_kappa_score(y_true[m], y_pred[m])),
                  "recall": recall, "confusion": cm.tolist()}
    return out


def rbd_trap(report: dict, margin: float = 0.15) -> dict:
    """step 4.6: is rem recall in rbd subjects clearly lower than in the others?"""
    r_rbd = report.get("rbd", {}).get("recall", {}).get("rem", float("nan"))
    others = [report[g]["recall"]["rem"] for g in ("mimic", "healthy") if g in report]
    r_other = float(np.nanmean(others)) if others else float("nan")
    return {"rem_recall_rbd": r_rbd, "rem_recall_others": r_other,
            "trap": bool(np.isfinite(r_rbd) and np.isfinite(r_other) and r_rbd < r_other - margin)}


def per_subject_kappa(df: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    rows = []
    for sid, d in df[df["target"] >= 0].groupby("subject_id"):
        k = cohen_kappa_score(d["target"], d[pred_col]) if d["target"].nunique() > 1 else np.nan
        rows.append({"subject_id": sid, "kappa": k, "diagnosis": d["diagnosis"].iloc[0]})
    return pd.DataFrame(rows)
