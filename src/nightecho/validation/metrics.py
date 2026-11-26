"""Secondary screening metrics (step 7.5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import wilson_ci


def screening_metrics(y, decision) -> dict:
    y, d = np.asarray(y).astype(int), np.asarray(decision).astype(bool)
    tp = int((d & (y == 1)).sum())
    fn = int((~d & (y == 1)).sum())
    tn = int((~d & (y == 0)).sum())
    fp = int((d & (y == 0)).sum())
    sens_ci = wilson_ci(tp, tp + fn)
    spec_ci = wilson_ci(tn, tn + fp)
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"), "sensitivity_ci": sens_ci,
            "specificity": tn / (tn + fp) if tn + fp else float("nan"), "specificity_ci": spec_ci,
            "ppv": tp / (tp + fp) if tp + fp else float("nan"), "npv": tn / (tn + fn) if tn + fn else float("nan")}


def mimic_fpr(df: pd.DataFrame, decision_col: str = "refer") -> pd.DataFrame:
    """false-positive rate within each non-rbd diagnosis group."""
    rows = []
    for diag, d in df[df["y"] == 0].groupby("diagnosis"):
        k, n = int(d[decision_col].sum()), len(d)
        lo, hi = wilson_ci(k, n)
        rows.append({"diagnosis": diag, "n": n, "false_positives": k, "fpr": k / n, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def brier_per_subject(y, p) -> np.ndarray:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return (p - y) ** 2


def reliability(y, p, bins: int = 5) -> pd.DataFrame:
    """calibration table: mean predicted risk vs observed rate in equal-count bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    groups = np.array_split(order, min(bins, len(p)))
    rows = []
    for g in groups:
        if len(g):
            lo, hi = wilson_ci(int(y[g].sum()), len(g))
            rows.append({"n": len(g), "mean_risk": float(p[g].mean()), "observed": float(y[g].mean()),
                         "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)
