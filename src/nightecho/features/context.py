"""Context features (step 3.6) and the label-free rem-cycle helpers (step 4.6).

Sleep onset here comes from sonar only (no sleep-lab labels), so the feature
can run on the phone: the first run of 20 epochs (10 minutes) with no motion
bursts and regular breathing.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

LAG_COLUMNS = ("br_rate", "br_cv", "br_depth", "br_regularity", "mv_count", "mv_mean_log")


def sonar_onset_epoch(mv_count: np.ndarray, regularity: np.ndarray, run: int = 20,
                      min_reg: float = 0.5) -> int | None:
    """first epoch of the first steady run; shorter runs are tried if none is found."""
    for need, max_mv, reg in ((run, 0, min_reg), (run, 1, 0.4), (run // 2, 1, 0.4)):
        steady = (np.asarray(mv_count) <= max_mv) & (np.nan_to_num(regularity, nan=0.0) >= reg)
        count = 0
        for i, s in enumerate(steady):
            count = count + 1 if s else 0
            if count >= need:
                return i - need + 1
    return None


def irregular_run_minutes(br_cv: np.ndarray, mv_count: np.ndarray, min_run: int = 3,
                          warmup: int = 20, cap_min: float = 180.0) -> np.ndarray:
    """minutes since the last rem-like run, computed causally.

    an epoch is rem-like when breathing interval variability is above the
    running 75th percentile of the night so far and there is no motion burst.
    """
    cv = np.asarray(br_cv, dtype=np.float64)
    out = np.full(len(cv), cap_min)
    run = 0
    last_end = None
    hist: list[float] = []
    for i in range(len(cv)):
        v = cv[i]
        like = False
        if len(hist) >= warmup and np.isfinite(v):
            like = v > np.percentile(hist, 75) and mv_count[i] == 0
        if np.isfinite(v):
            hist.append(v)
        run = run + 1 if like else 0
        if run >= min_run:
            last_end = i
        if last_end is not None:
            out[i] = min(cap_min, (i - last_end) * 0.5)
    return out


def context_features(df: pd.DataFrame, start_clock_s: float, epoch_s: int = 30) -> pd.DataFrame:
    n = len(df)
    onset = sonar_onset_epoch(df["mv_count"].to_numpy(), df["br_regularity"].to_numpy())
    ep = np.arange(n)
    out = pd.DataFrame(index=df.index)
    out["ctx_min_since_onset"] = (ep - onset) * epoch_s / 60.0 if onset is not None else np.nan
    out["ctx_pre_onset"] = (ep < onset).astype(float) if onset is not None else 1.0
    out["ctx_min_since_start"] = ep * epoch_s / 60.0
    if np.isfinite(start_clock_s):
        hour = ((start_clock_s + ep * epoch_s) / 3600.0) % 24.0
        out["ctx_hour"] = hour
        out["ctx_hour_sin"] = np.sin(2 * math.pi * hour / 24.0)
        out["ctx_hour_cos"] = np.cos(2 * math.pi * hour / 24.0)
    else:
        out["ctx_hour"] = out["ctx_hour_sin"] = out["ctx_hour_cos"] = np.nan
    out["ctx_min_since_remlike"] = irregular_run_minutes(df["br_cv"].to_numpy(), df["mv_count"].to_numpy())
    for col in LAG_COLUMNS:
        for k in (-2, -1, 1, 2):
            name = f"{col}_{'m' if k < 0 else 'p'}{abs(k)}"
            out[name] = df[col].shift(-k)
    return out
