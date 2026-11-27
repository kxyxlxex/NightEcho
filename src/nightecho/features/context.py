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


QC_COLUMNS = ("qc_quiet_frac", "qc_br_cv", "qc_br_regularity", "qc_rate_sd", "qc_depth_cv", "qc_rate_rel")


def quiet_context_features(df: pd.DataFrame, half_width: int = 10, min_quiet: int = 3) -> pd.DataFrame:
    """step 4.6 against the rbd trap: breathing over the quiet epochs nearby.

    quiet epochs have no movement, mostly valid breathing and a recorded belt.
    each epoch gets the breathing of the quiet epochs within +-half_width
    (5 minutes either side by default), so a movement inside the epoch does not
    hide whether the surrounding minutes look like rem (irregular rate and
    depth) or nrem (steady). stage 1b only; stage 1 used the plain columns.
    """
    n = len(df)
    quiet = (df["mv_count"].to_numpy(float) <= 0) & (df["mv_duration"].to_numpy(float) <= 0)
    quiet &= np.nan_to_num(df["br_valid"].to_numpy(float)) >= 0.8
    if "sig_missing" in df.columns:
        quiet &= df["sig_missing"].to_numpy(float) < 0.5
    rate = df["br_rate"].to_numpy(float)
    cv = df["br_cv"].to_numpy(float)
    reg = df["br_regularity"].to_numpy(float)
    dep = df["br_depth"].to_numpy(float)
    night_rate = np.nanmedian(rate[quiet]) if np.isfinite(rate[quiet]).any() else np.nan
    out = {c: np.full(n, np.nan) for c in QC_COLUMNS}
    for i in range(n):
        lo, hi = max(0, i - half_width), min(n, i + half_width + 1)
        q = quiet[lo:hi]
        out["qc_quiet_frac"][i] = q.mean()
        if q.sum() < min_quiet:
            continue
        r, d = rate[lo:hi][q], dep[lo:hi][q]
        r, d = r[np.isfinite(r)], d[np.isfinite(d)]
        c, g = cv[lo:hi][q], reg[lo:hi][q]
        if np.isfinite(c).any():
            out["qc_br_cv"][i] = np.nanmedian(c)
        if np.isfinite(g).any():
            out["qc_br_regularity"][i] = np.nanmedian(g)
        if len(r) >= min_quiet:
            out["qc_rate_sd"][i] = np.std(r)
            if np.isfinite(night_rate) and night_rate > 0:
                out["qc_rate_rel"][i] = np.median(r) / night_rate
        if len(d) >= min_quiet and np.mean(d) > 0:
            out["qc_depth_cv"][i] = np.std(d) / np.mean(d)
    return pd.DataFrame(out, index=df.index)
