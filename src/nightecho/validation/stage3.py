"""Stage 2 and stage 3 analysis of team-collected recordings (steps 9.4 and 9.6).

Inputs are plain csv files so any recorder can produce them:

* ``belt.csv`` from Vernier Graphical Analysis: a time column in seconds and
  a force column in newtons (column names are matched loosely),
* ``phone_epochs.csv`` from the app or ``nightecho process-recording``:
  epoch start time and breathing rate,
* ``video_events.csv`` from video annotation: kind (exit, enactment), time_s,
* ``app_events.csv`` exported by the app (morning summary, export): kind
  (bed_exit; burst or event for a detected movement; other kinds are
  ignored), time_s.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

from ..features.breathing import rate_bpm
from .stats import bland_altman


def _col(df: pd.DataFrame, *keys: str) -> str:
    for c in df.columns:
        lc = c.lower()
        if all(k in lc for k in keys):
            return c
    raise KeyError(f"no column matching {keys} in {list(df.columns)}")


def load_belt(path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    t = df[_col(df, "time")].to_numpy(float)
    f = df[_col(df, "force")].to_numpy(float)
    ok = np.isfinite(t) & np.isfinite(f)
    return t[ok], f[ok]


def belt_epoch_rates(t: np.ndarray, force: np.ndarray, offset_s: float = 0.0, epoch_s: int = 30) -> pd.DataFrame:
    """resample the belt to 10 hz and take the spectral rate in each 30 s epoch."""
    grid = np.arange(t[0], t[-1], 0.1)
    x = np.interp(grid, t, force)
    sos = signal.butter(2, [0.1, 0.7], btype="bandpass", fs=10.0, output="sos")
    x = signal.sosfiltfilt(sos, x)
    rows = []
    n = epoch_s * 10
    for i in range(len(x) // n):
        rows.append({"epoch_start_s": float(grid[i * n] - grid[0] + offset_s), "belt_bpm": rate_bpm(x[i * n:(i + 1) * n])})
    return pd.DataFrame(rows)


def sync_offset(phone_breath: np.ndarray, belt_force: np.ndarray, belt_t: np.ndarray,
                search_s: float = 120.0) -> float:
    """align clocks with the three deep breaths at the start (cross-correlation of the first minutes)."""
    grid = belt_t[0] + np.arange(3000) / 10.0
    b = np.interp(grid, belt_t, belt_force)
    p = np.nan_to_num(np.asarray(phone_breath, float)[: len(grid)])
    b = (b - b.mean()) / (b.std() or 1)
    p = (p - p.mean()) / (p.std() or 1)
    xc = signal.correlate(p, b, mode="full")
    lags = signal.correlation_lags(len(p), len(b), mode="full")
    keep = np.abs(lags) <= search_s * 10
    # positive result: the phone recording lags the belt by that many seconds
    return float(lags[keep][int(np.argmax(xc[keep]))] / 10.0)


def stage2_analysis(phone_epochs: pd.DataFrame, belt_epochs: pd.DataFrame, target_mae: float = 1.0) -> dict:
    df = pd.merge_asof(phone_epochs.sort_values("epoch_start_s"), belt_epochs.sort_values("epoch_start_s"),
                       on="epoch_start_s", tolerance=5.0, direction="nearest")
    ba = bland_altman(df["phone_bpm"], df["belt_bpm"])
    return {**ba, "target_mae_bpm": target_mae, "pass": bool(ba["mae"] < target_mae)}


def match_events(truth: np.ndarray, detected: np.ndarray, before_s: float, after_s: float):
    """greedy one-to-one matching of detections to ground-truth times."""
    used = set()
    pairs = []
    for t in np.sort(truth):
        best = None
        for j, d in enumerate(detected):
            if j in used or d < t - before_s or d > t + after_s:
                continue
            if best is None or abs(d - t) < abs(detected[best] - t):
                best = j
        if best is not None:
            used.add(best)
            pairs.append((t, detected[best]))
        else:
            pairs.append((t, np.nan))
    return pairs, len(detected) - len(used)


def _in_windows(t: np.ndarray, windows) -> np.ndarray:
    t = np.asarray(t, float)
    m = np.zeros(len(t), dtype=bool)
    for a, b in windows:
        m |= (t >= a) & (t < b)
    return m


def stage3_analysis(video: pd.DataFrame, app: pd.DataFrame, quiet_hours: float,
                    exit_window_s: float = 30.0, event_window_s: float = 5.0, quiet_windows=None) -> dict:
    """step 9.6: event recall, false alarms per hour of quiet lying, and alert delay.

    with quiet_windows (start, end pairs from the video log), only detections
    inside quiet lying count as false alarms and quiet_hours is their total length.
    """
    out = {}
    if quiet_windows is not None:
        quiet_hours = sum(b - a for a, b in quiet_windows) / 3600.0
    ex_true = video.loc[video["kind"] == "exit", "time_s"].to_numpy(float)
    ex_det = app.loc[app["kind"] == "bed_exit", "time_s"].to_numpy(float)
    pairs, extra = match_events(ex_true, ex_det, 2.0, exit_window_s)
    if quiet_windows is not None:
        matched = {d for _, d in pairs if np.isfinite(d)}
        extra = int(sum(1 for d in ex_det[_in_windows(ex_det, quiet_windows)] if d not in matched))
    delays = np.array([d - t for t, d in pairs if np.isfinite(d)])
    out["bed_exit"] = {"n": len(ex_true), "detected": int(len(delays)),
                       "recall": float(len(delays) / len(ex_true)) if len(ex_true) else float("nan"),
                       "median_delay_s": float(np.median(delays)) if len(delays) else float("nan"),
                       "false_alarms": int(extra),
                       "false_alarms_per_quiet_hour": extra / quiet_hours if quiet_hours > 0 else float("nan")}
    out["bed_exit"]["pass"] = bool(out["bed_exit"]["recall"] > 0.95 and out["bed_exit"]["median_delay_s"] < 10)
    en_true = video.loc[video["kind"] == "enactment", "time_s"].to_numpy(float)
    en_det = app.loc[app["kind"].isin(["event", "burst"]), "time_s"].to_numpy(float)
    pairs, extra = match_events(en_true, en_det, event_window_s, event_window_s)
    if quiet_windows is not None:
        matched = {d for _, d in pairs if np.isfinite(d)}
        extra = int(sum(1 for d in en_det[_in_windows(en_det, quiet_windows)] if d not in matched))
    hit = sum(np.isfinite(d) for _, d in pairs)
    out["enactment"] = {"n": len(en_true), "detected": int(hit),
                        "recall": hit / len(en_true) if len(en_true) else float("nan"),
                        "false_alarms": int(extra),
                        "false_alarms_per_quiet_hour": extra / quiet_hours if quiet_hours > 0 else float("nan")}
    return out
