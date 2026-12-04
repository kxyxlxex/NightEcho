"""Limb movement events from tibialis emg envelopes (step 2.2).

Follows the aasm limb-movement rule on the 10 hz rectified envelope from
step 1.6: onset when the envelope rises at least 8 uv above the resting
level, offset at the start of a period of at least 0.5 s that stays below
2 uv above rest, and a total duration of 0.5-10 s. Events on the two legs
that overlap or are less than 0.5 s apart count as one movement.

The resting level is a rolling low quantile of the envelope. Kyle's nfle25
review found one stored count can be close to 8 uv, so thresholds are
parameters and the quantisation step should be checked per record.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def resting_level(env: np.ndarray, fs: float = 10.0, window_s: float = 60.0,
                  quantile: float = 0.2) -> np.ndarray:
    s = pd.Series(env)
    w = max(3, int(round(window_s * fs)))
    base = s.rolling(w, center=True, min_periods=max(3, w // 4)).quantile(quantile)
    return base.bfill().ffill().to_numpy()


def detect_events(env: np.ndarray, fs: float = 10.0, on_uv: float = 8.0, off_uv: float = 2.0,
                  off_hold_s: float = 0.5, min_s: float = 0.5, max_s: float = 10.0,
                  baseline: np.ndarray | None = None) -> list[tuple[float, float]]:
    """return (start_s, end_s) for every aasm limb movement on one leg."""
    env = np.asarray(env, dtype=np.float64)
    if baseline is None:
        baseline = resting_level(env, fs)
    excess = env - baseline
    hold = max(1, int(round(off_hold_s * fs)))
    events = []
    active = False
    start = low_start = 0
    low = 0
    for i, v in enumerate(excess):
        if not np.isfinite(v):
            active = False
            low = 0
            continue
        if not active:
            if v >= on_uv:
                active, start, low = True, i, 0
        else:
            if v < off_uv:
                if low == 0:
                    low_start = i
                low += 1
                if low >= hold:
                    dur = (low_start - start) / fs
                    if min_s - 1e-9 <= dur <= max_s + 1e-9:
                        events.append((start / fs, low_start / fs))
                    active, low = False, 0
            else:
                low = 0
    return events


def merge_bilateral(left: list[tuple[float, float]], right: list[tuple[float, float]],
                    gap_s: float = 0.5) -> list[tuple[float, float, str]]:
    tagged = [(a, b, "left") for a, b in left] + [(a, b, "right") for a, b in right]
    tagged.sort()
    merged: list[list] = []
    for a, b, side in tagged:
        if merged and a - merged[-1][1] < gap_s:
            merged[-1][1] = max(merged[-1][1], b)
            if merged[-1][2] != side:
                merged[-1][2] = "both"
        else:
            merged.append([a, b, side])
    return [tuple(m) for m in merged]


def detect_limb_movements(tib_left: np.ndarray | None, tib_right: np.ndarray | None,
                          fs: float = 10.0, **kwargs) -> pd.DataFrame:
    left = detect_events(tib_left, fs, **kwargs) if tib_left is not None else []
    right = detect_events(tib_right, fs, **kwargs) if tib_right is not None else []
    rows = merge_bilateral(left, right)
    df = pd.DataFrame(rows, columns=["start_s", "end_s", "side"])
    df["duration_s"] = df["end_s"] - df["start_s"]
    return df


def periodic_series(starts: np.ndarray, min_count: int = 4, min_iv: float = 5.0,
                    max_iv: float = 90.0) -> np.ndarray:
    """flag events inside runs of >= min_count with onset intervals of 5-90 s (plm pattern)."""
    starts = np.sort(np.asarray(starts, dtype=float))
    flags = np.zeros(len(starts), dtype=bool)
    if len(starts) < min_count:
        return flags
    run = [0]
    for i in range(1, len(starts)):
        iv = starts[i] - starts[i - 1]
        if min_iv <= iv <= max_iv:
            run.append(i)
        else:
            if len(run) >= min_count:
                flags[run] = True
            run = [i]
    if len(run) >= min_count:
        flags[run] = True
    return flags
