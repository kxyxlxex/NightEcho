"""Breathing-disturbance events (step 3.4) used by features and the pause gate (5.3).

A disturbance is breathing amplitude at or below 50% of the recent baseline
for at least 10 s. Sonar sees obstructive apnea as falling amplitude (chest
effort continues), so the rule looks for the drop and for the recovery
breath that follows, not for a flat line. Kotlin port: ``Disturbance.kt``.
"""

from __future__ import annotations

import numpy as np

FS = 10.0


def amplitude_1hz(breath: np.ndarray, fs: float = FS, half_window_s: float = 2.5) -> np.ndarray:
    """breathing amplitude (max minus min over a centred 5 s window) sampled once per second."""
    x = np.asarray(breath, dtype=np.float64)
    n_sec = len(x) // int(fs)
    h = int(half_window_s * fs)
    out = np.full(n_sec, np.nan)
    for j in range(n_sec):
        c = int(j * fs + fs // 2)
        seg = x[max(0, c - h): c + h + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= h:
            out[j] = seg.max() - seg.min()
    return out


def baseline_1hz(amp: np.ndarray, window_s: int = 120) -> np.ndarray:
    base = np.full(len(amp), np.nan)
    for j in range(len(amp)):
        seg = amp[max(0, j - window_s): j]
        seg = seg[np.isfinite(seg)]
        if len(seg) >= 30:
            base[j] = np.median(seg)
    return base


def detect(breath: np.ndarray, fs: float = FS, drop: float = 0.5, min_s: int = 10,
           recovery_ratio: float = 1.2, recovery_window_s: int = 15) -> list[dict]:
    amp = amplitude_1hz(breath, fs)
    base = baseline_1hz(amp)
    low = np.isfinite(amp) & np.isfinite(base) & (amp <= drop * base)
    events = []
    j = 0
    n = len(low)
    while j < n:
        if not low[j]:
            j += 1
            continue
        k = j
        while k < n and low[k]:
            k += 1
        if k - j >= min_s:
            ref = base[j]
            after = amp[k: min(n, k + recovery_window_s)]
            after = after[np.isfinite(after)]
            rec = bool(len(after) and after.max() >= recovery_ratio * ref)
            events.append({"start_s": float(j), "end_s": float(k),
                           "min_ratio": float(np.nanmin(amp[j:k] / ref)), "recovery": rec})
        j = k
    return events


def epoch_features(events: list[dict], n_epochs: int, epoch_s: int = 30) -> dict[str, np.ndarray]:
    count = np.zeros(n_epochs)
    frac = np.zeros(n_epochs)
    rec = np.zeros(n_epochs)
    for e in events:
        a, b = e["start_s"], e["end_s"]
        ea = int(a // epoch_s)
        if ea < n_epochs:
            count[ea] += 1
            if e["recovery"]:
                rec[ea] += 1
        for ep in range(int(a // epoch_s), min(n_epochs, int(np.ceil(b / epoch_s)))):
            lo, hi = max(a, ep * epoch_s), min(b, (ep + 1) * epoch_s)
            frac[ep] += max(0.0, hi - lo) / epoch_s
    return {"dist_count": count, "dist_frac": np.minimum(frac, 1.0), "dist_recovery": rec}
