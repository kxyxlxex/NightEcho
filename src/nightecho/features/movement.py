"""Movement features per epoch (step 3.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..sim.limb import periodic_series

FS = 10.0


def epoch_features(bursts: pd.DataFrame | None, motion: np.ndarray, n_epochs: int,
                   epoch_s: int = 30, cap_s: float = 3600.0) -> dict[str, np.ndarray]:
    count = np.zeros(n_epochs)
    dur = np.zeros(n_epochs)
    vigor = np.zeros(n_epochs)
    periodic = np.zeros(n_epochs)
    since = np.full(n_epochs, cap_s)
    if bursts is not None and len(bursts):
        b = bursts.sort_values("start_s")
        starts = b["start_s"].to_numpy()
        ends = b["end_s"].to_numpy()
        peak = b["peak_rel"].to_numpy()
        per = periodic_series(starts)
        for a, e, p, f in zip(starts, ends, peak, per):
            for ep in range(int(a // epoch_s), min(n_epochs, int(np.ceil(e / epoch_s)))):
                lo, hi = max(a, ep * epoch_s), min(e, (ep + 1) * epoch_s)
                if hi <= lo and not (ep == int(a // epoch_s)):
                    continue
                dur[ep] += max(0.0, hi - lo)
                vigor[ep] = max(vigor[ep], p)
                if ep == int(a // epoch_s):
                    count[ep] += 1
                    periodic[ep] = max(periodic[ep], float(f))
        # time since the last burst ended, measured at each epoch's end
        t_end = (np.arange(n_epochs) + 1) * epoch_s
        k = np.searchsorted(np.sort(ends), t_end, side="right")
        se = np.sort(ends)
        has = k > 0
        since[has] = np.minimum(t_end[has] - se[k[has] - 1], cap_s)
    m = np.asarray(motion, dtype=np.float64)
    n = int(epoch_s * FS)
    mm = np.full(n_epochs, np.nan)
    mp = np.full(n_epochs, np.nan)
    for ep in range(min(n_epochs, len(m) // n)):
        seg = m[ep * n: (ep + 1) * n]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            mm[ep] = np.log1p(np.mean(seg))
            mp[ep] = np.log1p(np.percentile(seg, 95))
    return {"mv_count": count, "mv_duration": np.minimum(dur, epoch_s), "mv_vigor": vigor,
            "mv_since_last": since, "mv_periodic": periodic, "mv_mean_log": mm, "mv_p95_log": mp}
