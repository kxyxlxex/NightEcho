"""Step 2.7 sanity check: does the chain recover what was simulated?

Pass if recovered breathing matches the belt-derived chest motion with
r >= 0.9 and at least 90% of injected limb movements are found. The
reference breathing goes through the same causal band-pass as the chain,
so the comparison measures the sonar chain, not the filter delay.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from ..sonar.params import ADULT, SonarConfig, breath_sos
from .psg2sonar import SimNight

FS = 10.0


def _burst_mask(n: int, bursts, pad_s: float) -> np.ndarray:
    mask = np.zeros(n, dtype=bool)
    if bursts is None or not len(bursts):
        return mask
    for a, b in zip(bursts["start_s"], bursts["end_s"]):
        lo, hi = max(0, int((a - pad_s) * FS)), min(n, int((b + pad_s) * FS))
        mask[lo:hi] = True
    return mask


def breathing_agreement(sim: SimNight, cfg: SonarConfig = ADULT, max_lag_s: float = 2.0,
                        pad_s: float = 5.0) -> dict:
    ref = signal.sosfilt(breath_sos(cfg), np.nan_to_num(sim.truth_chest_mm))
    est = sim.breath_mm
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    ok = sim.quality[:n] & np.isfinite(est) & ~_burst_mask(n, sim.bursts, pad_s)
    if sim.missing is not None:
        ok &= ~np.repeat(np.asarray(sim.missing, bool), int(30 * FS))[:n]
    in_bed = np.repeat(sim.state == 0, int(FS))[:n]
    ok &= in_bed if len(in_bed) == n else True
    best = (-np.inf, 0)
    lag_max = int(max_lag_s * FS)
    for lag in range(-lag_max, lag_max + 1):
        a = est[max(0, lag): n + min(0, lag)]
        b = ref[max(0, -lag): n - max(0, lag)]
        m = ok[max(0, lag): n + min(0, lag)] & ok[max(0, -lag): n - max(0, lag)]
        if m.sum() < 600:
            continue
        r = float(np.corrcoef(a[m], b[m])[0, 1])
        if r > best[0]:
            best = (r, lag)
    per_epoch = []
    lag = best[1]
    for e in range(n // 300):
        sl = slice(e * 300, (e + 1) * 300)
        m = ok[sl]
        if m.mean() < 0.8:
            continue
        a = est[sl][m]
        b = ref[sl][m]
        if a.std() > 0 and b.std() > 0:
            per_epoch.append(float(np.corrcoef(a, b)[0, 1]))
    return {"r": best[0], "lag_s": best[1] / FS, "valid_fraction": float(ok.mean()),
            "r_epoch_median": float(np.median(per_epoch)) if per_epoch else float("nan")}


def lm_recall(sim: SimNight, warmup_s: float = 40.0, tol_s: float = 0.5, cfg: SonarConfig = ADULT) -> dict:
    lms = np.asarray(sim.truth_lm).reshape(-1, 4)
    lms = lms[lms[:, 0] >= warmup_s]
    bursts = sim.bursts
    starts = bursts["start_s"].to_numpy() if bursts is not None and len(bursts) else np.zeros(0)
    ends = bursts["end_s"].to_numpy() if bursts is not None and len(bursts) else np.zeros(0)
    found = np.array([bool(((starts <= b + tol_s) & (ends >= a - tol_s)).any()) for a, b, *_ in lms], dtype=bool)
    p = sim.params
    leg_visible = (p["chest_range_m"] + p["leg_offset_m"]) <= cfg.range_max_m
    return {"injected": int(len(lms)), "found": int(found.sum()),
            "recall": float(found.mean()) if len(lms) else float("nan"),
            "leg_in_range_window": bool(leg_visible),
            "recall_visible": (float(found.mean()) if len(lms) else float("nan")) if leg_visible else float("nan")}


def sanity_check(sim: SimNight, cfg: SonarConfig = ADULT, r_min: float = 0.9, recall_min: float = 0.9) -> dict:
    br = breathing_agreement(sim, cfg)
    lm = lm_recall(sim, cfg=cfg)
    out = {"subject_id": sim.subject_id, "version": sim.version, "diagnosis": sim.diagnosis,
           **{f"breath_{k}": v for k, v in br.items()}, **{f"lm_{k}": v for k, v in lm.items()},
           "chest_range_m": sim.params["chest_range_m"], "partner": sim.params["partner"],
           "snr_db": sim.params["snr_db"]}
    out["breath_pass"] = bool(br["r"] >= r_min)
    # legs parked beyond the proposal's 1.5 m window cannot be seen by design;
    # those nights are reported separately and do not count toward the pass rule
    if lm["injected"] == 0 or not lm["leg_in_range_window"]:
        out["lm_pass"] = True
    else:
        out["lm_pass"] = bool(lm["recall"] >= recall_min)
    out["pass"] = out["breath_pass"] and out["lm_pass"]
    return out
