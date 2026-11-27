"""Nightly rbd index and night features (steps 5.5-5.7)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ..sim.limb import periodic_series
from .gates import EPOCH_S, GateConfig, apply_gates, candidate_events, gate_probs, moving_epochs

MIN_REM_HOURS = 1.0 / 6.0


def _rate(n: int, hours: float) -> float:
    return n / max(hours, MIN_REM_HOURS)


def night_features(bursts: pd.DataFrame | None, p_rem: np.ndarray, p_wake: np.ndarray,
                   disturbances: list[dict], lock_bin_1hz: np.ndarray, motion: np.ndarray,
                   vocal: pd.DataFrame | None = None, cfg: GateConfig = GateConfig(),
                   gates: bool = True, usable: np.ndarray | None = None) -> dict:
    """one row of night-level features. with gates=False every candidate counts (o4 comparison).

    usable marks recorded epochs; the rest (clipped sleep-lab belt) count as not
    recorded: no sleep time, no rem time, and their events are dropped.

    with cfg.context_epochs > 0 each epoch may borrow rem evidence from its
    quiet neighbours, and with cfg.rem_share the rem threshold is set per night
    (see gates.py).
    """
    p_rem = np.asarray(p_rem, dtype=float)
    p_wake = np.asarray(p_wake, dtype=float)
    n_ep = len(p_rem)
    usable = np.ones(n_ep, bool) if usable is None else np.asarray(usable, bool)[:n_ep]
    hours_total = usable.sum() * EPOCH_S / 3600.0
    if bursts is not None and len(bursts):
        ep_b = np.minimum((bursts["start_s"].to_numpy(dtype=float) // EPOCH_S).astype(int), n_ep - 1)
        bursts = bursts[usable[ep_b]]
    if vocal is not None and len(vocal):
        ep_v = np.minimum((vocal["time_s"].to_numpy(dtype=float) // EPOCH_S).astype(int), n_ep - 1)
        vocal = vocal[usable[ep_v]]
    if cfg.context_epochs > 0:
        p_rem, p_wake = gate_probs(p_rem, p_wake, usable & ~moving_epochs(bursts, n_ep), cfg)
    sleep = (p_wake < 0.5) & usable
    if cfg.rem_share is not None and sleep.any():
        cfg = replace(cfg, tau=float(np.quantile(p_rem[sleep], 1.0 - cfg.rem_share)))
    rem_like = sleep & (p_rem >= cfg.tau)
    nrem_like = sleep & ~rem_like
    sleep_h = sleep.sum() * EPOCH_S / 3600.0
    rem_h = rem_like.sum() * EPOCH_S / 3600.0
    nrem_h = nrem_like.sum() * EPOCH_S / 3600.0
    events = candidate_events(bursts, vocal)
    gated = apply_gates(events, p_rem, disturbances, cfg, rem=gates, pause=gates, range_gate=gates)
    kept = gated[gated["kept"]]
    motion_kept = kept[kept["source"] == "motion"]
    if gates:
        index = _rate(len(kept), rem_h)
    else:
        index = len(kept) / max(sleep_h, MIN_REM_HOURS)
    # vocal overlap needs audio
    if vocal is not None:
        vt = vocal["time_s"].to_numpy() if len(vocal) else np.zeros(0)
        ov = [bool(len(vt) and (np.abs(vt - s) <= 2.0).any()) for s in motion_kept["start_s"]]
        vocal_overlap = float(np.mean(ov)) if ov else 0.0
    else:
        vocal_overlap = float("nan")
    half = hours_total * 3600.0 / 2.0
    # nrem movement rate and periodicity separate periodic leg movements from rbd
    b = bursts if bursts is not None and len(bursts) else pd.DataFrame(columns=["start_s", "peak_rel"])
    ep = np.minimum((b["start_s"].to_numpy(dtype=float) // EPOCH_S).astype(int), max(n_ep - 1, 0))
    in_nrem = nrem_like[ep] if n_ep else np.zeros(0, bool)
    nrem_starts = b["start_s"].to_numpy(dtype=float)[in_nrem]
    lock = np.asarray(lock_bin_1hz)
    sleep_sec = np.repeat(sleep, EPOCH_S)[: len(lock)]
    locked_frac = float((lock[: len(sleep_sec)][sleep_sec] >= 0).mean()) if sleep_sec.any() else 0.0
    m = np.asarray(motion, dtype=float)
    return {
        "rbd_index": index,
        "tau_night": float(cfg.tau),
        "n_candidates": int(len(events)),
        "n_kept": int(len(kept)),
        "n_removed_rem": int((gated["removed_by"] == "rem_gate").sum()) if len(gated) else 0,
        "n_removed_pause": int((gated["removed_by"] == "pause_check").sum()) if len(gated) else 0,
        "n_removed_range": int((gated["removed_by"] == "range_gate").sum()) if len(gated) else 0,
        "event_duration_median": float(motion_kept["duration_s"].median()) if len(motion_kept) else 0.0,
        "event_vigor_median": float(motion_kept["peak_rel"].median()) if len(motion_kept) else 0.0,
        "vocal_overlap": vocal_overlap,
        "second_half_share": float((kept["start_s"] >= half).mean()) if len(kept) else 0.0,
        "nrem_rate": len(nrem_starts) / max(nrem_h, MIN_REM_HOURS),
        "nrem_periodicity": float(periodic_series(nrem_starts).mean()) if len(nrem_starts) else 0.0,
        "sleep_hours": sleep_h,
        "rem_hours": rem_h,
        "locked_sleep_frac": locked_frac,
        "valid": bool(sleep_h >= 4.0 and locked_frac >= 0.8),
        # motion-only baseline: no staging, no gates
        "mo_bursts_per_h": len(b) / max(hours_total, 1e-9),
        "mo_vigor_median": float(np.median(b["peak_rel"])) if len(b) else 0.0,
        "mo_motion_log_mean": float(np.log1p(np.nanmean(m))) if np.isfinite(m).any() else float("nan"),
        **whole_night_features(bursts, disturbances, hours_total, cfg),
    }


def whole_night_features(bursts: pd.DataFrame | None, disturbances: list[dict], hours: float,
                         cfg: GateConfig = GateConfig()) -> dict:
    """staging-free fallback index (proposal risk table: rem detection too weak).

    sleeper-zone movements (range gate) that are not part of a periodic leg
    movement series and do not follow a breathing disturbance, per recorded
    hour. no stage probabilities are used.
    """
    ev = candidate_events(bursts)
    ev = ev[ev["source"] == "motion"].reset_index(drop=True)
    empty = {"wn_index": 0.0, "wn_periodic_frac": 0.0, "wn_second_half_share": 0.0}
    if not len(ev):
        return empty
    ones = np.ones(1)
    sleeper = apply_gates(ev, ones, [], cfg, rem=False, pause=False, range_gate=True)
    sleeper = sleeper[sleeper["kept"]].sort_values("start_s").reset_index(drop=True)
    if not len(sleeper):
        return empty
    periodic = periodic_series(sleeper["start_s"].to_numpy(dtype=float))
    paused = ~apply_gates(sleeper, ones, disturbances, cfg, rem=False, pause=True, range_gate=False)["kept"].to_numpy()
    keep = ~periodic & ~paused
    starts = sleeper["start_s"].to_numpy(dtype=float)[keep]
    return {
        "wn_index": float(keep.sum() / max(hours, MIN_REM_HOURS)),
        "wn_periodic_frac": float(periodic.mean()),
        "wn_second_half_share": float((starts >= hours * 1800.0).mean()) if len(starts) else 0.0,
    }


NIGHT_COLUMNS = ["event_duration_median", "event_vigor_median", "vocal_overlap", "second_half_share",
                 "nrem_rate", "nrem_periodicity"]
MOTION_ONLY = ["mo_bursts_per_h", "mo_vigor_median", "mo_motion_log_mean"]
WHOLE_NIGHT = ["wn_index", "wn_periodic_frac", "wn_second_half_share"]


def subject_features(nights: pd.DataFrame, intake: dict | None = None, require_valid: bool = True) -> dict:
    """step 5.7: median and spread of the nightly index over valid nights, plus intake answers."""
    d = nights[nights["valid"]] if require_valid else nights
    out = {"n_nights": int(len(nights)), "n_valid": int(nights["valid"].sum())}
    if len(d):
        idx = d["rbd_index"].to_numpy(dtype=float)
        out["rbd_index_median"] = float(np.median(idx))
        out["rbd_index_spread"] = float(np.std(idx))
        for c in NIGHT_COLUMNS:
            out[c] = float(np.nanmedian(d[c].to_numpy(dtype=float))) if np.isfinite(d[c].to_numpy(dtype=float)).any() else float("nan")
    else:
        out["rbd_index_median"] = out["rbd_index_spread"] = float("nan")
        for c in NIGHT_COLUMNS:
            out[c] = float("nan")
    for c in MOTION_ONLY + WHOLE_NIGHT:
        if c in nights.columns:
            out[c] = float(np.nanmedian(nights[c].to_numpy(dtype=float))) if len(nights) else float("nan")
    intake = intake or {}
    out["age"] = float(intake.get("age", np.nan))
    out["antidepressant"] = float(intake.get("antidepressant", np.nan))
    out["rbd1q"] = float(intake.get("rbd1q", np.nan))
    return out


FULL_FEATURES = ["rbd_index_median", "rbd_index_spread", *NIGHT_COLUMNS, "age", "antidepressant", "rbd1q"]
