"""Per-event filtering for rbd screening (steps 5.1-5.4, figure 3 left column).

Each gate removes one known rbd lookalike:
* rem gate: events must fall in epochs whose rem probability is at least tau
  (removes nrem parasomnias and nightmares on waking),
* breathing-pause check: drops events starting within 10 s after a breathing
  disturbance ends (removes apnea arousals; they are logged separately),
* range gate: keeps events from the sleeper's chest and leg zone and drops
  partner and pet movement.
Kotlin port: ``RbdNight.kt`` (stage 1 rule only; the context gate below is
ported once a run with it meets its target).

Context gate (stage 1b, against the rbd trap of step 4.6): a movement corrupts
its own epoch, so the stager calls rem epochs with rbd movement wake. With
``context_epochs > 0`` each epoch also gets the mean stage probabilities of the
quiet epochs (no movement burst, recorded) within +-context_epochs, and the
gate uses the more rem-like of the two (higher rem, lower wake). So the
context can rescue a movement that sits inside a rem-like stretch, but it
never removes rem evidence the epoch itself carries (rem packed with movement
has few quiet epochs, and those may lie outside it).
With ``rem_share`` set, tau is per night: the most rem-like share of the
detected sleep counts as rem, which does not depend on the stager's
calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPOCH_S = 30


@dataclass(frozen=True)
class GateConfig:
    tau: float = 0.5
    pause_after_s: float = 10.0
    pause_before_s: float = 2.0
    min_sleeper_frac: float = 0.5
    context_epochs: int = 0
    min_quiet: int = 3
    rem_share: float | None = None


def moving_epochs(bursts: pd.DataFrame | None, n_epochs: int) -> np.ndarray:
    """epochs touched by any movement burst."""
    out = np.zeros(n_epochs, bool)
    if bursts is None or not len(bursts) or n_epochs == 0:
        return out
    st = bursts["start_s"].to_numpy(dtype=float)
    en = np.maximum(bursts["end_s"].to_numpy(dtype=float), st)
    a = np.clip((st // EPOCH_S).astype(int), 0, n_epochs - 1)
    b = np.clip((np.ceil(en / EPOCH_S) - 1).astype(int), 0, n_epochs - 1)
    for i, j in zip(a, np.maximum(a, b)):
        out[i: j + 1] = True
    return out


def context_probs(p: np.ndarray, quiet: np.ndarray, half_width: int, min_quiet: int = 3) -> np.ndarray:
    """mean of p over the quiet epochs within +-half_width.

    epochs with fewer than min_quiet quiet neighbours keep their own value.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(quiet, bool) & np.isfinite(p)
    n = len(p)
    if half_width <= 0 or not n:
        return p.copy()
    c_num = np.concatenate([[0.0], np.cumsum(np.where(q, p, 0.0))])
    c_den = np.concatenate([[0.0], np.cumsum(q.astype(float))])
    i = np.arange(n)
    lo, hi = np.maximum(0, i - half_width), np.minimum(n, i + half_width + 1)
    num, den = c_num[hi] - c_num[lo], c_den[hi] - c_den[lo]
    out = p.copy()
    ok = den >= min_quiet
    out[ok] = num[ok] / den[ok]
    return out


def gate_probs(p_rem: np.ndarray, p_wake: np.ndarray, quiet: np.ndarray, cfg: GateConfig) -> tuple[np.ndarray, np.ndarray]:
    """rem and wake probabilities the gate uses: own epoch or quiet context, whichever is more rem-like."""
    p_rem = np.asarray(p_rem, dtype=float)
    p_wake = np.asarray(p_wake, dtype=float)
    if cfg.context_epochs <= 0:
        return p_rem, p_wake
    r = context_probs(p_rem, quiet, cfg.context_epochs, cfg.min_quiet)
    w = context_probs(p_wake, quiet, cfg.context_epochs, cfg.min_quiet)
    return np.maximum(p_rem, r), np.minimum(p_wake, w)


def candidate_events(bursts: pd.DataFrame | None, vocal: pd.DataFrame | None = None) -> pd.DataFrame:
    """step 5.1: movement bursts (all nights) and vocal events (real nights)."""
    cols = ["start_s", "end_s", "duration_s", "peak_rel", "frac_sleeper", "frac_partner", "frac_chest", "source"]
    rows = []
    if bursts is not None and len(bursts):
        b = bursts.copy()
        b["source"] = "motion"
        rows.append(b[cols])
    if vocal is not None and len(vocal):
        v = pd.DataFrame({"start_s": vocal["time_s"], "end_s": vocal["time_s"] + vocal.get("duration_s", 0.96),
                          "peak_rel": np.nan, "frac_sleeper": np.nan, "frac_partner": np.nan,
                          "frac_chest": np.nan, "source": "vocal"})
        v = v[vocal["label"].isin(["speech", "shout", "laughter", "crying"]).to_numpy()]
        v["duration_s"] = v["end_s"] - v["start_s"]
        rows.append(v[cols])
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.concat(rows, ignore_index=True).sort_values("start_s").reset_index(drop=True)


def apply_gates(events: pd.DataFrame, p_rem: np.ndarray, disturbances: list[dict], cfg: GateConfig = GateConfig(),
                rem: bool = True, pause: bool = True, range_gate: bool = True) -> pd.DataFrame:
    """return the events with a boolean ``kept`` column and the first gate that removed each."""
    ev = events.copy()
    ev["kept"] = True
    ev["removed_by"] = ""
    if not len(ev):
        return ev
    p_rem = np.asarray(p_rem, dtype=float)
    epoch = np.minimum((ev["start_s"].to_numpy() // EPOCH_S).astype(int), len(p_rem) - 1)
    ev["p_rem"] = p_rem[epoch]

    def drop(mask, reason):
        m = mask & ev["kept"].to_numpy()
        ev.loc[m, "kept"] = False
        ev.loc[m, "removed_by"] = reason

    if rem:
        drop(ev["p_rem"].to_numpy() < cfg.tau, "rem_gate")
    if pause and disturbances:
        ends = np.array([d["end_s"] for d in disturbances])
        st = ev["start_s"].to_numpy()
        after = st[:, None] - ends[None, :]
        drop(((after >= -cfg.pause_before_s) & (after <= cfg.pause_after_s)).any(axis=1), "pause_check")
    if range_gate:
        motion = (ev["source"] == "motion").to_numpy()
        fs = ev["frac_sleeper"].to_numpy(dtype=float)
        fp = ev["frac_partner"].to_numpy(dtype=float)
        bad = ~np.isfinite(fs) | (fs < cfg.min_sleeper_frac) | (fs < fp)
        drop(motion & bad, "range_gate")
    return ev
