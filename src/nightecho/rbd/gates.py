"""Per-event filtering for rbd screening (steps 5.1-5.4, figure 3 left column).

Each gate removes one known rbd lookalike:
* rem gate: events must fall in epochs whose rem probability is at least tau
  (removes nrem parasomnias and nightmares on waking),
* breathing-pause check: drops events starting within 10 s after a breathing
  disturbance ends (removes apnea arousals; they are logged separately),
* range gate: keeps events from the sleeper's chest and leg zone and drops
  partner and pet movement.
Kotlin port: ``RbdNight.kt``.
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
