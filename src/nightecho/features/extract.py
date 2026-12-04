"""Feature matrix per night (steps 3.1-3.8): one row per 30-second epoch, saved as parquet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.night import EPOCH_S, to_three_class
from ..sim.psg2sonar import SimNight
from . import breathing, disturbance, movement, vocal
from .context import context_features

FS = 10.0
ID_COLUMNS = ["subject_id", "version", "epoch", "diagnosis", "dataset", "stage", "target", "sig_missing"]


def night_features(sim: SimNight) -> tuple[pd.DataFrame, list[dict]]:
    n_ep = sim.n_epochs
    n = int(EPOCH_S * FS)
    rows = []
    for ep in range(n_ep):
        seg = sim.breath_mm[ep * n: (ep + 1) * n]
        if len(seg) < n:
            seg = np.concatenate([seg, np.full(n - len(seg), np.nan)])
        rows.append(breathing.epoch_features(seg))
    df = pd.DataFrame(rows)
    df["br_depth_change"] = breathing.depth_change(df["br_depth"].to_numpy())
    events = disturbance.detect(sim.breath_mm)
    for k, v in disturbance.epoch_features(events, n_ep).items():
        df[k] = v
    for k, v in movement.epoch_features(sim.bursts, sim.motion, n_ep).items():
        df[k] = v
    for k, v in vocal.epoch_features(sim.vocal, n_ep).items():
        df[k] = v
    q = sim.quality.astype(float)
    df["sig_quality"] = [q[ep * n: (ep + 1) * n].mean() if ep * n < len(q) else 0.0 for ep in range(n_ep)]
    lock = np.asarray(sim.lock_bin)
    df["sig_locked"] = [float((lock[ep * EPOCH_S: (ep + 1) * EPOCH_S] >= 0).mean()) if ep * EPOCH_S < len(lock) else 0.0
                        for ep in range(n_ep)]
    df = pd.concat([df, context_features(df, sim.start_clock_s)], axis=1)
    ids = pd.DataFrame({
        "subject_id": sim.subject_id, "version": sim.version, "epoch": np.arange(n_ep),
        "diagnosis": sim.diagnosis, "dataset": sim.dataset,
        "stage": sim.stages.astype(int), "target": to_three_class(sim.stages).astype(int),
    })
    out = pd.concat([ids, df], axis=1)
    miss = np.zeros(n_ep, bool) if sim.missing is None else np.asarray(sim.missing, bool)[:n_ep]
    out["sig_missing"] = miss.astype(float)
    # not-recorded epochs never train or score the stager
    out.loc[miss, "target"] = -1
    return out, events


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in ID_COLUMNS]


def save_features(df: pd.DataFrame, events: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    path.with_suffix(".disturbances.json").write_text(json.dumps(events))
    return path


def load_disturbances(feature_path: Path) -> list[dict]:
    p = Path(feature_path).with_suffix(".disturbances.json")
    return json.loads(p.read_text()) if p.exists() else []
