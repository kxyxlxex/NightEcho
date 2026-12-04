"""File layout and cached access to simulated nights and their features."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.night import to_three_class
from ..features.extract import feature_columns, load_disturbances
from ..sim.psg2sonar import SimNight
from ..staging.nn import night_inputs

KEY = re.compile(r"^(?P<subject>.+)__v(?P<version>\d+)$")


def night_key(subject: str, version: int) -> str:
    return f"{subject}__v{version}"


class SimStore:
    def __init__(self, sim_dir: Path, feat_dir: Path | None = None):
        self.sim_dir = Path(sim_dir)
        self.feat_dir = Path(feat_dir) if feat_dir else self.sim_dir.parent / "features"

    def keys(self) -> list[tuple[str, int]]:
        out = []
        for p in sorted(self.sim_dir.glob("*.npz")):
            m = KEY.match(p.stem)
            if m:
                out.append((m["subject"], int(m["version"])))
        return out

    def nights_of(self, subjects) -> list[tuple[str, int]]:
        s = set(subjects)
        return [k for k in self.keys() if k[0] in s]

    def sim_path(self, subject: str, version: int) -> Path:
        return self.sim_dir / f"{night_key(subject, version)}.npz"

    def feat_path(self, subject: str, version: int) -> Path:
        return self.feat_dir / f"{night_key(subject, version)}.parquet"

    @lru_cache(maxsize=None)
    def features(self, subject: str, version: int) -> pd.DataFrame:
        return pd.read_parquet(self.feat_path(subject, version))

    @lru_cache(maxsize=None)
    def disturbances(self, subject: str, version: int) -> list[dict]:
        return load_disturbances(self.feat_path(subject, version))

    @lru_cache(maxsize=4096)
    def sim(self, subject: str, version: int) -> SimNight:
        return SimNight.load(self.sim_path(subject, version))

    @lru_cache(maxsize=None)
    def signals(self, subject: str, version: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.sim(subject, version)
        sig = night_inputs(s.breath_mm, s.motion, s.quality, s.n_epochs)
        return sig, to_three_class(s.stages).astype(np.int64)

    @staticmethod
    def clear_cache() -> None:
        """the caches live on the class, so a worker running many folds keeps every store's nights; clear per fold."""
        for f in (SimStore.features, SimStore.disturbances, SimStore.sim, SimStore.signals):
            f.cache_clear()

    def feature_frame(self, keys) -> pd.DataFrame:
        return pd.concat([self.features(s, v) for s, v in keys], ignore_index=True)

    def columns(self) -> list[str]:
        k = self.keys()[0]
        return feature_columns(self.features(*k))
