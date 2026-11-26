"""One preprocessed sleep-study night on the shared 10 hz grid (step 1.6 output)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EPOCH_S = 30
FS = 10.0
STAGE_CODES = {"wake": 0, "n1": 1, "n2": 2, "n3": 3, "rem": 4, "unknown": -1}
STAGE_NAMES = {v: k for k, v in STAGE_CODES.items()}
# three-class target for the stager: wake, nrem, rem
WAKE, NREM, REM = 0, 1, 2
CLASS_NAMES = ("wake", "nrem", "rem")
SIGNALS = ("thorax", "abdomen", "airflow", "tib_left", "tib_right")


def to_three_class(stages: np.ndarray) -> np.ndarray:
    s = np.asarray(stages)
    out = np.full(s.shape, -1, dtype=np.int8)
    out[s == 0] = WAKE
    out[(s >= 1) & (s <= 3)] = NREM
    out[s == 4] = REM
    return out


@dataclass
class PsgNight:
    subject_id: str
    record_id: str
    dataset: str
    diagnosis: str
    stages: np.ndarray
    thorax: np.ndarray | None = None
    abdomen: np.ndarray | None = None
    airflow: np.ndarray | None = None
    tib_left: np.ndarray | None = None
    tib_right: np.ndarray | None = None
    fs: float = FS
    start_clock_s: float = float("nan")
    age: float = float("nan")
    sex: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n_epochs(self) -> int:
        return int(len(self.stages))

    @property
    def n_samples(self) -> int:
        return int(self.n_epochs * EPOCH_S * self.fs)

    @property
    def is_rbd(self) -> bool:
        return self.diagnosis == "rbd"

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"stages": np.asarray(self.stages, dtype=np.int8)}
        for name in SIGNALS:
            v = getattr(self, name)
            if v is not None:
                arrays[name] = np.asarray(v, dtype=np.float32)
        info = {k: getattr(self, k) for k in (
            "subject_id", "record_id", "dataset", "diagnosis", "fs", "start_clock_s", "age", "sex")}
        info["meta"] = self.meta
        arrays["info"] = np.frombuffer(json.dumps(info, default=_jsonable).encode(), dtype=np.uint8)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "PsgNight":
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(bytes(z["info"]).decode())
            sig = {name: (z[name].astype(np.float64) if name in z.files else None) for name in SIGNALS}
            stages = z["stages"].astype(np.int8)
        meta = info.pop("meta", {})
        return cls(stages=stages, meta=meta, **sig, **info)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
