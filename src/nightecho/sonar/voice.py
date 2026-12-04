"""Voice band (chain step 10): low-pass to 8 khz, resample to 16 khz, run yamnet.

Only labels and timestamps are kept; the audio is discarded. Silent frames are
skipped by an energy gate to save battery. The yamnet tflite model and class
map are downloaded once by ``fetch_yamnet`` (Apache 2.0, from Google).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy import signal

YAMNET_URL = "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite"
CLASS_MAP_URL = "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv"
FRAME = 15600  # 0.975 s at 16 khz
GROUPS = {
    "speech": ["speech", "child speech kid speaking", "conversation", "narration monologue", "babbling", "whispering"],
    "shout": ["shout", "bellow", "whoop", "yell", "children shouting", "screaming"],
    "laughter": ["laughter", "baby laughter", "giggle", "snicker", "belly laugh", "chuckle chortle"],
    "crying": ["crying sobbing", "baby cry infant cry", "whimper", "wail moan"],
    "snoring": ["snoring"],
}


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", name.lower())).strip()


def fetch_yamnet(dest: Path) -> tuple[Path, Path]:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    model, cmap = dest / "yamnet.tflite", dest / "yamnet_class_map.csv"
    for url, path in ((YAMNET_URL, model), (CLASS_MAP_URL, cmap)):
        if not path.exists():
            with urlopen(url, timeout=120) as r:
                path.write_bytes(r.read())
    return model, cmap


def class_groups(class_map_csv: Path) -> dict[int, str]:
    lookup = {_norm(n): g for g, names in GROUPS.items() for n in names}
    out = {}
    with open(class_map_csv, newline="") as f:
        for row in csv.DictReader(f):
            g = lookup.get(_norm(row["display_name"]))
            if g:
                out[int(row["index"])] = g
    return out


def to_16k(pcm48: np.ndarray) -> np.ndarray:
    """low-pass below 8 khz and resample 48 -> 16 khz (resample_poly's filter does both)."""
    return signal.resample_poly(np.asarray(pcm48, dtype=np.float64), 1, 3)


class VoiceBand:
    def __init__(self, model_path: Path, class_map_csv: Path, gate_dbfs: float = -55.0, min_score: float = 0.3):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter  # type: ignore
        self.interp = Interpreter(model_path=str(model_path))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.groups = class_groups(class_map_csv)
        self.gate = 10 ** (gate_dbfs / 20.0)
        self.min_score = min_score

    def classify(self, frame16k: np.ndarray) -> np.ndarray:
        x = frame16k.astype(np.float32).reshape(self.inp["shape"]) if np.prod(self.inp["shape"]) == FRAME \
            else frame16k.astype(np.float32)
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        return np.asarray(self.interp.get_tensor(self.out["index"])).reshape(-1)

    def events(self, pcm48: np.ndarray, t0: float = 0.0) -> pd.DataFrame:
        x = to_16k(pcm48)
        rows = []
        for i in range(0, len(x) - FRAME + 1, FRAME):
            fr = x[i: i + FRAME]
            if np.sqrt(np.mean(fr * fr)) < self.gate:
                continue
            scores = self.classify(fr)
            best = {}
            for idx, g in self.groups.items():
                if idx < len(scores) and scores[idx] >= self.min_score:
                    best[g] = max(best.get(g, 0.0), float(scores[idx]))
            for g, s in best.items():
                rows.append({"time_s": t0 + i / 16000.0, "duration_s": FRAME / 16000.0, "label": g, "score": s})
        del x
        return pd.DataFrame(rows, columns=["time_s", "duration_s", "label", "score"])
