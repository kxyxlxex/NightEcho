"""Vocal features per epoch (step 3.5). Real recordings only.

The voice band keeps only yamnet labels and timestamps (see
``nightecho.sonar.voice``). Simulated nights have no audio, so their vocal
features are nan and ``vc_has_audio`` is 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VOCAL_CLASSES = ("speech", "shout", "laughter", "crying", "snoring")


def epoch_features(vocal: pd.DataFrame | None, n_epochs: int, epoch_s: int = 30) -> dict[str, np.ndarray]:
    out = {f"vc_{c}": np.full(n_epochs, np.nan) for c in VOCAL_CLASSES}
    out["vc_has_audio"] = np.zeros(n_epochs)
    if vocal is None:
        return out
    for c in VOCAL_CLASSES:
        out[f"vc_{c}"] = np.zeros(n_epochs)
    out["vc_has_audio"] = np.ones(n_epochs)
    if not len(vocal):
        return out
    for t, label in zip(vocal["time_s"], vocal["label"]):
        ep = int(t // epoch_s)
        if 0 <= ep < n_epochs and label in VOCAL_CLASSES:
            out[f"vc_{label}"][ep] += 1
    return out
