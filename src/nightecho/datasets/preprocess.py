"""Signal preprocessing to the shared 10 hz grid (step 1.6).

* chest belt (and abdomen, airflow): low-pass at 2 hz, resample to 10 hz,
* leg emg: high-pass at 10 hz, rectify, smooth into an envelope (2 hz
  low-pass), resample to 10 hz, in microvolts,
* any 30-second epoch that touches a storage-limit (rail) sample, plus a
  one-second margin, becomes nan for that channel (as in Kyle's nfle25 review).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal

from .night import EPOCH_S, FS

OUT_FS = int(FS)


def _resample(x: np.ndarray, fs: float) -> np.ndarray:
    r = Fraction(OUT_FS / fs).limit_denominator(1000)
    if r == 1:
        return x.copy()
    return signal.resample_poly(x, r.numerator, r.denominator, padtype="line")


def _fit_grid(x: np.ndarray, n_epochs: int) -> np.ndarray:
    n = n_epochs * EPOCH_S * OUT_FS
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.full(n - len(x), np.nan)])


def rail_epochs(rail: np.ndarray, fs: float, n_epochs: int, margin_s: float = 1.0) -> np.ndarray:
    bad = np.zeros(n_epochs, dtype=bool)
    idx = np.flatnonzero(rail)
    if len(idx):
        per = EPOCH_S * fs
        lo = np.floor(np.maximum(0, idx - margin_s * fs) / per).astype(int)
        hi = np.floor((idx + margin_s * fs) / per).astype(int)
        for a, b in zip(lo, hi):
            bad[a: min(b, n_epochs - 1) + 1] = True
    return bad


def _mask(x10: np.ndarray, bad_epochs: np.ndarray) -> np.ndarray:
    x = x10.copy()
    for e in np.flatnonzero(bad_epochs):
        x[e * EPOCH_S * OUT_FS:(e + 1) * EPOCH_S * OUT_FS] = np.nan
    return x


def respiratory(x: np.ndarray, fs: float, n_epochs: int, rail: np.ndarray | None = None) -> np.ndarray:
    cutoff = min(2.0, 0.45 * fs)
    sos = signal.butter(4, cutoff, btype="lowpass", fs=fs, output="sos")
    y = _fit_grid(_resample(signal.sosfiltfilt(sos, x), fs), n_epochs)
    return _mask(y, rail_epochs(rail, fs, n_epochs)) if rail is not None else y


def emg_envelope(x_uv: np.ndarray, fs: float, n_epochs: int, rail: np.ndarray | None = None) -> np.ndarray:
    if fs <= 25:
        raise ValueError("emg sampled too slowly for a 10 hz high-pass")
    hp = signal.butter(4, 10.0, btype="highpass", fs=fs, output="sos")
    rect = np.abs(signal.sosfiltfilt(hp, x_uv))
    lp = signal.butter(2, 2.0, btype="lowpass", fs=fs, output="sos")
    env = np.maximum(signal.sosfiltfilt(lp, rect), 0.0)
    y = _fit_grid(_resample(env, fs), n_epochs)
    y = np.maximum(y, 0.0)
    return _mask(y, rail_epochs(rail, fs, n_epochs)) if rail is not None else y
