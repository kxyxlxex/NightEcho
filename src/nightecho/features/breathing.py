"""Breathing features per 30-second epoch (step 3.2)."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

FS = 10.0
BAND = (0.1, 0.7)


def _clean(x: np.ndarray) -> np.ndarray | None:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    if ok.mean() < 0.8:
        return None
    if not ok.all():
        idx = np.arange(len(x))
        x = np.interp(idx, idx[ok], x[ok])
    return x - x.mean()


def rate_bpm(x: np.ndarray, fs: float = FS, nfft: int = 8192) -> float:
    """spectral peak in 0.1-0.7 hz with zero padding and parabolic interpolation."""
    x = _clean(x)
    if x is None or not np.any(x):
        return float("nan")
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * w, nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = np.where((f >= BAND[0]) & (f <= BAND[1]))[0]
    k = band[int(np.argmax(spec[band]))]
    if 0 < k < len(spec) - 1:
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        denom = a - 2 * b + c
        off = 0.5 * (a - c) / denom if denom != 0 else 0.0
    else:
        off = 0.0
    return float((k + off) * fs / nfft * 60.0)


def breaths(x: np.ndarray, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    """indices of breath peaks and troughs (at most one breath per 1.43 s)."""
    x = _clean(x)
    if x is None:
        return np.zeros(0, int), np.zeros(0, int)
    dist = max(1, int(fs / BAND[1]))
    prom = 0.3 * np.std(x)
    peaks, _ = signal.find_peaks(x, distance=dist, prominence=prom)
    troughs, _ = signal.find_peaks(-x, distance=dist, prominence=prom)
    return peaks, troughs


def interval_cv(x: np.ndarray, fs: float = FS) -> float:
    peaks, _ = breaths(x, fs)
    if len(peaks) < 3:
        return float("nan")
    iv = np.diff(peaks) / fs
    return float(np.std(iv) / np.mean(iv))


def depth(x: np.ndarray, fs: float = FS) -> float:
    """median peak-to-peak: each peak minus the trough before it."""
    xc = _clean(x)
    if xc is None:
        return float("nan")
    peaks, troughs = breaths(x, fs)
    p2p = []
    for p in peaks:
        before = troughs[troughs < p]
        if len(before):
            p2p.append(xc[p] - xc[before[-1]])
    return float(np.median(p2p)) if p2p else float(np.ptp(xc))


def regularity(x: np.ndarray, fs: float = FS) -> float:
    """highest normalised autocorrelation at lags of 1/0.7 to 1/0.1 s.

    uses the unbiased estimate (each lag divided by its overlap length), so a
    perfectly periodic breath scores about 1 regardless of its period.
    """
    x = _clean(x)
    if x is None or not np.any(x):
        return float("nan")
    n = len(x)
    ac = np.correlate(x, x, mode="full")[n - 1:] / (n - np.arange(n))
    ac = ac / ac[0]
    lo, hi = int(math.ceil(fs / BAND[1])), min(n - 1, int(fs / BAND[0]))
    return float(np.max(ac[lo: hi + 1])) if hi > lo else float("nan")


def epoch_features(x: np.ndarray, fs: float = FS) -> dict:
    return {
        "br_rate": rate_bpm(x, fs),
        "br_cv": interval_cv(x, fs),
        "br_depth": depth(x, fs),
        "br_regularity": regularity(x, fs),
        "br_valid": float(np.isfinite(np.asarray(x, dtype=float)).mean()),
    }


def depth_change(depths: np.ndarray) -> np.ndarray:
    """change in depth from the previous two epochs (ratio minus one)."""
    d = np.asarray(depths, dtype=np.float64)
    out = np.full(len(d), np.nan)
    for i in range(2, len(d)):
        ref = np.nanmean(d[i - 2: i]) if np.isfinite(d[i - 2: i]).any() else np.nan
        if np.isfinite(ref) and ref > 0 and np.isfinite(d[i]):
            out[i] = d[i] / ref - 1.0
    return out
