"""Evidence for channel decisions and quality checks (steps 1.2 and 1.5).

Kyle's rule: generic ``DX1-DX2`` / ``SX1-SX2`` labels are not mapped to the
tibialis legs until someone verifies them. These functions measure what a
person would look for, so the decision can be made from numbers:

* leg EMG is broadband (much of its power above 20 Hz) and bursty; EEG and
  ECG put most power below 20 Hz,
* the right and left candidates should look alike, and like the chin EMG
  (EMG1-EMG2) more than like an EEG channel.

Quality metrics follow Kyle's reviews of n8, sdb1 and nfle25: storage-limit
(rail) hits, flat epochs, how many digital counts a breath spans, and
chest-abdomen agreement.
"""

from __future__ import annotations

import numpy as np
from scipy import signal, stats

EPOCH_S = 30


def hf_fraction(x: np.ndarray, fs: float, lo: float = 20.0) -> float:
    """share of power above lo hz (up to 100 hz or 0.45 fs) among 0.5 hz and above."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < fs * 60:
        return float("nan")
    f, p = signal.welch(x - x.mean(), fs, nperseg=int(min(len(x), 4 * fs)))
    top = min(100.0, 0.45 * fs)
    if top <= lo:
        return float("nan")
    num = p[(f >= lo) & (f <= top)].sum()
    den = p[(f >= 0.5) & (f <= top)].sum()
    return float(num / den) if den > 0 else float("nan")


def envelope_kurtosis(x: np.ndarray, fs: float) -> float:
    """bursts make the rectified, 2 hz smoothed envelope heavy-tailed."""
    x = np.asarray(x, dtype=np.float64)
    if fs <= 25:
        return float("nan")
    hp = signal.butter(4, 10.0, btype="highpass", fs=fs, output="sos")
    lp = signal.butter(2, 2.0, btype="lowpass", fs=fs, output="sos")
    env = signal.sosfiltfilt(lp, np.abs(signal.sosfiltfilt(hp, np.nan_to_num(x))))
    env = env[:: max(1, int(fs // 10))]
    return float(stats.kurtosis(env, fisher=True))


def leg_evidence(cands: dict[str, np.ndarray], fs: dict[str, float], chin: np.ndarray | None, chin_fs: float | None,
                 eeg: np.ndarray | None, eeg_fs: float | None) -> dict:
    out = {}
    ref_chin = hf_fraction(chin, chin_fs) if chin is not None else float("nan")
    ref_eeg = hf_fraction(eeg, eeg_fs) if eeg is not None else float("nan")
    out["chin_hf_frac"] = ref_chin
    out["eeg_hf_frac"] = ref_eeg
    for side, x in cands.items():
        out[f"{side}_fs"] = fs[side]
        out[f"{side}_hf_frac"] = hf_fraction(x, fs[side])
        out[f"{side}_env_kurtosis"] = envelope_kurtosis(x, fs[side])
    # suggestion only; a person records the decision in channel_overrides.csv
    ok = []
    for side in cands:
        h = out[f"{side}_hf_frac"]
        emg_like = (np.isfinite(h) and h >= 0.3 and fs[side] >= 100
                    and (not np.isfinite(ref_eeg) or h >= 2 * ref_eeg)
                    and out[f"{side}_env_kurtosis"] >= 1.0)
        ok.append(bool(emg_like))
    out["suggest_emg"] = bool(ok and all(ok))
    return out


def quantisation_counts(x: np.ndarray, step: float, fs: float, n_epochs: int) -> float:
    """median 30 s peak-to-peak span in digital counts."""
    n = int(EPOCH_S * fs)
    spans = []
    for e in range(min(n_epochs, len(x) // n)):
        seg = x[e * n:(e + 1) * n]
        spans.append(np.ptp(seg) / step if step > 0 else np.nan)
    return float(np.nanmedian(spans)) if spans else float("nan")


def epoch_fractions(rail: np.ndarray, x: np.ndarray, fs: float, n_epochs: int) -> tuple[float, float]:
    n = int(EPOCH_S * fs)
    k = min(n_epochs, len(x) // n)
    if k == 0:
        return float("nan"), float("nan")
    r = rail[: k * n].reshape(k, n).any(axis=1).mean()
    flat = (np.ptp(x[: k * n].reshape(k, n), axis=1) == 0).mean()
    return float(r), float(flat)


def chest_abdomen_agreement(thorax10: np.ndarray, abdomen10: np.ndarray, fs: float = 10.0,
                            window_s: int = 60, max_lag_s: float = 2.0) -> float:
    """median over 60 s windows of the largest |correlation| within +-2 s, in the 0.1-0.7 hz band."""
    if thorax10 is None or abdomen10 is None:
        return float("nan")
    sos = signal.butter(2, [0.1, 0.7], btype="bandpass", fs=fs, output="sos")
    a = np.nan_to_num(thorax10)
    b = np.nan_to_num(abdomen10)
    a = signal.sosfiltfilt(sos, a)
    b = signal.sosfiltfilt(sos, b)
    n = int(window_s * fs)
    lag = int(max_lag_s * fs)
    vals = []
    for i in range(0, min(len(a), len(b)) - n, n):
        x, y = a[i:i + n], b[i:i + n]
        if np.isnan(thorax10[i:i + n]).any() or np.isnan(abdomen10[i:i + n]).any() or x.std() == 0 or y.std() == 0:
            continue
        best = 0.0
        for k in range(-lag, lag + 1, 2):
            xs = x[max(0, k): n + min(0, k)]
            ys = y[max(0, -k): n - max(0, k)]
            best = max(best, abs(float(np.corrcoef(xs, ys)[0, 1])))
        vals.append(best)
    return float(np.median(vals)) if vals else float("nan")
