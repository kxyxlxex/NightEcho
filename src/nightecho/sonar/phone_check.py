"""Phone response check (step 8.2) and first proof of concept (step 8.3).

8.2: record the step 8.1 wav while it plays, then check that the 18-22 khz
sweep is present and the direct speaker-to-microphone path is visible, and
choose the band for that phone.

8.3: process 10 minutes of a still, breathing teammate and plot the phase of
the locked bin. These tools read a recording the team made with consent; they
write only plots and numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from ..features.breathing import rate_bpm
from .chain import run_chain
from .chirp import read_wav
from .frontend import Frontend
from .params import ADULT, NARROW, SonarConfig


def band_report(pcm: np.ndarray, fs: int) -> dict:
    f, pxx = signal.welch(pcm, fs, nperseg=4096)
    def band_db(lo, hi):
        m = (f >= lo) & (f < hi)
        return float(10 * np.log10(pxx[m].mean() + 1e-20))
    noise = band_db(14_000, 16_000)
    bands = {f"{lo // 1000}-{(lo + 500) / 1000:g}k": band_db(lo, lo + 500) for lo in range(16_000, 24_000, 500)}
    low, high = band_db(18_000, 20_000), band_db(20_000, 22_000)
    return {"noise_14_16k_db": noise, "sweep_18_20k_db": low, "sweep_20_22k_db": high,
            "snr_18_20k_db": low - noise, "snr_20_22k_db": high - noise, "bands_db": bands}


def phone_check(wav: Path, out_png: Path | None = None, cfg: SonarConfig = ADULT) -> dict:
    pcm, fs = read_wav(wav)
    if fs != cfg.fs:
        raise ValueError(f"expected a {cfg.fs} hz recording, got {fs} hz; record uncompressed at 48 khz")
    rep = band_report(pcm, fs)
    fe = Frontend(cfg)
    fe.process(pcm[: int(2 * fs)])
    rep["direct_path_peak_ratio"] = fe.align_peak_ratio
    rep["direct_path_visible"] = bool(fe.align_peak_ratio and fe.align_peak_ratio > 5)
    full = rep["snr_20_22k_db"] >= 10 and rep["snr_20_22k_db"] >= rep["snr_18_20k_db"] - 10
    rep["recommended_band"] = "18-22 kHz (adult)" if full else "18-20 kHz (narrow)"
    rep["recommended_mode"] = "adult" if full else "narrow"
    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        seg = pcm[: int(min(len(pcm), 5 * fs))]
        f, t, s = signal.spectrogram(seg, fs, nperseg=1024, noverlap=768)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.pcolormesh(t, f / 1000, 10 * np.log10(s + 1e-20), shading="auto", cmap="magma")
        ax.set(ylim=(14, 24), xlabel="seconds", ylabel="khz", title=f"{Path(wav).name}: {rep['recommended_band']}")
        fig.tight_layout()
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=120)
        plt.close(fig)
    return rep


def process_recording(wav: Path, out_dir: Path, mode: str = "adult") -> dict:
    cfg = ADULT if mode == "adult" else NARROW
    pcm, fs = read_wav(wav)
    if fs != cfg.fs:
        raise ValueError("expected a 48 khz recording")
    fe = Frontend(cfg)
    frames = fe.process(pcm)
    del pcm
    out = run_chain(frames, cfg)
    b = out.breath_mm
    rows = []
    for e in range(len(b) // 300):
        seg = b[e * 300:(e + 1) * 300]
        rows.append({"epoch_start_s": e * 30.0, "phone_bpm": rate_bpm(seg) if np.isfinite(seg).mean() > 0.8 else np.nan})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "phone_epochs.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 8))
    mag = np.abs(frames[:, : cfg.k_max + 3])
    ax[0].imshow(20 * np.log10(mag.T + 1e-9), aspect="auto", origin="lower", cmap="viridis",
                 extent=[0, len(frames) / 100, 0, (cfg.k_max + 3) * cfg.range_bin_m])
    ax[0].set(ylabel="range (m)", title="range-time map")
    t = np.arange(len(b)) / 10.0
    ax[1].plot(t, b, lw=0.6)
    ax[1].set(ylabel="chest displacement (mm)", title="breathing from the locked bin")
    lock = out.lock_bin.astype(float)
    lock[lock < 0] = np.nan
    ax[2].plot(np.arange(len(lock)), lock * cfg.range_bin_m)
    ax[2].set(xlabel="seconds", ylabel="locked range (m)")
    fig.tight_layout()
    fig.savefig(out_dir / "breathing_proof.png", dpi=130)
    plt.close(fig)
    rates = pd.DataFrame(rows)["phone_bpm"]
    return {"frames": int(len(frames)), "seconds": len(frames) / 100.0, "align_peak_ratio": fe.align_peak_ratio,
            "median_rate_bpm": float(rates.median()), "locked_range_m": float(np.nanmedian(lock) * cfg.range_bin_m),
            "bursts": len(out.bursts)}
