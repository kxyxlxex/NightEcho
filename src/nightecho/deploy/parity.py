"""Python-to-phone parity vectors (step 8.6).

Writes one recording and everything the python chain computes from it. The
kotlin unit tests (``app/src/test``) run the kotlin chain on the same
samples and must match: identical integer decisions (alignment offset, locked
bin, bursts, bed exits) and floating values within a small tolerance.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np

from ..sonar.audio_sim import Reflector, echo_amplitude, simulate_audio
from ..sonar.chain import run_chain
from ..sonar.chirp import to_int16
from ..sonar.frontend import Frontend
from ..sonar.params import ADULT, SonarConfig
from ..staging.nn import normalize_window

FS = 48_000


def parity_scene(duration_s: float = 70.0, seed: int = 7, cfg: SonarConfig = ADULT) -> np.ndarray:
    """breathing sleeper, an arm movement, then a bed exit (sit up, walk away)."""
    n = int(duration_s * FS)
    t = np.arange(n) / FS
    r0 = 0.7
    chest = r0 + 0.003 * np.sin(2 * math.pi * 0.25 * t)
    amp = echo_amplitude(np.full(n, r0))
    arm = np.full(n, r0)
    arm_amp = np.zeros(n)
    a, b = int(36 * FS), int(38 * FS)
    u = (np.arange(b - a)) / FS
    arm[a:b] = r0 + 0.12 * np.sin(2 * math.pi * 1.5 * u)
    arm_amp[a:b] = echo_amplitude(r0, 0.5)
    s0, s1, s2 = int(46 * FS), int(48.5 * FS), int(50 * FS)
    us = np.arange(s1 - s0) / FS
    chest[s0:s1] = r0 + 0.15 * np.sin(math.pi * us / 2.5)
    uw = np.arange(s2 - s1) / FS
    chest[s1:s2] = r0 + 0.15 + 1.2 * uw
    amp[s1:s2] *= np.linspace(1, 0.3, s2 - s1)
    amp[s2:] = 0.0
    refl = [Reflector(chest, amp), Reflector(arm, arm_amp), Reflector(1.3, echo_amplitude(1.3, 2.0)),
            Reflector(0.35, echo_amplitude(0.35, 0.3))]
    y = simulate_audio(duration_s, refl, cfg, volume=0.3, noise_std=1.5e-3, seed=seed)
    return to_int16(y)


def write_parity_vectors(out_dir: Path, cfg: SonarConfig = ADULT, duration_s: float = 60.0) -> dict:
    """front end: 4 s of int16 audio and every frame it yields (float64).
    chain: the full scene's frames stored as complex64 (the python chain also
    runs on the rounded values, so both sides start from identical input)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pcm16 = parity_scene(duration_s=duration_s, cfg=cfg)
    head = pcm16[: 4 * FS]
    with gzip.open(out_dir / "audio_4s.pcm16le.gz", "wb", compresslevel=9) as f:
        f.write(head.astype("<i2").tobytes())
    fe_head = Frontend(cfg)
    fr_head = fe_head.process(head.astype(np.float64) / 32768.0)
    with gzip.open(out_dir / "frontend_frames.f64le.gz", "wb", compresslevel=9) as f:
        f.write(np.stack([fr_head.real, fr_head.imag], axis=-1).astype("<f8").tobytes())
    fe = Frontend(cfg)
    frames = fe.process(pcm16.astype(np.float64) / 32768.0).astype(np.complex64).astype(np.complex128)
    with gzip.open(out_dir / "chain_frames.c64le.gz", "wb", compresslevel=9) as f:
        f.write(np.stack([frames.real, frames.imag], axis=-1).astype("<f4").tobytes())
    out = run_chain(frames, cfg)

    def fl(a):
        return [None if not np.isfinite(v) else float(v) for v in a]

    expected = {
        "fs": cfg.fs, "n_bins": cfg.n_bins,
        "frontend": {"n_samples": int(len(head)), "align_offset": int(fe_head.offset),
                     "n_frames": int(len(fr_head)), "align_peak_ratio": fe_head.align_peak_ratio},
        "chain": {"n_frames": int(len(frames)), "lock_bin": out.lock_bin.tolist(),
                  "partner_bin": out.partner_bin.tolist(), "state": out.state.tolist(),
                  "breath_mm": fl(out.breath_mm), "motion": fl(out.motion), "presence": fl(out.presence),
                  "quality": out.quality.astype(int).tolist(),
                  "bursts": [b.as_dict() for b in out.bursts],
                  "exits": [{"alert_s": e.alert_s, "motion_end_s": e.motion_end_s, "lock_bin": e.lock_bin}
                            for e in out.exits],
                  "returns": out.returns},
    }
    (out_dir / "parity_expected.json").write_text(json.dumps(expected))
    # stager input normalisation parity
    rng = np.random.default_rng(3)
    win = rng.normal(size=(4, 300, 3)).astype(np.float32)
    win[..., 1] = np.abs(win[..., 1]) * 5
    win[..., 2] = (rng.random((4, 300)) > 0.2).astype(np.float32)
    win[2, :, 0] = np.nan
    (out_dir / "stager_norm.json").write_text(json.dumps({
        "input": np.nan_to_num(win, nan=-999.0).tolist(), "nan_marker": -999.0,
        "expected": normalize_window(win).tolist()}))
    return {"frames": len(frames), "bursts": len(out.bursts), "exits": len(out.exits), "offset": int(fe_head.offset)}
