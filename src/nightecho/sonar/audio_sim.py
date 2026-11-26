"""Raw 48 khz echo simulator for front-end tests and phone parity vectors.

Unlike the fast range-map simulator in ``nightecho.sim``, this one synthesises
the microphone signal itself: the looping tapered chirp travels along a direct
speaker-to-microphone path and reflects off moving targets. Each echo is the
transmitted waveform evaluated exactly at t - tau(t), so no interpolation error
is introduced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .params import ADULT, SonarConfig


@dataclass
class Reflector:
    """a point target; range_m is either a constant or one value per audio sample."""
    range_m: float | np.ndarray
    amplitude: float | np.ndarray = 1.0


def transmitted(t: np.ndarray, cfg: SonarConfig = ADULT) -> np.ndarray:
    """the looping tapered chirp evaluated at arbitrary times (seconds)."""
    period = cfg.chirp_s
    u = np.mod(t, period)
    phase = 2.0 * math.pi * (cfg.f0 * u + 0.5 * cfg.sweep_rate * u * u)
    m = cfg.taper_s
    w = np.ones_like(u)
    lo = u < m
    hi = u > period - m
    w[lo] = 0.5 * (1.0 - np.cos(math.pi * u[lo] / m))
    w[hi] = 0.5 * (1.0 - np.cos(math.pi * (period - u[hi]) / m))
    return np.cos(phase) * w


def simulate_audio(duration_s: float, reflectors: list[Reflector], cfg: SonarConfig = ADULT,
                   volume: float = 0.3, speaker_mic_m: float = 0.10, latency_s: float = 0.0123,
                   direct_amp: float = 1.0, noise_std: float = 1e-3, extra: np.ndarray | None = None,
                   seed: int = 0) -> np.ndarray:
    """microphone samples in [-1, 1] for the given echo scene.

    latency_s models the unknown playback-to-record delay that the
    alignment step must find. echo path length is speaker to target and
    back to the microphone, approximated as 2 * range.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * cfg.fs))
    t = np.arange(n) / cfg.fs
    y = direct_amp * transmitted(t - latency_s - speaker_mic_m / cfg.c, cfg)
    for r in reflectors:
        tau = latency_s + 2.0 * np.asarray(r.range_m, dtype=np.float64) / cfg.c
        y = y + np.asarray(r.amplitude) * transmitted(t - tau, cfg)
    y = volume * y
    if noise_std:
        y = y + rng.normal(0.0, noise_std, n)
    if extra is not None:
        y = y + extra[:n]
    return np.clip(y, -1.0, 1.0)


def breathing_range(duration_s: float, base_m: float, rate_bpm: float = 15.0,
                    depth_mm: float = 5.0, fs: int = 48_000) -> np.ndarray:
    """sinusoidal chest range with the given peak-to-peak depth, one value per sample."""
    t = np.arange(int(round(duration_s * fs))) / fs
    return base_m + 0.5 * depth_mm / 1000.0 * np.sin(2.0 * math.pi * rate_bpm / 60.0 * t)


def echo_amplitude(range_m, reflectivity: float = 1.0, ref_amp: float = 0.03):
    """two-way spreading: amplitude falls as 1 / r squared, ref_amp at 1 m."""
    return reflectivity * ref_amp / np.maximum(np.asarray(range_m), 0.05) ** 2
