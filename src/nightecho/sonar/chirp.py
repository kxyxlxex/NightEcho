"""Chirp generation and the step 8.1 test wav."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .params import ADULT, SonarConfig, chirp_phase, taper


def chirp(cfg: SonarConfig = ADULT) -> np.ndarray:
    """one tapered real chirp, peak amplitude 1."""
    return np.cos(chirp_phase(cfg)) * taper(cfg)


def chirp_train(seconds: float, cfg: SonarConfig = ADULT, volume: float = 0.2) -> np.ndarray:
    """looping chirps for the given duration, scaled to the given peak volume."""
    reps = int(round(seconds * cfg.frame_rate))
    return np.tile(chirp(cfg), reps) * volume


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")


def write_wav(path: Path, samples: np.ndarray, fs: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = samples if samples.dtype == np.int16 else to_int16(samples)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(data.astype("<i2").tobytes())
    return path


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """read a mono or stereo 16-bit pcm wav as float in [-1, 1] (first channel)."""
    with wave.open(str(path), "rb") as w:
        fs = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("expected 16-bit pcm audio")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels)[:, 0]
    return data, fs


def make_test_wav(path: Path, minutes: float = 10.0, cfg: SonarConfig = ADULT,
                  volume: float = 0.2) -> Path:
    """step 8.1: a 48 khz wav of looping 10 ms chirps with 0.5 ms tapers."""
    return write_wav(path, chirp_train(minutes * 60.0, cfg, volume), cfg.fs)
