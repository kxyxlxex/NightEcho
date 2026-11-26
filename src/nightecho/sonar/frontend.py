"""Acoustic front end, chain steps 2-4: align, dechirp, range fft.

Turns 48 khz microphone samples into complex range profiles at 100 frames
per second. It is streaming: feed any block size and the output does not
depend on how the audio was split, which keeps it identical to the kotlin port.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .params import ADULT, SonarConfig, bandpass_fir, reference_chirp


class Frontend:
    def __init__(self, cfg: SonarConfig = ADULT):
        self.cfg = cfg
        self.n = cfg.n_chirp
        self.h = bandpass_fir(cfg)
        self.ref = reference_chirp(cfg)
        self.align_samples = int(round(cfg.align_seconds * cfg.fs))
        if self.align_samples % self.n or self.align_samples < 3 * self.n:
            raise ValueError("alignment window must be a whole number of chirps (at least 3)")
        self._hist = np.zeros(len(self.h) - 1)
        self._pending = np.zeros(0, dtype=np.complex128)
        self.offset: int | None = None
        self.samples_in = 0
        self.frames_out = 0
        self.align_peak_ratio: float | None = None

    def _filter(self, x: np.ndarray) -> np.ndarray:
        ext = np.concatenate([self._hist, x])
        y = signal.lfilter(self.h, [1.0], ext)[len(self._hist):]
        self._hist = ext[-(len(self.h) - 1):]
        return y

    def _align(self, y: np.ndarray) -> int:
        """fold the chirp cross-correlation over periods and take the strongest lag."""
        n = self.n
        xc = signal.correlate(y, self.ref, mode="valid", method="fft")
        periods = (len(xc) - 1) // n
        folded = np.abs(xc[: periods * n]).reshape(periods, n).sum(axis=0)
        best = int(np.argmax(folded))
        self.align_peak_ratio = float(folded[best] / (np.median(folded) + 1e-12))
        return best

    def process(self, pcm: np.ndarray) -> np.ndarray:
        """consume real samples in [-1, 1]; return new range profiles (frames, n_bins)."""
        pcm = np.asarray(pcm, dtype=np.float64)
        self.samples_in += len(pcm)
        y = self._filter(pcm)
        self._pending = np.concatenate([self._pending, y])
        if self.offset is None:
            if len(self._pending) < self.align_samples:
                return np.zeros((0, self.cfg.n_bins), dtype=np.complex128)
            self.offset = self._align(self._pending[: self.align_samples])
            self._pending = self._pending[self.offset:]
        frames = len(self._pending) // self.n
        if frames == 0:
            return np.zeros((0, self.cfg.n_bins), dtype=np.complex128)
        block = self._pending[: frames * self.n].reshape(frames, self.n)
        self._pending = self._pending[frames * self.n:]
        self.frames_out += frames
        return dechirp(block, self.ref, self.cfg.n_bins)


def dechirp(frames: np.ndarray, ref: np.ndarray, n_bins: int) -> np.ndarray:
    """multiply by the conjugate echo and take one dft per frame (positive beat = range)."""
    p = ref[None, :] * np.conj(frames)
    return np.fft.fft(p, axis=1)[:, :n_bins]


def range_profiles(pcm: np.ndarray, cfg: SonarConfig = ADULT) -> tuple[np.ndarray, Frontend]:
    fe = Frontend(cfg)
    return fe.process(pcm), fe
