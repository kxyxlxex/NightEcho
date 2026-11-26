"""Sonar parameters shared by the python chain, the simulator and the phone app.

Every number here comes from the proposal's "Sonar sensing design" section.
The phone app reads the same values from ``sonar_params.json`` (see
``export_params``) so both sides use identical filter taps and coefficients.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class SonarConfig:
    fs: int = 48_000
    f0: float = 18_000.0
    f1: float = 22_000.0
    chirp_s: float = 0.010
    taper_s: float = 0.0005
    c: float = 343.0
    range_min_m: float = 0.2
    range_max_m: float = 1.5
    # bins kept after the range fft; must reach past range_max_m plus kernel spread
    n_bins: int = 40
    fir_taps: int = 127
    fir_margin_hz: float = 200.0
    align_seconds: float = 1.0
    clutter_window_s: float = 10.0
    breath_band_hz: tuple[float, float] = (0.1, 0.7)
    breath_filter_order: int = 2
    lock_window_s: int = 30
    lock_switch_s: int = 60
    partner_min_sep_bins: int = 4
    partner_min_ratio: float = 0.1
    zone_halfwidth_bins: int = 2
    lock_settle_s: float = 10.0
    motion_mad_k: float = 5.0
    motion_min_s: float = 0.5
    motion_gap_s: float = 0.5
    motion_baseline_s: int = 300
    motion_update_s: int = 30
    motion_warmup_s: int = 30
    large_motion_min_s: float = 1.0
    large_motion_mad_k: float = 10.0
    presence_window_s: int = 5
    bed_exit_empty_s: int = 5
    bed_exit_search_s: int = 60
    # "empty" means the sleeper zone sits at the noise floor. a rule relative to the
    # usual level (10% of it) fired about 14 times a night on real lab nights,
    # because breathing depth swings 10x or more; real exits fall to 1.0-1.05x noise
    empty_noise_k: float = 1.5
    empty_occupied_frac: float = 0.0
    occupied_tau_s: float = 120.0
    # bed exits are armed only once the sleeper has been seen this far above noise
    exit_arm_k: float = 5.0
    return_hold_s: int = 10
    return_occupied_frac: float = 0.3
    mode: str = "adult"

    # derived quantities
    @property
    def bandwidth(self) -> float:
        return self.f1 - self.f0

    @property
    def fc(self) -> float:
        return 0.5 * (self.f0 + self.f1)

    @property
    def n_chirp(self) -> int:
        return int(round(self.fs * self.chirp_s))

    @property
    def frame_rate(self) -> float:
        return 1.0 / self.chirp_s

    @property
    def sweep_rate(self) -> float:
        return self.bandwidth / self.chirp_s

    @property
    def range_bin_m(self) -> float:
        """delta r = c / 2b, about 4.3 cm for the 4 khz adult sweep."""
        return self.c / (2.0 * self.bandwidth)

    @property
    def unambiguous_range_m(self) -> float:
        """c * t / 2 (1.715 m): echoes from farther away fold back into the window."""
        return self.c * self.chirp_s / 2.0

    @property
    def wavelength_m(self) -> float:
        """lambda = c / f at the sweep centre, about 1.7 cm at 20 khz."""
        return self.c / self.fc

    @property
    def k_min(self) -> int:
        return int(round(self.range_min_m / self.range_bin_m))

    @property
    def k_max(self) -> int:
        # nearest bin, so a chest at the 1.5 m limit still has its own bin
        return int(round(self.range_max_m / self.range_bin_m))

    @property
    def frames_per_10hz(self) -> int:
        return int(round(self.frame_rate / 10))

    @property
    def frames_per_second(self) -> int:
        return int(round(self.frame_rate))

    def displacement_mm(self, phase_rad):
        """delta d = lambda * delta phi / 4 pi, returned in millimetres."""
        return np.asarray(phase_rad) * self.wavelength_m / (4.0 * math.pi) * 1000.0

    def phase_for_displacement(self, d_m):
        return 4.0 * math.pi * np.asarray(d_m) / self.wavelength_m


ADULT = SonarConfig()
# pediatric mode sweeps 20-22 khz, which doubles the bin to about 8.6 cm
PEDIATRIC = replace(ADULT, f0=20_000.0, f1=22_000.0, n_bins=22, mode="pediatric")
# narrow band for phones that cannot reach 22 khz (risk table, step 8.2)
NARROW = replace(ADULT, f1=20_000.0, n_bins=22, mode="narrow")


def config_for(mode: str) -> SonarConfig:
    return {"adult": ADULT, "pediatric": PEDIATRIC, "narrow": NARROW}[mode]


def chirp_phase(cfg: SonarConfig, n=None):
    """instantaneous phase of the linear up-chirp at sample indices n (within one chirp)."""
    if n is None:
        n = np.arange(cfg.n_chirp)
    t = np.asarray(n, dtype=np.float64) / cfg.fs
    return 2.0 * math.pi * (cfg.f0 * t + 0.5 * cfg.sweep_rate * t * t)


def taper(cfg: SonarConfig) -> np.ndarray:
    """raised-cosine taper over taper_s at both ends to prevent audible clicks."""
    n = cfg.n_chirp
    m = int(round(cfg.taper_s * cfg.fs))
    w = np.ones(n)
    if m > 0:
        ramp = 0.5 * (1.0 - np.cos(math.pi * (np.arange(m) + 0.5) / m))
        w[:m] = ramp
        w[-m:] = ramp[::-1]
    return w


def reference_chirp(cfg: SonarConfig) -> np.ndarray:
    """complex analytic reference used for alignment and dechirping (untapered)."""
    return np.exp(1j * chirp_phase(cfg))


def bandpass_fir(cfg: SonarConfig) -> np.ndarray:
    """complex band-pass fir that keeps only positive frequencies inside the sweep.

    a real low-pass prototype is shifted up to the sweep centre, so one causal
    filter gives the band-passed analytic signal (steps 3 of the chain).
    """
    half = 0.5 * cfg.bandwidth + cfg.fir_margin_hz
    proto = signal.firwin(cfg.fir_taps, half, window="hamming", fs=cfg.fs)
    m = (cfg.fir_taps - 1) / 2.0
    n = np.arange(cfg.fir_taps)
    return proto * np.exp(2j * math.pi * cfg.fc * (n - m) / cfg.fs)


def breath_sos(cfg: SonarConfig, fs: float = 10.0) -> np.ndarray:
    lo, hi = cfg.breath_band_hz
    return signal.butter(cfg.breath_filter_order, [lo, hi], btype="bandpass", fs=fs, output="sos")


def export_params(cfg: SonarConfig, path: Path | None = None) -> dict:
    """write every constant the phone needs, including filter taps, to json."""
    fir = bandpass_fir(cfg)
    payload = {
        "schema": 1,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()},
        "derived": {
            "n_chirp": cfg.n_chirp,
            "range_bin_m": cfg.range_bin_m,
            "wavelength_m": cfg.wavelength_m,
            "k_min": cfg.k_min,
            "k_max": cfg.k_max,
            "sweep_rate": cfg.sweep_rate,
        },
        "fir_real": fir.real.tolist(),
        "fir_imag": fir.imag.tolist(),
        "taper": taper(cfg).tolist(),
        "breath_sos_10hz": breath_sos(cfg).tolist(),
    }
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1) + "\n")
    return payload
