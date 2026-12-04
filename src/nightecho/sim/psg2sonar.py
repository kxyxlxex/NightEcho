"""PSG-to-sonar simulator (phase 2, steps 2.1-2.6 and 2.8).

Builds the range-time map directly at 100 frames per second (step 2.4)::

    X[n, k] = sum_i a_i K(k - R_i(n) / dR) exp(j 4 pi R_i(n) / lambda) + C[k] + eps[n, k]

with reflectors for the sleeper's chest (from the chest belt), the
sleeper's legs (from tibialis limb movements), an optional bed partner
(borrowed from a donor night), an occasional pet, static clutter and
complex gaussian noise. The map is generated in chunks and fed straight
into the shared sonar chain, so a full night never sits in memory.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from ..datasets.night import EPOCH_S, FS, PsgNight
from ..sonar.chain import ChainOutput, SonarChain
from ..sonar.params import ADULT, SonarConfig
from .limb import detect_limb_movements

KERNEL_HALF = 3


def stable_seed(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16)


@dataclass
class SimParams:
    seed: int
    version: int
    chest_range_m: float
    depth_mm: float
    snr_db: float
    gain_tilt_db: float
    leg_offset_m: float
    leg_reflectivity: float
    partner: bool
    partner_offset_m: float
    partner_reflectivity: float
    partner_depth_mm: float
    partner_donor: str
    pet_rate_per_h: float


def sample_params(subject_id: str, version: int, donor_ids: list[str],
                  partner_prob: float = 0.5) -> SimParams:
    """step 2.5: randomise distance, partner, pet, noise and gain tilt per version."""
    seed = stable_seed(subject_id, version)
    rng = np.random.default_rng(seed)
    partner = bool(rng.random() < partner_prob) and len(donor_ids) > 0
    donor = str(donor_ids[int(rng.integers(len(donor_ids)))]) if partner else ""
    return SimParams(
        seed=seed, version=version,
        chest_range_m=float(rng.uniform(0.3, 1.5)),
        depth_mm=float(rng.uniform(3.0, 10.0)),
        snr_db=float(rng.uniform(15.0, 35.0)),
        gain_tilt_db=float(rng.uniform(-6.0, 6.0)),
        leg_offset_m=float(rng.uniform(0.3, 0.8)),
        leg_reflectivity=float(rng.uniform(0.3, 0.6)),
        partner=partner,
        partner_offset_m=float(rng.uniform(0.3, 0.8)),
        partner_reflectivity=float(rng.uniform(0.6, 1.0)),
        partner_depth_mm=float(rng.uniform(3.0, 10.0)),
        partner_donor=donor,
        pet_rate_per_h=float(rng.uniform(0.0, 2.0)),
    )


def chest_displacement_mm(thorax: np.ndarray, depth_mm: float, fs: float = FS) -> np.ndarray:
    """step 2.1: z-score the belt and scale it to a peak-to-peak depth in mm.

    a slow 0.05 hz high-pass removes belt drift first. for a sinusoid,
    peak-to-peak is 2 * sqrt(2) standard deviations. stretches where the
    sleep-lab belt is missing (clipped) are filled with breathing at the night's
    typical rate: the person is still in bed, and a flat chest would look like an
    empty bed to the sonar. those epochs are excluded from labels and the index.
    """
    x = np.asarray(thorax, dtype=np.float64).copy()
    bad = ~np.isfinite(x)
    good = ~bad
    x[bad] = np.median(x[good]) if good.any() else 0.0
    sos = signal.butter(2, 0.05, btype="highpass", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, x)
    mu = x[good].mean() if good.any() else 0.0
    sd = x[good].std() if good.any() else 1.0
    z = np.clip((x - mu) / (sd or 1.0), -6.0, 6.0)
    if bad.any():
        rate = typical_rate_hz(z[good], fs) if good.sum() > 60 * fs else 0.25
        t = np.arange(len(z)) / fs
        z[bad] = math.sqrt(2.0) * np.sin(2.0 * math.pi * rate * t[bad])
    return z * depth_mm / (2.0 * math.sqrt(2.0))


def typical_rate_hz(z: np.ndarray, fs: float = FS) -> float:
    f, pxx = signal.welch(z, fs, nperseg=int(min(len(z), 120 * fs)))
    band = (f >= 0.1) & (f <= 0.7)
    return float(f[band][np.argmax(pxx[band])]) if band.any() else 0.25


def unusable_belt_epochs(thorax: np.ndarray, n_epochs: int, fs: float = FS, flat_frac: float = 0.1) -> np.ndarray:
    """epochs where the sleep-lab belt is missing (clipped, nan) or flat (std under 10% of
    the night's median epoch std, a detached or dropped-out belt). label-free."""
    n = int(EPOCH_S * fs)
    x = np.asarray(thorax[: n_epochs * n], dtype=float).reshape(n_epochs, n)
    missing = np.isnan(x).any(axis=1)
    sd = np.nanstd(np.where(np.isnan(x), np.nan, x), axis=1)
    ok = ~missing & np.isfinite(sd)
    if ok.any():
        missing |= sd < flat_frac * np.median(sd[ok])
    return missing


def _upsample(x10: np.ndarray, factor: int) -> np.ndarray:
    return signal.resample_poly(x10, factor, 1, padtype="line")


def _lm_motion(events: pd.DataFrame, n_frames: int, fps: int, rng) -> tuple[np.ndarray, np.ndarray, list]:
    """step 2.3: each limb movement becomes a moving reflector, plus a small chest disturbance.

    the leg oscillates for 1-3 cycles with amplitude a/2 = v d / (2 pi cycles),
    which makes its peak speed equal to the drawn speed v (0.2-1 m/s).
    """
    leg = np.zeros(n_frames)
    chest = np.zeros(n_frames)
    injected = []
    for start, end in zip(events["start_s"], events["end_s"]):
        a, b = int(start * fps), int(end * fps)
        if b <= a or a < 0 or b > n_frames:
            continue
        d = (b - a) / fps
        v = rng.uniform(0.2, 1.0)
        cycles = int(rng.integers(1, 4))
        amp = min(v * d / (math.pi * cycles), 0.4)
        tt = np.arange(b - a) / fps
        # the leg swings both ways around its rest position; peak speed is v
        leg[a:b] += 0.5 * amp * np.sin(2.0 * math.pi * cycles * tt / d)
        c_amp = rng.uniform(1.0, 3.0) / 1000.0 * rng.choice([-1.0, 1.0])
        chest[a:b] += 0.5 * c_amp * (1.0 - np.cos(2.0 * math.pi * tt / d))
        injected.append((float(start), float(end), float(v), float(amp)))
    return leg, chest, injected


@dataclass
class SimTruth:
    chest_mm: np.ndarray
    lm_events: list
    partner_lm_events: list = field(default_factory=list)
    pet_events: list = field(default_factory=list)


class RangeMapSimulator:
    def __init__(self, night: PsgNight, params: SimParams, cfg: SonarConfig = ADULT,
                 donor: PsgNight | None = None):
        if night.thorax is None:
            raise ValueError(f"{night.record_id}: no chest belt, cannot simulate breathing")
        self.night, self.p, self.cfg = night, params, cfg
        rng = np.random.default_rng(params.seed)
        self.fps = cfg.frames_per_second
        up = int(round(self.fps / night.fs))
        n10 = night.n_samples
        self.n_frames = n10 * up
        belt = np.asarray(night.thorax[:n10], dtype=float).copy()
        self.missing = unusable_belt_epochs(belt, night.n_epochs, night.fs)
        belt[np.repeat(self.missing, int(EPOCH_S * night.fs))[:n10]] = np.nan
        chest_mm = chest_displacement_mm(belt, params.depth_mm, night.fs)
        lms = detect_limb_movements(night.tib_left, night.tib_right, night.fs)
        leg, chest_dist, injected = _lm_motion(lms, self.n_frames, self.fps, rng)
        self.r_chest = params.chest_range_m + _upsample(chest_mm / 1000.0, up)[: self.n_frames] + chest_dist
        self.r_leg = params.chest_range_m + params.leg_offset_m + leg
        self.truth = SimTruth(chest_mm=chest_mm, lm_events=injected)
        self.r_partner = self.r_partner_leg = None
        if params.partner:
            if donor is None or donor.thorax is None:
                raise ValueError("partner requested but donor night has no chest belt")
            shift = int(rng.integers(0, max(1, donor.n_samples)))
            d_th = np.roll(np.resize(donor.thorax[: donor.n_samples], n10), shift)
            d_mm = chest_displacement_mm(d_th, params.partner_depth_mm, donor.fs)
            dl = None if donor.tib_left is None else np.roll(np.resize(donor.tib_left[: donor.n_samples], n10), shift)
            dr = None if donor.tib_right is None else np.roll(np.resize(donor.tib_right[: donor.n_samples], n10), shift)
            p_lms = detect_limb_movements(dl, dr, donor.fs)
            p_leg, p_chest, p_inj = _lm_motion(p_lms, self.n_frames, self.fps, rng)
            base = params.chest_range_m + params.partner_offset_m
            self.r_partner = base + _upsample(d_mm / 1000.0, up)[: self.n_frames] + p_chest
            self.r_partner_leg = base + params.leg_offset_m + p_leg
            self.truth.partner_lm_events = p_inj
        # occasional pet movement (appears, wanders, leaves)
        self.pets = []
        hours = self.n_frames / self.fps / 3600.0
        for _ in range(rng.poisson(params.pet_rate_per_h * hours)):
            dur = rng.uniform(3.0, 20.0)
            start = rng.uniform(0, max(1.0, self.n_frames / self.fps - dur - 1))
            a, b = int(start * self.fps), int((start + dur) * self.fps)
            speed = rng.uniform(0.1, 0.5)
            vel = np.cumsum(rng.normal(0, 1, b - a))
            vel = speed * vel / (np.abs(vel).max() + 1e-9)
            r = np.clip(rng.uniform(0.2, 1.5) + np.cumsum(vel) / self.fps, 0.15, 2.5)
            self.pets.append((a, b, r, rng.uniform(0.15, 0.4)))
            self.truth.pet_events.append((float(start), float(start + dur)))
        # static clutter: direct path, furniture, walls
        k = cfg.n_bins
        clutter = np.zeros(k, dtype=np.complex128)
        refl = [(1.2, 8.0)] + [(rng.uniform(2, k - 2), math.exp(rng.normal(math.log(0.3), 0.8)))
                               for _ in range(int(rng.integers(3, 7)))]
        for pos, amp in refl:
            kk = np.arange(k)
            clutter += amp * np.sinc(kk - pos) * np.exp(1j * rng.uniform(0, 2 * math.pi))
        self.clutter = clutter
        self.gain = 10 ** (params.gain_tilt_db * (np.arange(k) / (k - 1) - 0.5) / 20.0)
        self.sigma = 10 ** (-params.snr_db / 20.0)
        self.noise_rng = np.random.default_rng(params.seed + 1)

    def _add(self, x: np.ndarray, r: np.ndarray, rho: float) -> None:
        cfg = self.cfg
        # a 10 ms chirp is unambiguous only to 1.715 m; farther echoes fold back
        pos = np.mod(r, cfg.unambiguous_range_m) / cfg.range_bin_m
        a = rho / np.maximum(r, 0.05) ** 2
        ph = np.exp(1j * cfg.phase_for_displacement(r)) * a
        base = np.round(pos).astype(np.int64)
        rows = np.arange(len(r))
        for j in range(-KERNEL_HALF, KERNEL_HALF + 1):
            k = base + j
            ok = (k >= 0) & (k < cfg.n_bins)
            if not ok.any():
                continue
            x[rows[ok], k[ok]] += ph[ok] * np.sinc(k[ok] - pos[ok])

    def chunk(self, n0: int, n1: int) -> np.ndarray:
        m = n1 - n0
        x = np.zeros((m, self.cfg.n_bins), dtype=np.complex128)
        self._add(x, self.r_chest[n0:n1], 1.0)
        self._add(x, self.r_leg[n0:n1], self.p.leg_reflectivity)
        if self.r_partner is not None:
            self._add(x, self.r_partner[n0:n1], self.p.partner_reflectivity)
            self._add(x, self.r_partner_leg[n0:n1], self.p.partner_reflectivity * self.p.leg_reflectivity)
        for a, b, r, rho in self.pets:
            lo, hi = max(a, n0), min(b, n1)
            if lo < hi:
                sub = np.zeros((hi - lo, self.cfg.n_bins), dtype=np.complex128)
                self._add(sub, r[lo - a: hi - a], rho)
                x[lo - n0: hi - n0] += sub
        x += self.clutter[None, :]
        x *= self.gain[None, :]
        x += self.sigma / math.sqrt(2) * (self.noise_rng.normal(size=x.shape) + 1j * self.noise_rng.normal(size=x.shape))
        return x

    def run(self, chunk_s: int = 60) -> ChainOutput:
        chain = SonarChain(self.cfg)
        step = chunk_s * self.fps
        for n0 in range(0, self.n_frames, step):
            chain.process(self.chunk(n0, min(self.n_frames, n0 + step)))
        return chain.finish()


@dataclass
class SimNight:
    """step 2.8: one simulated night with its inherited labels."""
    subject_id: str
    record_id: str
    dataset: str
    diagnosis: str
    version: int
    stages: np.ndarray
    breath_mm: np.ndarray
    motion: np.ndarray
    quality: np.ndarray
    lock_bin: np.ndarray
    partner_bin: np.ndarray
    presence: np.ndarray
    state: np.ndarray
    bursts: pd.DataFrame
    exits: pd.DataFrame
    params: dict
    truth_chest_mm: np.ndarray
    truth_lm: np.ndarray
    truth_partner_lm: np.ndarray
    truth_pets: np.ndarray
    start_clock_s: float = float("nan")
    age: float = float("nan")
    sex: str = ""
    vocal: pd.DataFrame | None = None
    missing: np.ndarray | None = None

    @property
    def key(self) -> str:
        return f"{self.subject_id}__v{self.version}"

    @property
    def n_epochs(self) -> int:
        return len(self.stages)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = {k: getattr(self, k) for k in ("subject_id", "record_id", "dataset", "diagnosis", "version",
                                              "start_clock_s", "age", "sex")}
        info["params"] = self.params
        arrays = dict(
            stages=self.stages.astype(np.int8), breath_mm=self.breath_mm.astype(np.float32),
            motion=self.motion.astype(np.float32), quality=self.quality, lock_bin=self.lock_bin.astype(np.int16),
            partner_bin=self.partner_bin.astype(np.int16), presence=self.presence.astype(np.float32),
            state=self.state.astype(np.int8), truth_chest_mm=self.truth_chest_mm.astype(np.float32),
            truth_lm=np.asarray(self.truth_lm, dtype=np.float64).reshape(-1, 4),
            truth_partner_lm=np.asarray(self.truth_partner_lm, dtype=np.float64).reshape(-1, 4),
            truth_pets=np.asarray(self.truth_pets, dtype=np.float64).reshape(-1, 2),
            info=np.frombuffer(json.dumps(info).encode(), dtype=np.uint8),
            missing=np.zeros(len(self.stages), bool) if self.missing is None else self.missing.astype(bool),
        )
        for name, df in (("bursts", self.bursts), ("exits", self.exits), ("vocal", self.vocal)):
            if df is not None:
                arrays[f"{name}__cols"] = np.frombuffer(json.dumps(list(df.columns)).encode(), dtype=np.uint8)
                arrays[f"{name}__data"] = df.to_numpy(dtype=np.float64) if len(df) else np.zeros((0, len(df.columns)))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "SimNight":
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(bytes(z["info"]).decode())

            def table(name):
                if f"{name}__cols" not in z.files:
                    return None
                cols = json.loads(bytes(z[f"{name}__cols"]).decode())
                return pd.DataFrame(z[f"{name}__data"], columns=cols)

            return cls(
                stages=z["stages"].astype(np.int8), breath_mm=z["breath_mm"].astype(np.float64),
                motion=z["motion"].astype(np.float64), quality=z["quality"].astype(bool),
                lock_bin=z["lock_bin"].astype(np.int32), partner_bin=z["partner_bin"].astype(np.int32),
                presence=z["presence"].astype(np.float64), state=z["state"].astype(np.int8),
                bursts=table("bursts"), exits=table("exits"), vocal=table("vocal"),
                truth_chest_mm=z["truth_chest_mm"].astype(np.float64), truth_lm=z["truth_lm"],
                truth_partner_lm=z["truth_partner_lm"], truth_pets=z["truth_pets"],
                missing=z["missing"].astype(bool) if "missing" in z.files else np.zeros(len(z["stages"]), bool), **info,
            )


def simulate(night: PsgNight, version: int, cfg: SonarConfig = ADULT,
             donors: dict[str, PsgNight] | None = None, partner_prob: float = 0.5) -> SimNight:
    """steps 2.5-2.6: one randomised version of one night, keeping its subject id."""
    donors = donors or {}
    donor_ids = sorted(k for k in donors if donors[k].subject_id != night.subject_id)
    params = sample_params(night.subject_id, version, donor_ids, partner_prob)
    donor = donors.get(params.partner_donor) if params.partner else None
    sim = RangeMapSimulator(night, params, cfg, donor)
    out = sim.run()
    exits = pd.DataFrame([asdict(e) for e in out.exits],
                         columns=["alert_s", "motion_end_s", "presence", "threshold", "lock_bin"])
    n10 = night.n_samples
    # epochs where the sleep-lab belt was clipped, absent or flat are treated as not recorded
    missing = sim.missing
    return SimNight(
        subject_id=night.subject_id, record_id=night.record_id, dataset=night.dataset,
        diagnosis=night.diagnosis, version=version, stages=night.stages.copy(),
        breath_mm=out.breath_mm[:n10], motion=out.motion[:n10], quality=out.quality[:n10],
        lock_bin=out.lock_bin, partner_bin=out.partner_bin, presence=out.presence, state=out.state,
        bursts=out.burst_table(), exits=exits, params=asdict(params),
        truth_chest_mm=sim.truth.chest_mm, truth_lm=sim.truth.lm_events,
        truth_partner_lm=sim.truth.partner_lm_events, truth_pets=sim.truth.pet_events,
        start_clock_s=night.start_clock_s, age=night.age, sex=night.sex, missing=missing,
    )


def epoch_slice(epoch: int, fs: float = FS) -> slice:
    n = int(EPOCH_S * fs)
    return slice(epoch * n, (epoch + 1) * n)
