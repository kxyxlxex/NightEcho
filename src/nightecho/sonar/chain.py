"""Shared sonar chain from the range-time map onward (proposal steps 5-9).

Input: complex range profiles at 100 frames per second (from the phone front
end or from the simulator). Output: a 10 hz breathing waveform, a 10 hz
motion stream, motion bursts with their range profile, the locked sleeper
bin, the partner bin, bed exits and returns.

Two refinements to the proposal's wording, both checked in the simulator
sanity test (step 2.7):

* step 5/7: the proposal subtracts a 10 s moving average and takes the phase
  of what is left. That average contains the breathing arc's own mean, which
  compresses shallow breaths to almost the same apparent depth as normal ones
  and would hide the 50% drops the breathing-pause gate needs. The chain still
  uses the moving average for lock energy, but for the locked bin it estimates
  the still-object vector as the centre of the circle the echo traces (least
  squares over the last 30 s) and takes the phase around that centre. If the
  circle is ill-conditioned it reuses the last good centre, then falls back
  to the moving-average residual.
* step 8: change energy (squared frame-to-frame change) is divided by each
  bin's own 5-minute median before summing, so the bins holding a breathing
  chest or pure noise do not set the threshold.

Everything is causal and streaming so the kotlin port in
``app/src/main/java/org/nightecho/app/sonar/Chain.kt`` can match it exactly.
Decisions happen on fixed frame boundaries (every 10 frames for 10 hz
samples, every 100 frames for 1 hz decisions), never on block boundaries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from .params import ADULT, SonarConfig, breath_sos

IN_BED = 0
OUT_OF_BED = 1
CIRCLE_WINDOW_S = 30
CIRCLE_MAX_RATIO = 25.0
CIRCLE_HOLD_S = 180


@dataclass
class Burst:
    start_s: float
    end_s: float
    peak: float
    peak_rel: float
    energy: float
    baseline_median: float
    baseline_mad: float
    lock_bin: int
    partner_bin: int
    centroid_bin: float
    frac_chest: float
    frac_sleeper: float
    frac_partner: float
    profile: np.ndarray = field(repr=False)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in BURST_COLUMNS if k != "duration_s"}
        d["duration_s"] = self.duration_s
        return d


BURST_COLUMNS = ["start_s", "end_s", "duration_s", "peak", "peak_rel", "energy", "baseline_median",
                 "baseline_mad", "lock_bin", "partner_bin", "centroid_bin", "frac_chest",
                 "frac_sleeper", "frac_partner"]


@dataclass
class BedExit:
    alert_s: float
    motion_end_s: float
    presence: float
    threshold: float
    lock_bin: int


@dataclass
class ChainOutput:
    breath_mm: np.ndarray
    motion: np.ndarray
    quality: np.ndarray
    lock_bin: np.ndarray
    partner_bin: np.ndarray
    presence: np.ndarray
    noise: np.ndarray
    state: np.ndarray
    circle_ok: np.ndarray
    bursts: list[Burst]
    exits: list[BedExit]
    returns: list[float]
    motion_thresholds: list[tuple[float, float, float]]

    def burst_table(self):
        import pandas as pd
        return pd.DataFrame([b.as_dict() for b in self.bursts], columns=BURST_COLUMNS)


def circle_center(sums: np.ndarray, max_ratio: float = CIRCLE_MAX_RATIO):
    """kasa least-squares circle fit from running sums.

    sums = [n, sx, sy, sxx, syy, sxy, sxr, syr, sr] with r = x^2 + y^2.
    returns (cx, cy, ok). ok is false when the arc is too flat or too short.
    """
    n, sx, sy, sxx, syy, sxy, sxr, syr, sr = sums
    if n < 10:
        return 0.0, 0.0, False
    mx, my = sx / n, sy / n
    # centred second moments keep the solve well conditioned
    cxx = sxx / n - mx * mx
    cyy = syy / n - my * my
    cxy = sxy / n - mx * my
    mr = sr / n
    cxr = sxr / n - mx * mr
    cyr = syr / n - my * mr
    det = cxx * cyy - cxy * cxy
    spread2 = cxx + cyy
    if spread2 <= 0 or det <= 1e-12 * spread2 * spread2:
        return 0.0, 0.0, False
    # solve [cxx cxy; cxy cyy] [2cx; 2cy] = [cxr; cyr]
    ux = (cxr * cyy - cyr * cxy) / det
    uy = (cyr * cxx - cxr * cxy) / det
    cx, cy = 0.5 * ux, 0.5 * uy
    r2 = (mx - cx) ** 2 + (my - cy) ** 2 + spread2
    if r2 > max_ratio * max_ratio * spread2:
        return cx, cy, False
    return cx, cy, True


class SonarChain:
    """streaming implementation of chain steps 5-9."""

    def __init__(self, cfg: SonarConfig = ADULT, leg_zone_m: float = 0.8):
        self.cfg = cfg
        self.k0 = cfg.k_min
        self.k1 = cfg.k_max
        if self.k1 >= cfg.n_bins:
            raise ValueError("n_bins must extend past the range window")
        self.nb = self.k1 - self.k0 + 1
        self.fps = cfg.frames_per_second
        self.dec = cfg.frames_per_10hz
        self.per = self.fps // self.dec
        self.win = int(round(cfg.clutter_window_s * cfg.frame_rate))
        self.leg_bins = int(math.ceil(leg_zone_m / cfg.range_bin_m))
        self.zone = cfg.zone_halfwidth_bins
        self.sos = breath_sos(cfg)
        nsec = self.sos.shape[0]
        self._zi_lock_re = np.zeros((nsec, 2, self.nb))
        self._zi_lock_im = np.zeros((nsec, 2, self.nb))
        self._zi_breath = np.zeros((nsec, 2))
        self._hist = np.zeros((0, self.nb), dtype=np.complex128)
        self._prev_frame: np.ndarray | None = None
        self._pending = np.zeros((0, cfg.n_bins), dtype=np.complex128)
        self.frames = 0
        self.second = 0
        self._lock_energy = np.zeros((cfg.lock_window_s, self.nb))
        self._pres_s1 = np.zeros((cfg.presence_window_s, self.nb), dtype=np.complex128)
        self._pres_s2 = np.zeros((cfg.presence_window_s, self.nb))
        self._circ = np.zeros((CIRCLE_WINDOW_S, 9, self.nb))
        self._circ_last: tuple[int, float, float, int] | None = None  # bin, cx, cy, second
        nhist = cfg.motion_baseline_s * 10
        self._dhist = np.full((nhist, self.nb), np.nan)
        self._dcount = 0
        self._bin_base: np.ndarray | None = None
        self.med: float | None = None
        self.mad: float | None = None
        self.lock: int | None = None
        self.partner = -1
        self._challenger = -1
        self._challenger_s = 0
        self._lock_changed_s = 0
        self._prev_ang: float | None = None
        self._unwrapped = 0.0
        self._active = False
        self._b_start = 0
        self._b_last = 0
        self._b_peak = 0.0
        self._b_energy = 0.0
        self._b_profile = np.zeros(self.nb)
        self._b_lock = -1
        self._b_partner = -1
        self._last_burst_end = -1e9
        self.state = IN_BED
        self._large_end: float | None = None
        self._occ_log: float | None = None
        self._exit_lock = -1
        self._exit_partner = -1
        self._exit_occ = 0.0
        self._return_run = 0
        self._return_start = 0.0
        self._out: dict[str, list] = {k: [] for k in (
            "breath", "motion", "quality", "lock", "partner", "presence", "noise", "state", "circle")}
        self.bursts: list[Burst] = []
        self.exits: list[BedExit] = []
        self.returns: list[float] = []
        self.thresholds: list[tuple[float, float, float]] = []

    # ------------------------------------------------------------ zones
    def _partner_zone(self, partner: int) -> np.ndarray:
        idx = np.arange(self.nb)
        if partner < 0:
            return np.zeros(self.nb, dtype=bool)
        return np.abs(idx - partner) <= self.zone

    def _sleeper_zone(self, lock: int, partner: int) -> np.ndarray:
        idx = np.arange(self.nb)
        z = (idx >= lock - self.zone) & (idx <= lock + self.leg_bins)
        return z & ~self._partner_zone(partner)

    def _chest_zone(self, lock: int) -> np.ndarray:
        return np.abs(np.arange(self.nb) - lock) <= self.zone

    # ------------------------------------------------------------ public
    def process(self, frames: np.ndarray) -> None:
        frames = np.asarray(frames, dtype=np.complex128)
        if frames.ndim != 2 or frames.shape[1] < self.cfg.n_bins:
            raise ValueError("frames must be (n, n_bins) complex range profiles")
        frames = frames[:, : self.cfg.n_bins]
        buf = np.concatenate([self._pending, frames]) if len(self._pending) else frames
        whole = (len(buf) // self.fps) * self.fps
        if whole:
            self._process_seconds(buf[:whole])
        self._pending = buf[whole:]

    def finish(self) -> ChainOutput:
        if self._active:
            self._close_burst()
        o = self._out

        def cat(key, dt):
            return np.concatenate(o[key]).astype(dt) if o[key] else np.zeros(0, dt)

        return ChainOutput(
            breath_mm=cat("breath", np.float64), motion=cat("motion", np.float64),
            quality=cat("quality", bool), lock_bin=cat("lock", np.int32),
            partner_bin=cat("partner", np.int32), presence=cat("presence", np.float64),
            noise=cat("noise", np.float64), state=cat("state", np.int8), circle_ok=cat("circle", bool),
            bursts=self.bursts, exits=self.exits, returns=self.returns, motion_thresholds=self.thresholds,
        )

    # ------------------------------------------------------------ vectorised part
    def _process_seconds(self, x: np.ndarray) -> None:
        xr = x[:, self.k0: self.k1 + 1]
        n = len(xr)
        # step 5: each bin's trailing 10 s moving average
        ext = np.concatenate([self._hist, xr])
        h = len(self._hist)
        cs = np.vstack([np.zeros((1, self.nb), dtype=np.complex128), np.cumsum(ext, axis=0)])
        i = np.arange(h, h + n)
        lo = np.maximum(0, i + 1 - self.win)
        resid = xr - (cs[i + 1] - cs[lo]) / (i + 1 - lo)[:, None]
        self._hist = ext[-(self.win - 1):] if self.win > 1 else ext[:0]
        # step 8: frame-to-frame change energy
        prev = self._prev_frame if self._prev_frame is not None else xr[0]
        dx = np.diff(np.vstack([prev[None, :], xr]), axis=0)
        self._prev_frame = xr[-1].copy()
        de = dx.real ** 2 + dx.imag ** 2
        m = n // self.dec
        resid10 = resid.reshape(m, self.dec, self.nb).mean(axis=1)
        de10 = de.reshape(m, self.dec, self.nb).mean(axis=1)
        # step 6 support: breathing-band energy per bin on the moving-average residual
        yr, self._zi_lock_re = signal.sosfilt(self.sos, resid10.real, axis=0, zi=self._zi_lock_re)
        yi, self._zi_lock_im = signal.sosfilt(self.sos, resid10.imag, axis=0, zi=self._zi_lock_im)
        e10 = yr * yr + yi * yi
        secs = n // self.fps
        e_sec = e10.reshape(secs, self.per, self.nb).sum(axis=1)
        x3 = xr.reshape(secs, self.fps, self.nb)
        r3 = resid.reshape(secs, self.fps, self.nb)
        px, py = x3.real, x3.imag
        pr = px * px + py * py
        circ = np.stack([np.full((secs, self.nb), float(self.fps)), px.sum(1), py.sum(1), (px * px).sum(1),
                         (py * py).sum(1), (px * py).sum(1), (px * pr).sum(1), (py * pr).sum(1), pr.sum(1)], axis=1)
        s1 = x3.sum(axis=1)
        s2 = pr.sum(axis=1)
        for j in range(secs):
            sl = slice(j * self.per, (j + 1) * self.per)
            self._one_second(x3[j], r3[j], de10[sl], e_sec[j], s1[j], s2[j], circ[j])
        self.frames += n

    # ------------------------------------------------------------ per second
    def _one_second(self, xs, rs, de10, e_sec, s1, s2, circ) -> None:
        cfg = self.cfg
        s = self.second
        t_end = float(s + 1)
        # ---- step 7: breathing from the locked bin, phase around the circle centre
        lock = self.lock
        breath = np.full(self.per, np.nan)
        quality = np.zeros(self.per, dtype=bool)
        circle_ok = False
        if lock is not None and self.state == IN_BED:
            cx, cy, circle_ok = self._center(lock, s)
            z = xs[:, lock] - complex(cx, cy) if circle_ok else rs[:, lock]
            ang = np.angle(z)
            prev = ang[0] if self._prev_ang is None else self._prev_ang
            d = np.diff(np.concatenate([[prev], ang]))
            d = (d + math.pi) % (2 * math.pi) - math.pi
            cum = self._unwrapped + np.cumsum(d)
            self._prev_ang = float(ang[-1])
            self._unwrapped = float(cum[-1])
            ph10 = cum.reshape(self.per, self.dec).mean(axis=1)
            y, self._zi_breath = signal.sosfilt(self.sos, ph10, zi=self._zi_breath)
            breath = cfg.displacement_mm(y)
            quality[:] = (s - self._lock_changed_s) >= cfg.lock_settle_s
        # ---- step 8: normalised change energy and bursts
        if self._bin_base is not None:
            motion10 = (de10 / self._bin_base).sum(axis=1)
            for j in range(self.per):
                self._motion_sample(s * self.per + j, float(motion10[j]), de10[j] / self._bin_base)
        else:
            motion10 = np.full(self.per, np.nan)
        idx = (np.arange(self.per) + self._dcount) % len(self._dhist)
        self._dhist[idx] = de10
        self._dcount += self.per
        if (s + 1) % cfg.motion_update_s == 0 and (s + 1) >= cfg.motion_warmup_s:
            self._update_motion_baseline(t_end)
        # ---- presence over the trailing window
        slot = s % cfg.presence_window_s
        self._pres_s1[slot] = s1
        self._pres_s2[slot] = s2
        cnt = min(s + 1, cfg.presence_window_s) * self.fps
        mean = self._pres_s1.sum(axis=0) / cnt
        var = np.maximum(self._pres_s2.sum(axis=0) / cnt - (mean.real ** 2 + mean.imag ** 2), 0.0)
        noise = float(np.median(var))
        presence = float(var[self._chest_zone(self.lock)].max()) if self.lock is not None else float("nan")
        self._bed_exit_step(t_end, var, presence, noise)
        # ---- circle-fit sums for the next second
        self._circ[s % CIRCLE_WINDOW_S] = circ
        # ---- step 6: lock over the trailing 30 s
        self._lock_energy[s % cfg.lock_window_s] = e_sec
        if (s + 1) >= cfg.lock_window_s and self.state == IN_BED:
            e30 = self._lock_energy.sum(axis=0)
            best = int(np.argmax(e30))
            if self.lock is None:
                self._set_lock(best, s + 1)
            elif best != self.lock:
                if best == self._challenger:
                    self._challenger_s += 1
                else:
                    self._challenger, self._challenger_s = best, 1
                if self._challenger_s >= cfg.lock_switch_s:
                    self._set_lock(best, s + 1)
            else:
                self._challenger, self._challenger_s = -1, 0
            self.partner = self._partner_from(e30)
        o = self._out
        o["breath"].append(breath)
        o["motion"].append(np.asarray(motion10, dtype=np.float64))
        o["quality"].append(quality)
        o["lock"].append(np.array([-1 if self.lock is None else self.lock + self.k0]))
        o["partner"].append(np.array([-1 if self.partner < 0 else self.partner + self.k0]))
        o["presence"].append(np.array([presence]))
        o["noise"].append(np.array([noise]))
        o["state"].append(np.array([self.state]))
        o["circle"].append(np.array([circle_ok]))
        self.second += 1

    def _center(self, b: int, s: int):
        have = min(s, CIRCLE_WINDOW_S)
        if have >= 10:
            sums = self._circ[:, :, b].sum(axis=0) if have == CIRCLE_WINDOW_S else \
                self._circ[[(s - 1 - i) % CIRCLE_WINDOW_S for i in range(have)], :, b].sum(axis=0)
            cx, cy, ok = circle_center(sums)
            if ok:
                self._circ_last = (b, cx, cy, s)
                return cx, cy, True
        last = self._circ_last
        if last is not None and last[0] == b and s - last[3] <= CIRCLE_HOLD_S:
            return last[1], last[2], True
        return 0.0, 0.0, False

    def _set_lock(self, b: int, s: int) -> None:
        self.lock = b
        self._challenger, self._challenger_s = -1, 0
        self._lock_changed_s = s

    def _partner_from(self, e30: np.ndarray) -> int:
        cfg = self.cfg
        if self.lock is None:
            return -1
        far = np.abs(np.arange(self.nb) - self.lock) >= cfg.partner_min_sep_bins
        if not far.any():
            return -1
        p = int(np.argmax(np.where(far, e30, -np.inf)))
        return p if e30[p] >= cfg.partner_min_ratio * e30[self.lock] else -1

    # ------------------------------------------------------------ motion
    def _update_motion_baseline(self, t_end: float) -> None:
        hist = self._dhist[~np.isnan(self._dhist[:, 0])]
        base = np.median(hist, axis=0)
        base = np.maximum(base, 1e-30)
        self._bin_base = base
        m = (hist / base).sum(axis=1)
        med = float(np.median(m))
        mad = float(np.median(np.abs(m - med)))
        self.med, self.mad = med, max(mad, 1e-12)
        self.thresholds.append((t_end, self.med, self.mad))

    def _motion_sample(self, m: int, value: float, prof: np.ndarray) -> None:
        cfg = self.cfg
        thr = self.med + cfg.motion_mad_k * self.mad
        if value > thr:
            if not self._active:
                self._active = True
                self._b_start = m
                self._b_peak = 0.0
                self._b_energy = 0.0
                self._b_profile = np.zeros(self.nb)
                self._b_lock = -1 if self.lock is None else self.lock
                self._b_partner = self.partner
            self._b_last = m
            self._b_peak = max(self._b_peak, value)
            self._b_energy += (value - self.med) * 0.1
            self._b_profile = self._b_profile + prof
        elif self._active and m - self._b_last >= int(round(cfg.motion_gap_s * 10)):
            self._close_burst()

    def _close_burst(self) -> None:
        cfg = self.cfg
        self._active = False
        start_s = self._b_start / 10.0
        end_s = (self._b_last + 1) / 10.0
        if end_s - start_s < cfg.motion_min_s - 1e-9:
            return
        prof = self._b_profile
        tot = float(prof.sum()) or 1e-12
        lock, partner = self._b_lock, self._b_partner
        if lock >= 0:
            chest = float(prof[self._chest_zone(lock)].sum()) / tot
            sleeper = float(prof[self._sleeper_zone(lock, partner)].sum()) / tot
        else:
            chest = sleeper = float("nan")
        pz = float(prof[self._partner_zone(partner)].sum()) / tot if partner >= 0 else 0.0
        centroid = float((prof * np.arange(self.nb)).sum() / tot) + self.k0
        b = Burst(start_s=start_s, end_s=end_s, peak=self._b_peak,
                  peak_rel=(self._b_peak - self.med) / self.mad, energy=self._b_energy,
                  baseline_median=self.med, baseline_mad=self.mad,
                  lock_bin=(lock + self.k0) if lock >= 0 else -1,
                  partner_bin=(partner + self.k0) if partner >= 0 else -1,
                  centroid_bin=centroid, frac_chest=chest, frac_sleeper=sleeper, frac_partner=pz,
                  profile=prof.copy())
        self.bursts.append(b)
        self._last_burst_end = end_s
        if b.duration_s >= cfg.large_motion_min_s - 1e-9 and b.peak_rel >= cfg.large_motion_mad_k:
            self._large_end = end_s

    # ------------------------------------------------------------ step 9: bed exit
    def _bed_exit_step(self, t: float, var: np.ndarray, presence: float, noise: float) -> None:
        cfg = self.cfg
        if self.lock is None:
            return
        if self.state == IN_BED:
            quiet = (not self._active) and (t - cfg.presence_window_s >= self._last_burst_end)
            occ = math.exp(self._occ_log) if self._occ_log is not None else 0.0
            thr = max(cfg.empty_noise_k * noise, cfg.empty_occupied_frac * occ)
            if quiet and self._large_end is None and presence >= cfg.exit_arm_k * noise:
                alpha = 1.0 - math.exp(-1.0 / cfg.occupied_tau_s)
                lp = math.log(max(presence, 1e-300))
                self._occ_log = lp if self._occ_log is None else self._occ_log + alpha * (lp - self._occ_log)
            armed = occ >= cfg.exit_arm_k * noise
            if self._large_end is not None and not armed:
                self._large_end = None
            if self._large_end is not None:
                if t - self._large_end > cfg.bed_exit_search_s:
                    self._large_end = None
                elif quiet and t - cfg.bed_exit_empty_s >= self._large_end and presence < thr:
                    self.exits.append(BedExit(t, self._large_end, presence, thr, self.lock + self.k0))
                    self.state = OUT_OF_BED
                    self._exit_lock, self._exit_partner, self._exit_occ = self.lock, self.partner, occ
                    self._large_end = None
                    self._return_run = 0
                    self._challenger, self._challenger_s = -1, 0
        else:
            bed = np.abs(np.arange(self.nb) - self._exit_lock) <= self.zone + 1
            bed &= ~self._partner_zone(self._exit_partner)
            cand = np.where(bed, var, -np.inf)
            best = int(np.argmax(cand))
            thr = max(cfg.empty_noise_k * noise, cfg.return_occupied_frac * self._exit_occ)
            if np.isfinite(cand[best]) and cand[best] >= thr:
                if self._return_run == 0:
                    self._return_start = t - 1.0
                self._return_run += 1
                if self._return_run >= cfg.return_hold_s:
                    self.returns.append(self._return_start)
                    self.state = IN_BED
                    self._set_lock(best, int(t))
                    self._return_run = 0
            else:
                self._return_run = 0


def run_chain(frames: np.ndarray, cfg: SonarConfig = ADULT, block: int = 6000) -> ChainOutput:
    chain = SonarChain(cfg)
    for i in range(0, len(frames), block):
        chain.process(frames[i: i + block])
    return chain.finish()
