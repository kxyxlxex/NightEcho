"""Simulated scripted bedroom trials (development stand-in for step 9.5).

A session has quiet lying, acted dream-enactment movements near the chest
(punching, kicking) and bed exits: sit up, stand, walk away, stay out, come
back and lie down. Ground-truth times let us check objective O5 (bed-exit
recall > 95%, median alert < 10 s) before real trials. The real trials use
``nightecho.validation.stage3`` with video annotations instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..sonar.chain import SonarChain
from ..sonar.params import ADULT, SonarConfig
from ..validation.stage3 import stage3_analysis
from .psg2sonar import KERNEL_HALF

FPS = 100


@dataclass
class Session:
    chest: np.ndarray
    chest_amp: np.ndarray
    arm: np.ndarray
    arm_amp: np.ndarray
    partner: np.ndarray | None
    exits: list = field(default_factory=list)
    enactments: list = field(default_factory=list)
    quiet_hours: float = 0.0
    quiet_windows: list = field(default_factory=list)


def make_session(seed: int, partner: bool = False, n_exits: int = 20, n_moves: int = 20,
                 chest_range_m: float | None = None) -> Session:
    rng = np.random.default_rng(seed)
    r0 = chest_range_m if chest_range_m is not None else rng.uniform(0.4, 1.1)
    plan = ["exit"] * n_exits + ["move"] * n_moves
    rng.shuffle(plan)
    segs = []
    t = 90.0  # warm-up so the chain locks and learns the motion baseline
    for kind in plan:
        quiet = rng.uniform(40, 90)
        t += quiet
        if kind == "exit":
            out_s = rng.uniform(20, 60)
            segs.append(("exit", t, out_s))
            t += 4.0 + out_s + 4.0
        else:
            dur = rng.uniform(1.0, 3.0)
            segs.append(("move", t, dur))
            t += dur
    total = t + 90.0
    n = int(total * FPS)
    tt = np.arange(n) / FPS
    rate = rng.uniform(12, 18) / 60.0
    depth = rng.uniform(4, 8) / 1000.0
    chest = r0 + 0.5 * depth * np.sin(2 * math.pi * rate * tt + 0.3 * np.sin(2 * math.pi * 0.01 * tt))
    amp = np.ones(n)
    arm = np.full(n, r0)
    arm_amp = np.zeros(n)
    s = Session(chest, amp, arm, arm_amp, None)
    for kind, t0, d in segs:
        a = int(t0 * FPS)
        if kind == "move":
            m = int(d * FPS)
            u = np.arange(m) / FPS
            v = rng.uniform(0.5, 2.0)
            cyc = int(rng.integers(2, 5))
            arm[a:a + m] = r0 + rng.uniform(-0.1, 0.1) + v * d / (2 * math.pi * cyc) * np.sin(2 * math.pi * cyc * u / d)
            arm_amp[a:a + m] = rng.uniform(0.3, 0.6)
            chest[a:a + m] += 0.004 * np.sin(2 * math.pi * u / d)
            s.enactments.append(t0)
        else:
            sit = int(2.5 * FPS)
            walk = int(1.5 * FPS)
            out = int(d * FPS)
            u = np.arange(sit) / FPS
            chest[a:a + sit] = r0 + 0.15 * np.sin(math.pi * u / 2.5) + 0.02 * np.sin(2 * math.pi * 3 * u)
            w0 = a + sit
            uw = np.arange(walk) / FPS
            chest[w0:w0 + walk] = r0 + 0.15 + 1.2 * uw
            amp[w0:w0 + walk] = np.linspace(1.0, 0.3, walk)
            amp[w0 + walk: w0 + walk + out] = 0.0
            back = w0 + walk + out
            ub = np.arange(int(4 * FPS)) / FPS
            chest[back: back + len(ub)] = r0 + 0.02 + 0.3 * np.exp(-2.0 * ub) * np.cos(2 * math.pi * 1.5 * ub)
            amp[back: back + len(ub)] = np.linspace(0.3, 1.0, len(ub))
            s.exits.append(t0 + 2.5)
    if partner:
        s.partner = r0 + rng.uniform(0.3, 0.6) + 0.5 * rng.uniform(3, 7) / 1000 * np.sin(2 * math.pi * rng.uniform(0.2, 0.3) * tt)
    # quiet lying: everything after warm-up that is not within a scripted activity (plus 10 s settling)
    busy = [(t0 - 2.0, t0 + d + (8.0 if k == "exit" else 0.0) + 10.0) for k, t0, d in segs]
    edge = 90.0
    for a, b in busy:
        if a > edge:
            s.quiet_windows.append((edge, a))
        edge = max(edge, b)
    if total - 90.0 > edge:
        s.quiet_windows.append((edge, total - 90.0))
    s.quiet_hours = sum(b - a for a, b in s.quiet_windows) / 3600.0
    return s


def _add(x, r, amp, cfg):
    pos = np.mod(r, cfg.unambiguous_range_m) / cfg.range_bin_m
    a = amp / np.maximum(r, 0.05) ** 2
    ph = a * np.exp(1j * cfg.phase_for_displacement(r))
    base = np.round(pos).astype(np.int64)
    rows = np.arange(len(r))
    for j in range(-KERNEL_HALF, KERNEL_HALF + 1):
        k = base + j
        ok = (k >= 0) & (k < cfg.n_bins) & (a > 0)
        x[rows[ok], k[ok]] += ph[ok] * np.sinc(k[ok] - pos[ok])


def run_session(s: Session, cfg: SonarConfig = ADULT, snr_db: float = 25.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    chain = SonarChain(cfg)
    clutter = np.zeros(cfg.n_bins, complex)
    for pos, a in [(1.2, 8.0)] + [(rng.uniform(3, cfg.n_bins - 2), rng.uniform(0.1, 0.8)) for _ in range(4)]:
        clutter += a * np.sinc(np.arange(cfg.n_bins) - pos) * np.exp(1j * rng.uniform(0, 2 * math.pi))
    sigma = 10 ** (-snr_db / 20)
    n = len(s.chest)
    for n0 in range(0, n, 6000):
        n1 = min(n, n0 + 6000)
        x = np.zeros((n1 - n0, cfg.n_bins), complex)
        _add(x, s.chest[n0:n1], s.chest_amp[n0:n1], cfg)
        _add(x, s.arm[n0:n1], s.arm_amp[n0:n1], cfg)
        if s.partner is not None:
            _add(x, s.partner[n0:n1], np.full(n1 - n0, 0.8), cfg)
        x += clutter
        x += sigma / math.sqrt(2) * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))
        chain.process(x)
    return chain.finish()


def evaluate(seed: int = 0, partner: bool = False, **kw) -> dict:
    s = make_session(seed, partner, **kw)
    out = run_session(s, seed=seed)
    video = pd.DataFrame([{"kind": "exit", "time_s": t} for t in s.exits] +
                         [{"kind": "enactment", "time_s": t} for t in s.enactments])
    app = pd.DataFrame([{"kind": "bed_exit", "time_s": e.alert_s} for e in out.exits] +
                       [{"kind": "event", "time_s": b.start_s} for b in out.bursts])
    res = stage3_analysis(video, app, s.quiet_hours, quiet_windows=s.quiet_windows)
    res["partner"] = partner
    res["returns_detected"] = len(out.returns)
    return res
