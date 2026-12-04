"""Synthetic sleep-study nights for tests and dry runs.

These nights are generated from simple textbook patterns (sleep cycles of
about 90 minutes, steadier breathing in deep sleep, irregular breathing and
loss of atonia in rbd rem sleep, periodic leg movements, apnea arousals).
They exist so every stage of the pipeline can run end to end before real
data is approved. Results on synthetic nights are not evidence about RBD.
"""

from __future__ import annotations

import math

import numpy as np

from .night import EPOCH_S, FS, PsgNight

CAP_GROUPS = {"control": 16, "rbd": 22, "plm": 10, "sdb": 4, "nfle": 40, "insomnia": 9, "bruxism": 2}
PREFIX = {"control": "n", "rbd": "rbd", "plm": "plm", "sdb": "sdb", "nfle": "nfle",
          "insomnia": "ins", "bruxism": "brux", "narcolepsy": "narco"}
AGE = {"control": (25, 40), "rbd": (60, 80), "plm": (45, 70), "sdb": (60, 80), "nfle": (18, 40),
       "insomnia": (50, 70), "bruxism": (20, 35), "narcolepsy": (20, 50)}
LATENCY_MIN = {"insomnia": (30, 80), "narcolepsy": (1, 4)}
AWAKENINGS_PER_H = {"control": 1.0, "rbd": 2.0, "plm": 2.5, "sdb": 3.5, "nfle": 2.0, "insomnia": 4.0,
                    "bruxism": 1.5, "narcolepsy": 3.0}
# per stage (w, n1, n2, n3, rem): mean rate bpm, rate jitter sd, amplitude, amplitude cv
BREATH = np.array([
    [16.0, 2.5, 1.00, 0.30],
    [15.0, 1.5, 0.90, 0.20],
    [14.0, 0.8, 1.00, 0.12],
    [13.5, 0.5, 1.15, 0.08],
    [16.0, 2.5, 0.85, 0.30],
])
REST_UV = np.array([6.0, 5.0, 4.5, 4.0, 2.5])


def _ou(rng, n, tau_s, fs=FS):
    """unit-variance ornstein-uhlenbeck noise."""
    a = math.exp(-1.0 / (tau_s * fs))
    e = rng.normal(0.0, math.sqrt(1 - a * a), n)
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def _smooth(x, width):
    if width <= 1:
        return x
    k = np.ones(width) / width
    pad = np.concatenate([np.full(width, x[0]), x, np.full(width, x[-1])])
    return np.convolve(pad, k, mode="same")[width:-width]


def hypnogram(rng, n_epochs: int, diagnosis: str) -> np.ndarray:
    lat = rng.uniform(*LATENCY_MIN.get(diagnosis, (5, 25)))
    st: list[int] = [0] * int(lat * 2)
    cycle = 0
    while len(st) < n_epochs:
        clen = int(rng.uniform(80, 110) * 2)
        frac_rem = min(0.10 + 0.07 * cycle, 0.35)
        frac_n3 = max(0.35 - 0.12 * cycle, 0.0)
        n1 = int(rng.uniform(1, 5) * 2) if cycle == 0 else int(rng.uniform(0, 2) * 2)
        rem = int(clen * frac_rem)
        if diagnosis == "narcolepsy" and cycle == 0:
            rem, n1 = 20, 0
        n3 = int(clen * frac_n3)
        n2 = max(clen - n1 - rem - n3, 10)
        a = n2 // 2
        seq = [1] * n1 + [2] * a + [3] * n3 + [2] * (n2 - a) + [4] * rem
        if diagnosis == "narcolepsy" and cycle == 0:
            seq = [4] * rem + [2] * a + [3] * n3 + [2] * (n2 - a)
        st += seq
        cycle += 1
    st_arr = np.array(st[:n_epochs], dtype=np.int8)
    hours = n_epochs / 120.0
    sleep_start = int(lat * 2)
    for _ in range(rng.poisson(AWAKENINGS_PER_H[diagnosis] * hours)):
        i = int(rng.integers(sleep_start + 10, max(sleep_start + 11, n_epochs - 5)))
        length = int(rng.integers(1, 6))
        if diagnosis == "insomnia" and rng.random() < 0.3:
            length = int(rng.integers(10, 40))
        st_arr[i: i + length] = 0
        st_arr[i + length: i + length + 2] = np.where(st_arr[i + length: i + length + 2] > 0, 1, 0)
    tail = int(rng.uniform(0, 10) * 2)
    if tail:
        st_arr[-tail:] = 0
    return st_arr


def _bump(n, rng):
    t = np.linspace(0, 1, n)
    return 0.5 * (1 - np.cos(2 * math.pi * t)) * (1 + 0.2 * rng.normal(size=n)).clip(0.3)


def synthetic_night(subject_id: str, diagnosis: str, seed: int, hours: float | None = None,
                    dataset: str = "synthetic") -> PsgNight:
    rng = np.random.default_rng(seed)
    hours = hours if hours is not None else rng.uniform(7.0, 8.5)
    n_ep = int(hours * 120)
    stages = hypnogram(rng, n_ep, diagnosis)
    n = n_ep * EPOCH_S * int(FS)
    stage_s = np.repeat(stages, EPOCH_S * int(FS))
    p = BREATH[stage_s]
    smooth = int(30 * FS)
    rate = _smooth(p[:, 0], smooth) + rng.normal(0, 1.0)
    rate = rate + _ou(rng, n, 20.0) * _smooth(p[:, 1], smooth)
    amp = _smooth(p[:, 2], smooth) * np.exp(_ou(rng, n, 10.0) * _smooth(p[:, 3], smooth))
    rate = np.clip(rate, 6.0, 30.0)
    phase = 2 * math.pi * np.cumsum(rate / 60.0) / FS
    events: dict[str, list] = {"lm": [], "apnea": [], "enactment": [], "nfle": []}

    # sleep-disordered breathing: amplitude drops of >=50% for 10-40 s, then recovery breaths
    if diagnosis == "sdb":
        asleep = np.where(stages > 0)[0]
        for _ in range(int(rng.uniform(20, 40) * hours)):
            e = int(rng.choice(asleep))
            t0 = e * EPOCH_S + rng.uniform(0, 30)
            dur = rng.uniform(10, 40)
            a, b = int(t0 * FS), int((t0 + dur) * FS)
            if b + 80 >= n:
                continue
            depth = rng.uniform(0.15, 0.45)
            ramp = np.ones(b - a) * depth
            ramp[: int(2 * FS)] = np.linspace(1, depth, int(2 * FS))
            amp[a:b] *= ramp
            amp[b: b + 80] *= 1.8
            events["apnea"].append((t0, t0 + dur))
    thorax = amp * (np.sin(phase) + 0.25 * np.sin(2 * phase + 0.5))
    for _ in range(rng.poisson(2.0 * hours)):
        i = int(rng.integers(0, n - 60))
        thorax[i: i + 50] *= 2.5
    thorax += rng.normal(0, 0.03, n)

    # leg emg envelopes in microvolts
    rest = _smooth(REST_UV[stage_s], smooth)
    legs = [rest * np.exp(0.15 * _ou(rng, n, 2.0)) for _ in range(2)]
    if diagnosis == "rbd":
        rsw = (stages == 4) & (rng.random(n_ep) < 0.4)
        legs = [leg + np.repeat(rsw, EPOCH_S * int(FS)) * rng.uniform(3, 6) for leg in legs]

    def add_lm(t0, dur, amp_uv, side=None):
        a = int(t0 * FS)
        m = max(2, int(dur * FS))
        if a < 0 or a + m >= n:
            return
        side = side or rng.choice(["left", "right", "both"], p=[0.4, 0.4, 0.2])
        shape = _bump(m, rng) * amp_uv
        if side in ("left", "both"):
            legs[0][a: a + m] += shape
        if side in ("right", "both"):
            legs[1][a: a + m] += shape * (rng.uniform(0.6, 1.0) if side == "both" else 1.0)
        thorax[a: a + m] += _bump(m, rng) * rng.uniform(0.5, 3.0) * rng.choice([-1, 1]) * (amp_uv / 40)
        events["lm"].append((t0, t0 + dur, str(side)))

    def epochs_of(code):
        return np.where(stages == code)[0]

    # sporadic movements for everyone, more in wake and light sleep
    for code, rate_h in ((0, 12), (1, 6), (2, 2), (3, 0.5), (4, 1)):
        idx = epochs_of(code)
        for _ in range(rng.poisson(rate_h * len(idx) / 120.0)):
            e = int(rng.choice(idx))
            add_lm(e * EPOCH_S + rng.uniform(0, 28), rng.uniform(0.5, 3.0), rng.uniform(12, 45))
    if diagnosis == "plm":
        light = np.where((stages == 1) | (stages == 2))[0]
        for _ in range(int(rng.integers(4, 9))):
            e = int(rng.choice(light))
            t = e * EPOCH_S
            for _ in range(int(rng.integers(10, 60))):
                add_lm(t, rng.uniform(1.0, 3.0), rng.uniform(15, 50))
                t += float(np.clip(rng.normal(25, 6), 8, 60))
    if diagnosis == "rbd":
        rem_idx = epochs_of(4)
        for _ in range(rng.poisson(120 * len(rem_idx) / 120.0)):
            e = int(rng.choice(rem_idx))
            add_lm(e * EPOCH_S + rng.uniform(0, 28), rng.uniform(0.5, 4.0), rng.uniform(10, 60))
        runs = np.split(rem_idx, np.where(np.diff(rem_idx) > 1)[0] + 1) if len(rem_idx) else []
        for run in runs:
            for _ in range(int(rng.integers(1, 5))):
                e = int(rng.choice(run))
                t = e * EPOCH_S + rng.uniform(0, 20)
                events["enactment"].append(t)
                for _ in range(int(rng.integers(3, 8))):
                    add_lm(t, rng.uniform(1.0, 6.0), rng.uniform(40, 150), "both")
                    t += rng.uniform(1.5, 8.0)
    if diagnosis == "sdb":
        for t0, t1 in events["apnea"]:
            if rng.random() < 0.6:
                add_lm(t1 + rng.uniform(0, 3), rng.uniform(1, 4), rng.uniform(15, 60))
    if diagnosis == "nfle":
        nrem = np.where((stages == 2) | (stages == 3))[0]
        for _ in range(int(rng.integers(3, 20))):
            e = int(rng.choice(nrem))
            t = e * EPOCH_S + rng.uniform(0, 20)
            events["nfle"].append(t)
            for _ in range(int(rng.integers(2, 6))):
                add_lm(t, rng.uniform(2, 8), rng.uniform(60, 200), "both")
                t += rng.uniform(2, 6)

    legs = [np.maximum(leg + rng.normal(0, 0.3, n), 0.0) for leg in legs]
    return PsgNight(
        subject_id=subject_id, record_id=subject_id, dataset=dataset, diagnosis=diagnosis,
        stages=stages, thorax=thorax, tib_left=legs[0], tib_right=legs[1],
        start_clock_s=float(rng.uniform(22.0, 23.5) * 3600), age=float(rng.uniform(*AGE[diagnosis])),
        sex=str(rng.choice(["F", "M"])), meta={"synthetic": True, "seed": seed, "events": events},
    )


def synthetic_cohort(groups: dict[str, int] | None = None, seed: int = 0, hours: float | None = None,
                     dataset: str = "synthetic") -> list[PsgNight]:
    groups = groups or CAP_GROUPS
    nights = []
    k = 0
    for diag, count in groups.items():
        for i in range(1, count + 1):
            sid = f"syn-{PREFIX[diag]}{i}" if dataset == "synthetic" else f"{dataset}-{PREFIX[diag]}{i}"
            nights.append(synthetic_night(sid, diag, seed * 100_003 + k, hours, dataset))
            k += 1
    return nights
