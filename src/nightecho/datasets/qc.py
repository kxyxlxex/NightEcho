"""Quality plots (step 1.5) and the data card (step 1.8)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .night import EPOCH_S, FS, STAGE_NAMES, PsgNight


def qc_plot(night: PsgNight, path: Path, hours: tuple[float, float] | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(night.n_samples) / FS / 3600.0
    sl = slice(None) if hours is None else slice(int(hours[0] * 3600 * FS), int(hours[1] * 3600 * FS))
    rows = [("thorax", "chest belt"), ("tib_left", "left leg emg (uv)"), ("tib_right", "right leg emg (uv)")]
    fig, ax = plt.subplots(4, 1, figsize=(12, 7), sharex=True)
    for a, (name, lab) in zip(ax, rows):
        x = getattr(night, name)
        if x is None:
            a.text(0.5, 0.5, f"{lab}: missing", transform=a.transAxes, ha="center")
        else:
            a.plot(t[sl], x[: night.n_samples][sl], lw=0.3)
            flat = np.nanstd(x) == 0
            a.set_ylabel(lab + (" (flat)" if flat else ""), fontsize=8)
    te = np.arange(night.n_epochs) * EPOCH_S / 3600.0
    order = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0, -1: np.nan}
    ax[3].step(te, [order[int(s)] for s in night.stages], where="post")
    ax[3].set_yticks([0, 1, 2, 3, 4], ["n3", "n2", "n1", "rem", "wake"])
    ax[3].set_xlabel("hours from recording start")
    if hours:
        ax[3].set_xlim(*hours)
    fig.suptitle(f"{night.record_id} ({night.diagnosis})")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def signal_flags(night: PsgNight) -> dict:
    out = {}
    for name in ("thorax", "tib_left", "tib_right"):
        x = getattr(night, name)
        if x is None:
            out[name] = "missing"
            continue
        n = EPOCH_S * int(FS)
        ep = x[: night.n_epochs * n].reshape(night.n_epochs, n)
        nan_frac = float(np.isnan(ep).any(axis=1).mean())
        flat = float((np.nanstd(ep, axis=1) == 0).mean())
        out[name] = f"nan epochs {nan_frac:.1%}, flat epochs {flat:.1%}"
    return out


def data_card(cohort: pd.DataFrame, nights: list[PsgNight], path: Path, title: str = "CAP") -> Path:
    lines = [f"# Data card: {title}", "", f"Generated {date.today().isoformat()} by `nightecho datacard`.", "",
             "## Records per group", "", "| diagnosis | records | included | excluded |", "|---|---|---|---|"]
    for diag, d in cohort.groupby("diagnosis"):
        lines.append(f"| {diag} | {len(d)} | {int(d['include'].sum())} | {int((~d['include']).sum())} |")
    lines += ["", f"Total: {len(cohort)} records, {int(cohort['include'].sum())} included.", "",
              "## Exclusions and reasons", ""]
    for _, r in cohort[~cohort["include"]].iterrows():
        lines.append(f"- {r['record_id']} ({r['diagnosis']}): {r['exclusion_reason']}")
    if nights:
        stages = np.concatenate([n.stages for n in nights])
        lines += ["", "## Share of epochs per stage (included, preprocessed nights)", "", "| stage | epochs | share |", "|---|---|---|"]
        for code in (0, 1, 2, 3, 4, -1):
            k = int((stages == code).sum())
            lines.append(f"| {STAGE_NAMES[code]} | {k} | {k / max(len(stages), 1):.1%} |")
        lines += ["", "## Signal flags per night", ""]
        for n in nights:
            flags = "; ".join(f"{k}: {v}" for k, v in signal_flags(n).items())
            lines.append(f"- {n.record_id}: {flags}")
    lines += ["", "Source: CAP Sleep Database (Terzano et al., Sleep Medicine 2001), PhysioNet, ODC-By 1.0.", ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path
