"""Autism sleep module (steps 6.6-6.8). Kotlin port: ``AutismModule.kt``.

Pediatric mode sweeps 20-22 khz at lower volume. Before the first night, an
audibility check plays the sweep at rising volume while the child is awake and
a parent watches; the night volume is set one step below the first reaction.
Reports describe sleep and never make diagnostic claims.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPOCH_S = 30
LEVELS_DB = (-42, -36, -30, -24, -18)
TAGS = ("melatonin", "bedtime routine change", "illness", "travel", "other")


@dataclass
class AudibilityStep:
    level_db: float
    seconds: float = 10.0


def audibility_plan(levels_db=LEVELS_DB) -> list[AudibilityStep]:
    return [AudibilityStep(float(l)) for l in sorted(levels_db)]


def audibility_result(levels_db: list[float], reacted: list[bool]) -> dict:
    """night volume is one step below the first level that drew a reaction."""
    levels = list(levels_db)
    for i, r in enumerate(reacted):
        if r:
            if i == 0:
                return {"usable": False, "night_level_db": None,
                        "advice": "reaction at the lowest level; do not use pediatric sonar for this child"}
            return {"usable": True, "night_level_db": levels[i - 1], "advice": "use one step below first reaction"}
    return {"usable": True, "night_level_db": levels[len(reacted) - 1] if reacted else None,
            "advice": "no reaction seen at any tested level"}


def child_sleep_metrics(p_wake: np.ndarray, lights_out_epoch: int = 0, steady_epochs: int = 20,
                        min_waking_epochs: int = 2) -> dict:
    """step 6.7: onset latency (lights out to the first 10 min of steady sleep), wakings, total sleep."""
    wake = np.asarray(p_wake) >= 0.5
    run = 0
    onset = None
    for i in range(lights_out_epoch, len(wake)):
        run = run + 1 if not wake[i] else 0
        if run >= steady_epochs:
            onset = i - steady_epochs + 1
            break
    if onset is None:
        return {"onset_latency_min": None, "wakings": 0, "tst_min": float((~wake[lights_out_epoch:]).sum() * EPOCH_S / 60)}
    wakings, run = 0, 0
    for w in wake[onset:]:
        if w:
            run += 1
        else:
            wakings += run >= min_waking_epochs
            run = 0
    wakings += run >= min_waking_epochs
    return {"onset_latency_min": (onset - lights_out_epoch) * EPOCH_S / 60.0, "wakings": int(wakings),
            "tst_min": float((~wake[onset:]).sum() * EPOCH_S / 60)}


def weekly_parent_report(nights: list[dict], child_name: str = "your child") -> str:
    """step 6.8: plain-language weekly report with routine tags, for sharing with clinicians."""
    df = pd.DataFrame(nights).sort_values("date")
    lines = [f"# Weekly sleep report for {child_name}", "",
             "This report describes sleep measured by NightEcho, a research prototype. It does not diagnose "
             "anything. Please share it with your child's clinician if it is useful.", "",
             "| night | fell asleep after (min) | wakings | total sleep (h) | tags |", "|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lat = "n/a" if r.get("onset_latency_min") is None or pd.isna(r.get("onset_latency_min")) else f"{r['onset_latency_min']:.0f}"
        tags = ", ".join(r.get("tags") or [])
        lines.append(f"| {r['date']} | {lat} | {int(r['wakings'])} | {r['tst_min'] / 60:.1f} | {tags} |")
    lat = pd.to_numeric(df["onset_latency_min"], errors="coerce")
    lines += ["", f"Average time to fall asleep: {lat.mean():.0f} min." if lat.notna().any() else "",
              f"Average wakings per night: {df['wakings'].mean():.1f}.",
              f"Average total sleep: {df['tst_min'].mean() / 60:.1f} h.", ""]
    tagged = df[df["tags"].apply(lambda t: bool(t))] if "tags" in df else df.iloc[0:0]
    if len(tagged):
        lines.append("Nights with routine changes are tagged so a clinician can compare them with other nights.")
    return "\n".join(l for l in lines if l is not None)
