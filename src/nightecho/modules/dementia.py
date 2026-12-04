"""Dementia module (steps 6.1, 6.3-6.5). Kotlin port: ``DementiaModule.kt``.

Bed exits come from the shared chain (step 6.1: large movement, then the
sleeper's bin empty for at least 5 s, cancelled if breathing returns within
those 5 s). This module turns them into caregiver alerts with the caregiver
settings, an out-of-bed log, a morning summary and a weekly clinician trend.
Alerts are a convenience, not a medical alarm, until testing proves them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

EPOCH_S = 30


@dataclass
class CaregiverSettings:
    # alerts are not sent inside quiet hours (for example while a carer is awake and present)
    quiet_hours: list[tuple[str, str]] = field(default_factory=list)
    # extra wait before sending; a return to bed within it cancels the alert
    alert_delay_s: float = 0.0
    # if the first caregiver has not acknowledged within this time, alert the second
    escalation_s: float = 120.0
    caregivers: list[str] = field(default_factory=lambda: ["primary"])


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def in_quiet_hours(clock_s: float, quiet: list[tuple[str, str]]) -> bool:
    m = int((clock_s % 86400) // 60)
    for a, b in quiet:
        lo, hi = _minutes(a), _minutes(b)
        if (lo <= hi and lo <= m < hi) or (lo > hi and (m >= lo or m < hi)):
            return True
    return False


def alerts(exits: pd.DataFrame, returns: list[float], start_clock_s: float, settings: CaregiverSettings) -> pd.DataFrame:
    rows = []
    rets = np.sort(np.asarray(returns, float))
    for _, e in exits.iterrows():
        send = e["alert_s"] + settings.alert_delay_s
        back = rets[(rets >= e["motion_end_s"]) & (rets <= send)]
        clock = start_clock_s + send if np.isfinite(start_clock_s) else np.nan
        status = "sent"
        if len(back):
            status = "cancelled_returned"
        elif np.isfinite(clock) and in_quiet_hours(clock, settings.quiet_hours):
            status = "suppressed_quiet_hours"
        rows.append({"exit_detected_s": e["alert_s"], "send_s": send, "status": status,
                     "recipients": settings.caregivers[:1] if status == "sent" else [],
                     "escalate_after_s": send + settings.escalation_s if len(settings.caregivers) > 1 else np.nan})
    return pd.DataFrame(rows, columns=["exit_detected_s", "send_s", "status", "recipients", "escalate_after_s"])


def out_of_bed_log(exits: pd.DataFrame, returns: list[float], night_end_s: float) -> pd.DataFrame:
    """step 6.3: time out of bed and the return for each exit."""
    rets = np.sort(np.asarray(returns, float))
    rows = []
    for _, e in exits.iterrows():
        left = e["motion_end_s"]
        later = rets[rets > left]
        back = float(later[0]) if len(later) else np.nan
        end = back if np.isfinite(back) else night_end_s
        rows.append({"left_s": left, "alert_s": e["alert_s"], "returned_s": back, "minutes_out": (end - left) / 60.0,
                     "returned": bool(np.isfinite(back))})
    return pd.DataFrame(rows, columns=["left_s", "alert_s", "returned_s", "minutes_out", "returned"])


def sleep_summary(p_wake: np.ndarray, min_wake_epochs: int = 2) -> dict:
    """descriptive sleep measures from the stager's wake probability (no diagnosis)."""
    wake = np.asarray(p_wake) >= 0.5
    n = len(wake)
    sleep_idx = np.flatnonzero(~wake)
    if not len(sleep_idx):
        return {"tst_min": 0.0, "onset_epoch": None, "waso_min": float("nan"), "awakenings": 0,
                "efficiency": 0.0, "time_in_bed_min": n * EPOCH_S / 60}
    onset, last = sleep_idx[0], sleep_idx[-1]
    mid = wake[onset: last + 1]
    bouts, run = 0, 0
    for w in mid:
        if w:
            run += 1
        else:
            bouts += run >= min_wake_epochs
            run = 0
    return {"tst_min": float((~wake).sum() * EPOCH_S / 60), "onset_epoch": int(onset),
            "waso_min": float(mid.sum() * EPOCH_S / 60), "awakenings": int(bouts),
            "efficiency": float((~wake).sum() / n), "time_in_bed_min": n * EPOCH_S / 60}


def morning_summary(log: pd.DataFrame, p_wake: np.ndarray, start_clock_s: float) -> dict:
    def clock(s):
        if not np.isfinite(start_clock_s) or not np.isfinite(s):
            return None
        t = int(start_clock_s + s) % 86400
        return f"{t // 3600:02d}:{t % 3600 // 60:02d}"

    return {"bed_exits": int(len(log)), "minutes_out_total": float(log["minutes_out"].sum()) if len(log) else 0.0,
            "longest_out_min": float(log["minutes_out"].max()) if len(log) else 0.0,
            "exit_times": [clock(s) for s in log["left_s"]] if len(log) else [],
            "unreturned": int((~log["returned"]).sum()) if len(log) else 0, **sleep_summary(p_wake)}


def weekly_trend(nights: list[dict]) -> pd.DataFrame:
    """step 6.4: one row per night, descriptive only (wake after sleep onset, awakenings, efficiency)."""
    df = pd.DataFrame(nights)
    keep = ["date", "waso_min", "awakenings", "efficiency", "tst_min", "bed_exits", "minutes_out_total"]
    df = df[[c for c in keep if c in df.columns]].sort_values("date")
    return df
