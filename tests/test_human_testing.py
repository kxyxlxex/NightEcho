"""stage 2 and 3 analyses (steps 9.4, 9.6) on files in the app's export format."""

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from nightecho.validation.stage3 import belt_epoch_rates, load_belt, stage2_analysis, stage3_analysis, sync_offset

# the format StudyExport.kt writes
APP_EVENTS = """kind,time_s,label,value
session_start,0.0,22:00:05,79205.0000
burst,201.0000,,3.0000
alert,104.0000,sent,104.0000
bed_exit,104.0000,,98.0000
burst,302.5000,,2.5000
burst,400.0000,,2.0000
vocal,402.0000,"Speech, shout",0.5000
bed_exit,509.0000,,503.0000
"""


class HumanTestingTests(unittest.TestCase):
    def test_belt_against_phone_epochs(self):
        t = np.arange(0, 600, 0.05)
        with tempfile.TemporaryDirectory() as d:
            # vernier graphical analysis export, with its own column names
            path = Path(d) / "belt.csv"
            pd.DataFrame({"Time (s)": t, "Force (N)": 2 + np.sin(2 * np.pi * 0.25 * t)}).to_csv(path, index=False)
            bt, bf = load_belt(path)
        belt = belt_epoch_rates(bt, bf)
        self.assertEqual(len(belt), 20)
        self.assertTrue(np.allclose(belt["belt_bpm"], 15.0, atol=0.01))
        phone = pd.read_csv(io.StringIO("epoch_start_s,phone_bpm\n" +
                                        "".join(f"{30.0 * e:.4f},15.2000\n" for e in range(20))))
        out = stage2_analysis(phone, belt)
        self.assertAlmostEqual(out["mae"], 0.2, places=2)
        self.assertTrue(out["pass"])

    def test_clock_sync_sign(self):
        belt_t = np.arange(0, 600, 0.05)
        f = np.sin(2 * np.pi * 0.25 * belt_t) + sum(3 * np.exp(-((belt_t - c) / 3) ** 2) for c in (20, 35, 50))
        grid = np.arange(0, 300, 0.1)
        for lag in (7.0, -4.0):
            # positive lag: the phone sees each breath lag seconds after the belt
            self.assertAlmostEqual(sync_offset(np.interp(grid - lag, belt_t, f), f, belt_t), lag, places=1)

    def test_scripted_trials_from_an_app_export(self):
        video = pd.DataFrame({"kind": ["exit", "enactment", "enactment", "exit"], "time_s": [100.0, 200.0, 300.0, 500.0]})
        out = stage3_analysis(video, pd.read_csv(io.StringIO(APP_EVENTS)), quiet_hours=1.0)
        self.assertEqual(out["bed_exit"]["recall"], 1.0)
        self.assertEqual(out["bed_exit"]["median_delay_s"], 6.5)
        self.assertEqual(out["bed_exit"]["false_alarms"], 0)
        self.assertTrue(out["bed_exit"]["pass"])
        self.assertEqual(out["enactment"]["recall"], 1.0)
        self.assertEqual(out["enactment"]["false_alarms"], 1)


if __name__ == "__main__":
    unittest.main()
