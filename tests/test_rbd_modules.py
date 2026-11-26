import importlib.util
import unittest

import numpy as np
import pandas as pd

from nightecho.modules import autism, dementia
from nightecho.rbd.classifier import JsonModel, RbdClassifier, sensitivity_threshold
from nightecho.rbd.gates import GateConfig, apply_gates, candidate_events
from nightecho.rbd.index import FULL_FEATURES, night_features, subject_features

HAS_XGB = importlib.util.find_spec("xgboost") is not None


def _bursts(rows):
    cols = ["start_s", "end_s", "duration_s", "peak_rel", "frac_sleeper", "frac_partner", "frac_chest"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows], columns=cols)


class GateTests(unittest.TestCase):
    def test_each_gate_removes_its_mimic(self):
        b = _bursts([
            (65, 67, 2, 20, 0.9, 0.0, 0.5),    # rem, sleeper: kept
            (125, 126, 1, 20, 0.9, 0.0, 0.5),  # nrem: rem gate
            (184, 185, 1, 20, 0.9, 0.0, 0.5),  # rem but right after apnea: pause check
            (245, 246, 1, 20, 0.2, 0.7, 0.0),  # partner bin: range gate
        ])
        p_rem = np.array([0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.9, 0.9, 0.9])
        dist = [{"start_s": 160.0, "end_s": 178.0, "recovery": True}]
        ev = apply_gates(candidate_events(b), p_rem, dist, GateConfig(tau=0.5))
        self.assertEqual(ev["removed_by"].tolist(), ["", "rem_gate", "pause_check", "range_gate"])
        off = apply_gates(candidate_events(b), p_rem, dist, rem=False, pause=False, range_gate=False)
        self.assertTrue(off["kept"].all())

    def test_night_index_and_validity(self):
        n_ep = 960
        p_rem = np.zeros(n_ep)
        p_rem[200:320] = 0.9  # 1 hour of rem-like sleep
        p_wake = np.full(n_ep, 0.1)
        b = _bursts([(200 * 30 + 15 * i, 200 * 30 + 15 * i + 2, 2, 30, 0.9, 0, 0.5) for i in range(12)])
        f = night_features(b, p_rem, p_wake, [], np.full(n_ep * 30, 12), np.ones(n_ep * 300))
        self.assertAlmostEqual(f["rbd_index"], 12.0)
        self.assertTrue(f["valid"])
        s = subject_features(pd.DataFrame([f, f]), {"age": 70})
        self.assertAlmostEqual(s["rbd_index_median"], 12.0)
        self.assertEqual(s["age"], 70)

    def test_sensitivity_threshold(self):
        s = np.r_[np.linspace(0.1, 0.9, 10), np.linspace(0, 0.5, 10)]
        y = np.r_[np.ones(10), np.zeros(10)]
        thr = sensitivity_threshold(s, y)
        self.assertGreaterEqual(((s >= thr) & (y == 1)).sum(), 9)


@unittest.skipUnless(HAS_XGB, "xgboost not installed")
class ClassifierTests(unittest.TestCase):
    def test_json_export_matches_python(self):
        rng = np.random.default_rng(0)
        n = 60
        y = np.r_[np.ones(15), np.zeros(45)].astype(int)
        df = pd.DataFrame({c: rng.normal(0, 1, n) + (y * 1.5 if c == "rbd_index_median" else 0) for c in FULL_FEATURES})
        df.loc[3, "nrem_rate"] = np.nan
        df["antidepressant"] = np.nan
        for kind in ("xgb", "lr"):
            clf = RbdClassifier(kind, FULL_FEATURES).fit(df, y)
            self.assertNotIn("antidepressant", clf.used)
            jm = JsonModel(clf.to_json())
            for i in (0, 3, 30):
                x = df[clf.used].iloc[i].to_numpy(float)
                self.assertAlmostEqual(jm.risk(x), float(clf.risk(df.iloc[[i]])[0]), places=5)


class DementiaTests(unittest.TestCase):
    def test_alert_delay_quiet_hours_and_cancel(self):
        exits = pd.DataFrame({"alert_s": [100.0, 5000.0, 9000.0], "motion_end_s": [94.0, 4994.0, 8994.0]})
        s = dementia.CaregiverSettings(quiet_hours=[("23:00", "23:30")], alert_delay_s=30, caregivers=["a", "b"])
        out = dementia.alerts(exits, returns=[120.0], start_clock_s=22 * 3600, settings=s)
        self.assertEqual(out["status"].tolist(), ["cancelled_returned", "suppressed_quiet_hours", "sent"])
        self.assertEqual(out["escalate_after_s"].iloc[2], 9030 + 120)

    def test_log_and_summary(self):
        exits = pd.DataFrame({"alert_s": [100.0], "motion_end_s": [94.0]})
        log = dementia.out_of_bed_log(exits, [394.0], 28800)
        self.assertAlmostEqual(log["minutes_out"].iloc[0], 5.0)
        p_wake = np.r_[np.ones(20), np.zeros(100), np.ones(4), np.zeros(100)]
        m = dementia.morning_summary(log, p_wake, 22 * 3600)
        self.assertEqual(m["awakenings"], 1)
        self.assertEqual(m["exit_times"], ["22:01"])


class AutismTests(unittest.TestCase):
    def test_audibility_and_metrics(self):
        r = autism.audibility_result([-42, -36, -30], [False, False, True])
        self.assertEqual(r["night_level_db"], -36)
        self.assertFalse(autism.audibility_result([-42], [True])["usable"])
        p = np.r_[np.ones(30), np.zeros(10), np.ones(1), np.zeros(200), np.ones(6), np.zeros(50)]
        m = autism.child_sleep_metrics(p, lights_out_epoch=0)
        self.assertEqual(m["onset_latency_min"], 20.5)
        self.assertEqual(m["wakings"], 1)
        rep = autism.weekly_parent_report([{"date": "2027-01-02", **m, "tags": ["melatonin"]}])
        self.assertIn("does not diagnose", rep)
