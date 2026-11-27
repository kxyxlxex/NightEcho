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


class ContextGateTests(unittest.TestCase):
    """stage 1b: the rbd trap and the context gate."""

    def _night(self):
        rng = np.random.default_rng(0)
        n_ep = 960
        p_rem = rng.uniform(0.02, 0.08, n_ep)
        p_rem[200:300] = rng.uniform(0.7, 0.9, 100)      # two 50-minute rem periods (21% of sleep)
        p_rem[600:700] = rng.uniform(0.7, 0.9, 100)
        p_wake = np.full(n_ep, 0.1)
        trap = [210, 230, 250, 270, 620, 660]            # rbd movements in rem
        p_rem[trap] = 0.05                               # movement makes the epoch look like wake
        p_wake[trap] = 0.9
        rows = [(e * 30 + 10, e * 30 + 13, 3, 30, 0.9, 0.0, 0.5) for e in trap]
        rows += [(400 * 30 + 25 * i, 400 * 30 + 25 * i + 2, 2, 20, 0.9, 0.0, 0.2) for i in range(8)]  # plm in nrem
        return _bursts(rows), p_rem, p_wake, n_ep

    def test_own_epoch_gate_drops_rbd_movements(self):
        b, p_rem, p_wake, n_ep = self._night()
        f = night_features(b, p_rem, p_wake, [], np.full(n_ep * 30, 12), np.ones(n_ep * 300), cfg=GateConfig(tau=0.5))
        self.assertEqual(f["n_kept"], 0)

    def test_context_gate_keeps_rem_movements_and_drops_nrem_ones(self):
        b, p_rem, p_wake, n_ep = self._night()
        for cfg in (GateConfig(context_epochs=10, rem_share=0.2), GateConfig(context_epochs=10, tau=0.5)):
            f = night_features(b, p_rem, p_wake, [], np.full(n_ep * 30, 12), np.ones(n_ep * 300), cfg=cfg)
            self.assertEqual(f["n_kept"], 6, cfg)
            self.assertEqual(f["n_removed_rem"], 8, cfg)

    def test_night_share_sets_tau_per_night(self):
        b, p_rem, p_wake, n_ep = self._night()
        f = night_features(b, 0.5 * p_rem, p_wake, [], np.full(n_ep * 30, 12), np.ones(n_ep * 300),
                           cfg=GateConfig(context_epochs=10, rem_share=0.2))
        # halving every rem probability changes tau but not which epochs count as rem
        self.assertEqual(f["n_kept"], 6)
        self.assertLess(f["tau_night"], 0.5)

    def test_context_never_removes_rem_the_epoch_shows(self):
        # rem packed with movement: the only quiet neighbours are nrem, but each epoch still looks like rem
        n_ep = 960
        p_rem = np.full(n_ep, 0.05)
        p_rem[200:221] = 0.8
        p_wake = np.full(n_ep, 0.1)
        b = _bursts([(e * 30 + 10, e * 30 + 13, 3, 30, 0.9, 0.0, 0.5) for e in range(201, 220)])
        own = night_features(b, p_rem, p_wake, [], np.full(n_ep * 30, 12), np.ones(n_ep * 300), cfg=GateConfig(tau=0.5))
        ctx = night_features(b, p_rem, p_wake, [], np.full(n_ep * 30, 12), np.ones(n_ep * 300),
                             cfg=GateConfig(context_epochs=10, tau=0.5))
        self.assertEqual(own["n_kept"], 19)
        self.assertEqual(ctx["n_kept"], 19)
        self.assertAlmostEqual(ctx["rem_hours"], own["rem_hours"])

    def test_context_probs_ignore_moving_epochs(self):
        from nightecho.rbd.gates import context_probs, moving_epochs
        p = np.array([0.8, 0.8, 0.0, 0.8, 0.8, 0.1, 0.1])
        moving = moving_epochs(_bursts([(65, 70, 5, 20, 0.9, 0, 0.5)]), 7)
        self.assertEqual(np.flatnonzero(moving).tolist(), [2])
        out = context_probs(p, ~moving, 1, min_quiet=2)
        self.assertAlmostEqual(out[2], 0.8)
        self.assertAlmostEqual(out[5], (0.8 + 0.1 + 0.1) / 3)
        # too few quiet neighbours keeps the epoch's own value
        self.assertAlmostEqual(context_probs(p, ~moving, 1, min_quiet=3)[2], 0.0)

    def test_burst_across_epoch_boundary_marks_both(self):
        from nightecho.rbd.gates import moving_epochs
        self.assertEqual(np.flatnonzero(moving_epochs(_bursts([(58, 62, 4, 20, 0.9, 0, 0.5)]), 4)).tolist(), [1, 2])


class WholeNightIndexTests(unittest.TestCase):
    def test_periodic_partner_and_apnea_movements_are_removed(self):
        from nightecho.rbd.index import whole_night_features
        rows = [(1000 + 20 * i, 1002 + 20 * i, 2, 20, 0.9, 0.0, 0.1) for i in range(6)]   # plm series
        rows += [(5000, 5003, 3, 40, 0.9, 0.0, 0.6), (9000, 9002, 2, 40, 0.9, 0.0, 0.6),
                 (20000, 20004, 4, 40, 0.9, 0.0, 0.6)]                                    # isolated
        rows += [(12000, 12002, 2, 30, 0.1, 0.8, 0.0)]                                    # partner
        rows += [(15005, 15007, 2, 30, 0.9, 0.0, 0.5)]                                    # after apnea
        dist = [{"start_s": 14980.0, "end_s": 15000.0, "recovery": True}]
        f = whole_night_features(_bursts(rows), dist, hours=6.0)
        self.assertAlmostEqual(f["wn_index"], 3 / 6.0)
        self.assertAlmostEqual(f["wn_periodic_frac"], 6 / 10)
        self.assertAlmostEqual(f["wn_second_half_share"], 1 / 3)

    def test_no_bursts(self):
        from nightecho.rbd.index import whole_night_features
        self.assertEqual(whole_night_features(None, [], 6.0)["wn_index"], 0.0)
