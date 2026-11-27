import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nightecho.staging.calibration import Platt, apply_temperature, fit_temperature
from nightecho.validation import stats
from nightecho.validation.leakage import FitAudit, LeakageError, check_splits, check_versions
from nightecho.validation.splits import load_splits, lock_splits, make_splits, save_splits


def _subjects(n_rbd=6, n_other=14):
    ids = [f"rbd{i}" for i in range(n_rbd)] + [f"n{i}" for i in range(n_other)]
    return ids, [1] * n_rbd + [0] * n_other


class SplitTests(unittest.TestCase):
    def test_loso_with_stratified_inner_folds(self):
        ids, y = _subjects()
        sp = make_splits(ids, y)
        check_splits(sp)
        self.assertEqual(len(sp["outer"]), 20)
        for f in sp["outer"]:
            self.assertEqual(len(f["inner"]), 4)
            for inner in f["inner"]:
                self.assertGreaterEqual(sum(s.startswith("rbd") for s in inner["test"]), 1)

    def test_lock_detects_changes(self):
        ids, y = _subjects()
        with tempfile.TemporaryDirectory() as d:
            p = save_splits(make_splits(ids, y), Path(d) / "splits.json")
            with self.assertRaises(RuntimeError):
                load_splits(p)
            lock_splits(p)
            load_splits(p)
            sp = json.loads(p.read_text())
            sp["outer"][0]["train"].pop()
            p.write_text(json.dumps(sp))
            with self.assertRaisesRegex(RuntimeError, "changed after it was locked"):
                load_splits(p)

    def test_leakage_checks_stop_bad_runs(self):
        ids, y = _subjects()
        sp = make_splits(ids, y)
        sp["outer"][0]["train"].append(sp["outer"][0]["test"][0])
        with self.assertRaises(LeakageError):
            check_splits(sp)
        with self.assertRaises(LeakageError):
            check_versions([("a", 0), ("b", 1)], [("a", 1)])
        audit = FitAudit()
        audit.record("temperature", ["a", "b"])
        audit.check(["c"])
        with self.assertRaisesRegex(LeakageError, "temperature"):
            audit.check(["b"])


class StatsTests(unittest.TestCase):
    def test_hanley_mcneil_matches_proposal(self):
        ci = stats.hanley_mcneil_ci(0.85, 30, 30)
        self.assertAlmostEqual(ci["half_width"], 0.10, delta=0.01)

    def test_delong_identical_and_different(self):
        rng = np.random.default_rng(0)
        y = np.r_[np.ones(30), np.zeros(40)]
        good = y + rng.normal(0, 0.7, 70)
        bad = rng.normal(0, 1, 70)
        same = stats.delong_test(y, good, good)
        self.assertAlmostEqual(same["diff"], 0.0)
        diff = stats.delong_test(y, good, bad)
        self.assertAlmostEqual(diff["auc1"], stats.auc(y, good), places=10)
        self.assertLess(diff["p"], 0.01)

    def test_bootstrap_ci_contains_auc(self):
        rng = np.random.default_rng(1)
        y = np.r_[np.ones(20), np.zeros(60)]
        s = y + rng.normal(0, 1, 80)
        r = stats.bootstrap_auc_ci(y, s, n_boot=500)
        self.assertLess(r["ci_low"], r["auc"])
        self.assertGreater(r["ci_high"], r["auc"])

    def test_mcnemar_wilson_bland_altman(self):
        self.assertAlmostEqual(stats.mcnemar_exact(0, 6)["p"], 0.03125)
        lo, hi = stats.wilson_ci(9, 10)
        self.assertAlmostEqual(lo, 0.596, places=3)
        ba = stats.bland_altman([10, 12, 14], [11, 12, 13])
        self.assertAlmostEqual(ba["bias"], 0.0)
        self.assertAlmostEqual(ba["mae"], 2 / 3)


class CalibrationTests(unittest.TestCase):
    def test_temperature_recovers_scale(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 3, 4000)
        true = rng.normal(0, 1, (4000, 3))
        true[np.arange(4000), y] += 2.0
        probs = apply_temperature(true, 1.0)
        draw = np.array([rng.choice(3, p=p) for p in probs])
        t = fit_temperature(true * 3.0, draw)
        self.assertAlmostEqual(t, 3.0, delta=0.4)

    def test_platt_is_monotone(self):
        s = np.r_[np.linspace(-2, 1, 30), np.linspace(-1, 3, 30)]
        y = np.r_[np.zeros(30), np.ones(30)]
        p = Platt().fit(s, y)
        out = p(np.array([-3.0, 0.0, 3.0]))
        self.assertTrue(out[0] < out[1] < out[2])


class ReportFigureTests(unittest.TestCase):
    def test_figure_handles_perfect_bins(self):
        import pandas as pd
        from nightecho.validation.report import figure
        y = np.r_[np.ones(5), np.zeros(10)]
        subj = pd.DataFrame({"y": y, "diagnosis": ["rbd"] * 5 + ["plm"] * 10})
        for v in ("xgb_gated", "xgb_ungated", "xgb_motion"):
            subj[f"{v}_risk"] = y * 0.9 + 0.05
        summary = {"variants": {v: {"auc": 1.0, "ci_low": 1.0, "ci_high": 1.0} for v in ("xgb_gated", "xgb_ungated", "xgb_motion")},
                   "reliability": [{"mean_risk": 0.05, "observed": 0.0, "ci_low": 0.0, "ci_high": 0.3},
                                   {"mean_risk": 0.95, "observed": 1.0, "ci_low": 0.6, "ci_high": 1.0 - 1e-16}],
                   "mimic_fpr": [{"diagnosis": "plm", "fpr": 0.0, "ci_low": 0.0, "ci_high": 0.28}]}
        with tempfile.TemporaryDirectory() as d:
            p = figure(subj, summary, Path(d) / "f.png")
            self.assertTrue(p.exists())


class RepeatedSplitTests(unittest.TestCase):
    def test_every_repeat_partitions_subjects_and_is_stratified(self):
        from nightecho.validation.leakage import check_repeated_splits
        from nightecho.validation.splits import make_repeated_splits
        subs = [f"s{i:02d}" for i in range(24)]
        labels = [1] * 12 + [0] * 12
        sp = make_repeated_splits(subs, labels, repeats=3)
        check_repeated_splits(sp)
        lab = dict(zip(sp["subjects"], sp["labels"]))
        tests = []
        for rep in sp["repeats"]:
            self.assertEqual(len(rep["outer"]), 4)
            for f in rep["outer"]:
                self.assertEqual(sum(lab[s] for s in f["test"]), 3)
                self.assertEqual(len(f["inner"]), 4)
            tests.append(tuple(sorted(rep["outer"][0]["test"])))
        self.assertEqual(len(set(tests)), 3)   # repeats differ
        self.assertEqual(make_repeated_splits(subs, labels, repeats=3)["repeats"], sp["repeats"])

    def test_broken_repeat_is_caught(self):
        from nightecho.validation.leakage import check_repeated_splits
        from nightecho.validation.splits import make_repeated_splits
        sp = make_repeated_splits([f"s{i}" for i in range(16)], [1] * 8 + [0] * 8, repeats=2)
        f = sp["repeats"][1]["outer"][0]
        f["train"].append(f["test"][0])
        with self.assertRaises(LeakageError):
            check_repeated_splits(sp)


class AucUncertaintyTests(unittest.TestCase):
    def test_delong_ci_and_permutation(self):
        rng = np.random.default_rng(0)
        y = np.r_[np.ones(12), np.zeros(12)].astype(int)
        s = y + rng.normal(0, 0.8, 24)
        d = stats.delong_ci(y, s)
        b = stats.bootstrap_auc_ci(y, s)
        self.assertAlmostEqual(d["auc"], b["auc"])
        self.assertLess(d["ci_low"], d["auc"])
        self.assertGreater(d["ci_high"], d["auc"])
        self.assertAlmostEqual(d["ci_high"] - d["ci_low"], b["ci_high"] - b["ci_low"], delta=0.12)
        p = stats.permutation_auc_p(y, y + 0.0, n_perm=2000)
        self.assertLess(p["p_one_sided"], 0.001)
        self.assertAlmostEqual(p["null_mean"], 0.5, delta=0.02)
        p = stats.permutation_auc_p(y, rng.normal(size=24), n_perm=2000)
        self.assertGreater(p["p_one_sided"], 0.01)

    def test_kappa_from_confusion(self):
        from sklearn.metrics import cohen_kappa_score
        from nightecho.validation.report_1b import kappa_from_confusion
        rng = np.random.default_rng(1)
        a, b = rng.integers(0, 3, 300), rng.integers(0, 3, 300)
        b[:200] = a[:200]
        conf = np.zeros((3, 3), int)
        np.add.at(conf, (a, b), 1)
        self.assertAlmostEqual(kappa_from_confusion(conf), cohen_kappa_score(a, b))
