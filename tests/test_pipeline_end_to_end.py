import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nightecho.cap import ROOT
from nightecho.cli import build_parser
from nightecho.datasets.edf import read_channels
from nightecho.staging.nn import count_fits, normalize_window, window_starts

def _importable(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


HAS_XGB = _importable("xgboost")
HAS_TORCH = _importable("torch")
# tensorflow is only imported in a subprocess (it can crash next to torch)
HAS_TF = importlib.util.find_spec("tensorflow") is not None


class ResumeGuardTests(unittest.TestCase):
    def test_refuses_folds_from_other_settings(self):
        from dataclasses import asdict

        from nightecho.pipeline.resume import write_config
        from nightecho.pipeline.stage1 import Stage1Config
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            write_config(out, {**asdict(Stage1Config(stager="gbt")), "splits_sha256": "a"}, "fold*.json")
            (out / "fold000.json").write_text("{}")
            # same settings resume, even with another job count or weights folder
            write_config(out, {**asdict(Stage1Config(stager="gbt", gbt_jobs=4)), "splits_sha256": "a"}, "fold*.json")
            with self.assertRaises(ValueError):
                write_config(out, {**asdict(Stage1Config(stager="nn")), "splits_sha256": "a"}, "fold*.json")
            with self.assertRaises(ValueError):
                write_config(out, {**asdict(Stage1Config(stager="gbt")), "splits_sha256": "b"}, "fold*.json")

    def test_published_configs_match_the_defaults(self):
        from dataclasses import asdict

        from nightecho.pipeline.resume import _normal
        from nightecho.pipeline.stage1 import Stage1Config
        from nightecho.pipeline.stage1b import Stage1bConfig
        res = ROOT / "docs/results"
        s1 = json.loads((res / "stage1_cap_2026-11-26/config.json").read_text())
        s1b = json.loads((res / "stage1b_cap_2026-11-26/config.json").read_text())
        self.assertEqual(_normal(s1), _normal(asdict(Stage1Config())))
        s1b.pop("splits_sha256")
        self.assertEqual(_normal(s1b), _normal(asdict(Stage1bConfig())))


class ExportGuardTests(unittest.TestCase):
    def test_only_a_run_that_met_its_target_ships_an_rbd_model(self):
        from nightecho.deploy.export import export_rbd_model, require_validated, validation_status
        res = ROOT / "docs/results"
        for run in ("stage1_cap_2026-11-26", "stage1b_cap_2026-11-26"):
            self.assertFalse(validation_status(res / run)["validated"])
            with self.assertRaises(SystemExit):
                require_validated(res / run, unvalidated=False)
            self.assertFalse(require_validated(res / run, unvalidated=True))
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "report").mkdir()
            (Path(d) / "report/summary.json").write_text(json.dumps({"primary": {"auc": 0.9, "met": True}}))
            self.assertTrue(require_validated(Path(d), unvalidated=False))
            spec = {"kind": "lr", "features": ["a"], "threshold": 0.5, "platt": {"a": 1.0, "b": 0.0},
                    "impute": [0.0], "mean": [0.0], "scale": [1.0], "coef": [1.0], "intercept": 0.0}
            out = export_rbd_model(spec, Path(d) / "m.json")
            self.assertIs(json.loads(out.read_text())["validated"], False)

    def test_cli_refuses_before_writing_anything(self):
        with tempfile.TemporaryDirectory() as d:
            args = build_parser().parse_args(["export", "--assets", d, "--results",
                                              str(ROOT / "docs/results/stage1_cap_2026-11-26")])
            with self.assertRaises(SystemExit):
                args.fn(args)
            self.assertEqual(list(Path(d).iterdir()), [])


class EdfReaderTests(unittest.TestCase):
    def test_numpy_reader_matches_kyles_loader(self):
        try:
            from test_waveform import synthetic_edf
        except ImportError:
            from tests.test_waveform import synthetic_edf
        from nightecho.waveform import load_night
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as folder:
            raw = Path(folder)
            (raw / "sample.edf").write_bytes(synthetic_edf())
            (raw / "sample.txt").write_text(
                "Sleep Stage\tPosition\tTime [hh:mm:ss]\tEvent\tDuration[s]\tLocation\n"
                "R\tSupine\t00:00:00\tSLEEP-REM\t30\tx\n")
            kyle = load_night("sample", raw)
            ours, _ = read_channels(raw / "sample.edf", ["THORAX", "Tib Sx"])
        np.testing.assert_allclose(ours["THORAX"].data, list(kyle.waveforms["thorax"].samples))
        np.testing.assert_allclose(ours["Tib Sx"].data, list(kyle.waveforms["tib_left"].samples))
        # kyle's synthetic file stays inside 16 bits, so nothing is saturated even
        # though samples reach the declared digital range
        self.assertEqual(int(ours["Tib Sx"].rail.sum()), 0)


class StagerInputTests(unittest.TestCase):
    def test_windows_cover_every_epoch(self):
        for n in (50, 120, 121, 1000):
            covered = np.zeros(n, bool)
            for s in window_starts(n):
                covered[s:s + 120] = True
            self.assertTrue(covered.all())

    def test_normalisation_is_scale_free(self):
        rng = np.random.default_rng(0)
        w = np.stack([rng.normal(size=(5, 300)), np.abs(rng.normal(size=(5, 300))), np.ones((5, 300))], -1)
        a = normalize_window(w)
        w2 = w.copy()
        w2[..., 0] *= 7
        w2[..., 1] *= 3
        np.testing.assert_allclose(normalize_window(w2), a, atol=1e-5)

    def test_grid_size_matches_proposal(self):
        self.assertEqual(count_fits(103), 3708)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class NnTests(unittest.TestCase):
    def test_fit_predict_and_freeze(self):
        from nightecho.staging.nn import NnConfig, NnStager
        rng = np.random.default_rng(0)
        nights = []
        for _ in range(3):
            sig = rng.normal(size=(150, 300, 3)).astype(np.float32)
            sig[..., 2] = 1.0
            y = rng.integers(0, 3, 150)
            sig[y == 2, :, 1] += 3.0
            nights.append((sig, y, None))
        st = NnStager(NnConfig(epochs=2, seq_len=40, stride=20, freeze=1)).fit(nights)
        self.assertFalse(any(p.requires_grad for p in st.model.cnn.parameters()))
        z = st.logits(nights[0][0])
        self.assertEqual(z.shape, (150, 3))
        self.assertTrue(np.isfinite(z).all())


@unittest.skipUnless(HAS_TORCH and HAS_TF, "torch and tensorflow needed")
class ExportTests(unittest.TestCase):
    def test_tflite_matches_pytorch(self):
        from nightecho.deploy.export import export_stager_tflite
        from nightecho.staging.nn import NnConfig, NnStager
        st = NnStager(NnConfig(seq_len=16)).init()
        rng = np.random.default_rng(1)
        wins = [normalize_window(np.stack([rng.normal(size=(16, 300)), np.abs(rng.normal(size=(16, 300))),
                                           np.ones((16, 300))], -1)) for _ in range(6)]
        with tempfile.TemporaryDirectory() as d:
            r = export_stager_tflite(st, wins, Path(d) / "s.tflite", int8=False)
            self.assertLess(r["max_prob_diff"], 1e-4)
            r8 = export_stager_tflite(st, wins, Path(d) / "s8.tflite", int8=True)
            self.assertLess(r8["max_prob_diff"], 0.05)


@unittest.skipUnless(HAS_XGB, "xgboost not installed")
class Stage1SmokeTest(unittest.TestCase):
    def test_synthetic_nested_loso_runs_with_leakage_checks(self):
        args = build_parser()
        with tempfile.TemporaryDirectory() as d:
            groups = json.dumps({"rbd": 3, "plm": 2, "control": 3})
            ns = args.parse_args(["synthetic", "--groups", groups, "--hours", "1.5", "--out", f"{d}/psg"])
            ns.fn(ns)
            ns = args.parse_args(["simulate", "--input", f"{d}/psg", "--out", f"{d}/sim", "--features",
                                  f"{d}/feat", "--versions", "1", "--jobs", "1"])
            ns.fn(ns)
            ns = args.parse_args(["splits", "--sim", f"{d}/sim", "--features", f"{d}/feat", "--out", f"{d}/s.json"])
            ns.fn(ns)
            ns = args.parse_args(["splits", "--out", f"{d}/s.json", "--lock"])
            ns.fn(ns)
            ns = args.parse_args(["stage1", "--sim", f"{d}/sim", "--features", f"{d}/feat", "--splits", f"{d}/s.json",
                                  "--stager", "gbt", "--folds", "0-1", "--out", f"{d}/res"])
            ns.fn(ns)
            res = json.loads(Path(f"{d}/res/fold000.json").read_text())
        self.assertEqual(res["leakage_checks"], "passed")
        self.assertIn("xgb_gated", res["variants"])
        self.assertTrue(0.0 <= res["variants"]["xgb_gated"]["risk"] <= 1.0)
        comps = {a["component"] for a in res["audit"]}
        self.assertTrue({"temperature", "stager_refit", "rem_gate_tau", "classifier_xgb_gated"} <= comps)


@unittest.skipUnless(HAS_XGB, "xgboost not installed")
class Stage1bSmokeTest(unittest.TestCase):
    def test_synthetic_repeated_cv_runs_with_leakage_checks(self):
        args = build_parser()
        with tempfile.TemporaryDirectory() as d:
            groups = json.dumps({"rbd": 4, "plm": 2, "control": 2})
            for argv in (["synthetic", "--groups", groups, "--hours", "1.5", "--out", f"{d}/psg"],
                         ["simulate", "--input", f"{d}/psg", "--out", f"{d}/sim", "--features", f"{d}/feat",
                          "--versions", "1", "--jobs", "1"],
                         ["splits", "--sim", f"{d}/sim", "--features", f"{d}/feat", "--repeats", "1",
                          "--out", f"{d}/s.json"],
                         ["splits", "--out", f"{d}/s.json", "--lock"],
                         ["stage1b", "--sim", f"{d}/sim", "--features", f"{d}/feat", "--splits", f"{d}/s.json",
                          "--out", f"{d}/res"],
                         ["report-1b", "--results", f"{d}/res", "--n-boot", "100", "--n-perm", "200"]):
                ns = args.parse_args(argv)
                ns.fn(ns)
            fold = json.loads(Path(f"{d}/res/r00_f0.json").read_text())
            summary = json.loads(Path(f"{d}/res/report/summary.json").read_text())
            results_md = Path(f"{d}/res/report/results.md").read_text()
        self.assertEqual(fold["leakage_checks"], "passed")
        self.assertEqual(len(fold["subjects"]), 2)
        comps = {a["component"] for a in fold["audit"]}
        self.assertTrue({"qc_temperature", "qc_stager_refit", "base_stager_refit", "classifier_lr"} <= comps)
        self.assertEqual(summary["n_subjects"], 8)
        self.assertTrue(summary["complete"])
        self.assertTrue(0.0 <= summary["primary"]["auc"] <= 1.0)
        self.assertIn("qc", summary["staging"])
        self.assertIn("verdict", results_md)


class CliTests(unittest.TestCase):
    def test_parser_has_every_step(self):
        p = build_parser()
        sub = next(a for a in p._actions if a.dest == "cmd")
        for name in ("download", "preprocess", "simulate", "sanity", "splits", "stage1", "report", "stage1b", "report-1b",
                     "chirp-wav", "phone-check", "process-recording", "parity", "export", "power"):
            self.assertIn(name, sub.choices)
