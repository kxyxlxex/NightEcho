import tempfile
import unittest
from pathlib import Path

import numpy as np

from nightecho.cap import ROOT
from nightecho.datasets.night import PsgNight, to_three_class
from nightecho.datasets.synthetic import synthetic_night
from nightecho.features import breathing, disturbance
from nightecho.features.extract import feature_columns, night_features
from nightecho.sim.limb import detect_events, merge_bilateral, periodic_series
from nightecho.sim.psg2sonar import SimNight, chest_displacement_mm, sample_params, simulate
from nightecho.sim.sanity import sanity_check

T = np.arange(300) / 10.0


class KnownAnswerTests(unittest.TestCase):
    """step 3.7: features on synthetic signals with known answers."""

    def test_rate_of_quarter_hertz_sine_is_15(self):
        self.assertAlmostEqual(breathing.rate_bpm(np.sin(2 * np.pi * 0.25 * T)), 15.0, places=2)

    def test_off_grid_rate(self):
        self.assertAlmostEqual(breathing.rate_bpm(np.sin(2 * np.pi * 0.35 * T)), 21.0, delta=0.2)

    def test_depth_and_regularity_of_a_sine(self):
        x = 2.5 * np.sin(2 * np.pi * 0.25 * T)
        self.assertAlmostEqual(breathing.depth(x), 5.0, delta=0.05)
        self.assertGreater(breathing.regularity(x), 0.9)
        self.assertLess(breathing.interval_cv(x), 0.02)

    def test_depth_change_ratio(self):
        out = breathing.depth_change(np.array([4.0, 4.0, 2.0, 6.0]))
        self.assertAlmostEqual(out[2], -0.5)
        self.assertAlmostEqual(out[3], 1.0)

    def test_disturbance_needs_50_percent_for_10_s(self):
        t = np.arange(600 * 10) / 10.0
        amp = np.ones_like(t)
        amp[3000:3150] = 0.3   # 15 s drop
        amp[3150:3200] = 2.0   # recovery breaths
        amp[4500:4560] = 0.3   # only 6 s, too short
        ev = disturbance.detect(amp * np.sin(2 * np.pi * 0.25 * t))
        self.assertEqual(len(ev), 1)
        self.assertTrue(ev[0]["recovery"])
        self.assertAlmostEqual(ev[0]["start_s"], 300, delta=4)


class LimbTests(unittest.TestCase):
    def test_aasm_event_bounds(self):
        env = np.full(1200, 3.0)
        env[100:120] = 20.0     # 2 s: counts
        env[300:302] = 20.0     # 0.2 s: too short
        env[500:620] = 20.0     # 12 s: too long
        ev = detect_events(env, baseline=np.full(1200, 3.0))
        self.assertEqual(ev, [(10.0, 12.0)])

    def test_bilateral_merge_and_periodicity(self):
        merged = merge_bilateral([(10.0, 12.0)], [(12.3, 13.0), (40.0, 41.0)])
        self.assertEqual(merged[0][:2], (10.0, 13.0))
        self.assertEqual(merged[0][2], "both")
        self.assertTrue(periodic_series(np.array([0, 20, 40, 60, 200])).tolist() == [True] * 4 + [False])


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.night = synthetic_night("t-plm", "plm", 2, hours=1.0)
        cls.donor = synthetic_night("donor", "control", 9, hours=1.0)

    def test_depth_scaling(self):
        d = chest_displacement_mm(np.sin(2 * np.pi * 0.25 * np.arange(3000) / 10), 6.0)
        self.assertAlmostEqual(np.ptp(d[500:-500]), 6.0, delta=0.15)

    def test_versions_keep_subject_and_differ(self):
        a = sample_params("s1", 0, ["d"])
        b = sample_params("s1", 1, ["d"])
        self.assertNotEqual(a.chest_range_m, b.chest_range_m)
        self.assertEqual(a, sample_params("s1", 0, ["d"]))
        self.assertTrue(0.3 <= a.chest_range_m <= 1.5 and 3 <= a.depth_mm <= 10)

    def test_simulation_passes_sanity_and_round_trips(self):
        sim = simulate(self.night, 1, donors={"donor": self.donor})
        res = sanity_check(sim)
        self.assertGreaterEqual(res["breath_r"], 0.9)
        self.assertEqual(sim.subject_id, "t-plm")
        with tempfile.TemporaryDirectory() as d:
            p = sim.save(Path(d) / f"{sim.key}.npz")
            back = SimNight.load(p)
        np.testing.assert_array_equal(back.stages, sim.stages)
        self.assertEqual(len(back.bursts), len(sim.bursts))
        df, events = night_features(sim)
        self.assertEqual(len(df), sim.n_epochs)
        self.assertGreater(len(feature_columns(df)), 40)
        np.testing.assert_array_equal(df["target"].to_numpy(), to_three_class(sim.stages))

    def test_psg_night_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.night.save(Path(d) / "n.npz")
            back = PsgNight.load(p)
        np.testing.assert_allclose(back.thorax, self.night.thorax, rtol=1e-6)
        self.assertEqual(back.diagnosis, "plm")


class MissingBeltTests(unittest.TestCase):
    def test_missing_belt_is_filled_with_breathing_not_zero(self):
        t = np.arange(36000) / 10.0
        belt = np.sin(2 * np.pi * 0.3 * t)
        belt[12000:15000] = np.nan
        d = chest_displacement_mm(belt, 6.0)
        gap = d[12000:15000]
        self.assertGreater(np.ptp(gap), 4.0)
        f = np.fft.rfftfreq(len(gap), 0.1)
        self.assertAlmostEqual(f[np.argmax(np.abs(np.fft.rfft(gap)))], 0.3, delta=0.02)


class FlatBeltTests(unittest.TestCase):
    def test_flat_and_clipped_epochs_are_not_recorded(self):
        from nightecho.sim.psg2sonar import unusable_belt_epochs
        t = np.arange(20 * 300) / 10.0
        belt = np.sin(2 * np.pi * 0.25 * t)
        belt[3 * 300:4 * 300] = 0.001 * belt[3 * 300:4 * 300]   # detached belt
        belt[7 * 300 + 5] = np.nan                               # clipped sample
        m = unusable_belt_epochs(belt, 20)
        self.assertEqual(np.flatnonzero(m).tolist(), [3, 7])


class QuietContextTests(unittest.TestCase):
    def test_movement_does_not_hide_surrounding_breathing(self):
        import pandas as pd
        from nightecho.features.context import quiet_context_features
        n = 60
        df = pd.DataFrame({"br_rate": np.full(n, 14.0), "br_cv": np.full(n, 0.05), "br_depth": np.full(n, 5.0),
                           "br_regularity": np.full(n, 0.9), "br_valid": np.ones(n),
                           "mv_count": np.zeros(n), "mv_duration": np.zeros(n), "sig_missing": np.zeros(n)})
        df.loc[30:, "br_cv"] = 0.3                      # irregular, rem-like
        df.loc[30:, "br_rate"] = np.tile([12.0, 18.0], 15)
        df.loc[45, ["br_cv", "mv_count", "mv_duration"]] = [1.5, 1, 8.0]   # movement corrupts one epoch
        df.loc[50, "sig_missing"] = 1.0
        df.loc[50, "br_cv"] = 0.0                       # filled belt, must not count
        q = quiet_context_features(df, half_width=5)
        self.assertAlmostEqual(q.loc[45, "qc_br_cv"], 0.3)
        self.assertAlmostEqual(q.loc[10, "qc_br_cv"], 0.05)
        self.assertAlmostEqual(q.loc[45, "qc_quiet_frac"], 9 / 11)
        self.assertGreater(q.loc[45, "qc_rate_sd"], 2.5)
        self.assertAlmostEqual(q.loc[10, "qc_rate_sd"], 0.0)
        self.assertEqual(q.loc[48, "qc_br_cv"], 0.3)
