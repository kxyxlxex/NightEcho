import math
import unittest

import numpy as np

from nightecho.sonar.audio_sim import Reflector, breathing_range, echo_amplitude, simulate_audio
from nightecho.sonar.chain import SonarChain, circle_center, run_chain
from nightecho.sonar.chirp import chirp, chirp_train
from nightecho.sonar.frontend import Frontend
from nightecho.sonar.params import ADULT, NARROW, PEDIATRIC, bandpass_fir, export_params, taper


def _audio(seconds=60, r=0.8, bpm=15.0, depth=5.0, seed=1, latency=0.0123):
    refl = [Reflector(breathing_range(seconds, r, bpm, depth), echo_amplitude(r)),
            Reflector(2.2, echo_amplitude(2.2, 3.0))]
    return simulate_audio(seconds, refl, noise_std=2e-3, seed=seed, latency_s=latency)


class ParameterTests(unittest.TestCase):
    def test_proposal_numbers(self):
        self.assertAlmostEqual(ADULT.range_bin_m, 343 / 8000)
        self.assertAlmostEqual(ADULT.range_bin_m * 100, 4.29, places=2)
        self.assertAlmostEqual(ADULT.wavelength_m * 100, 1.715, places=3)
        # 5 mm of chest motion shifts the echo phase by about 3.7 rad
        self.assertAlmostEqual(float(ADULT.phase_for_displacement(0.005)), 3.66, places=2)
        self.assertEqual(ADULT.n_chirp, 480)
        self.assertAlmostEqual(PEDIATRIC.range_bin_m * 100, 8.575, places=3)
        self.assertEqual(NARROW.f1, 20_000)
        self.assertEqual((ADULT.k_min, ADULT.k_max), (5, 35))

    def test_taper_and_chirp(self):
        w = taper(ADULT)
        self.assertEqual(int((w < 1).sum()), 48)
        c = chirp()
        self.assertAlmostEqual(abs(c[0]), 0, places=2)
        power = np.abs(np.fft.rfft(chirp_train(1.0))) ** 2
        f = np.fft.rfftfreq(48000, 1 / 48000)
        inband = power[(f > 17_500) & (f < 22_500)].sum()
        self.assertGreater(inband / power.sum(), 0.99)

    def test_fir_keeps_positive_sweep_only(self):
        h = bandpass_fir(ADULT)
        def gain(freq):
            n = np.arange(len(h))
            return abs(np.sum(h * np.exp(-2j * math.pi * freq * n / 48000)))
        self.assertAlmostEqual(gain(20_000), 1.0, places=2)
        self.assertLess(gain(-20_000), 0.01)
        self.assertLess(gain(8_000), 0.01)

    def test_export_has_taps(self):
        p = export_params(ADULT)
        self.assertEqual(len(p["fir_real"]), ADULT.fir_taps)
        self.assertEqual(len(p["breath_sos_10hz"]), 2)


class FrontendTests(unittest.TestCase):
    def test_streaming_matches_batch_and_finds_range(self):
        y = _audio(6)
        a = Frontend().process(y)
        fe = Frontend()
        b = np.concatenate([fe.process(y[i:i + 4801]) for i in range(0, len(y), 4801)])
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(float(np.abs(a - b).max()), 0.0)
        # the moving chest, not static clutter: use each bin's variation over time
        peak = int(np.argmax(np.abs(a - a.mean(axis=0)).mean(axis=0)[5:36])) + 5
        # bin = (range - half the speaker-microphone path) / bin size
        self.assertLessEqual(abs(peak - (0.8 - 0.05) / ADULT.range_bin_m), 1.0)

    def test_alignment_follows_unknown_latency(self):
        o1 = Frontend()
        o1.process(_audio(2, latency=0.0123))
        o2 = Frontend()
        o2.process(_audio(2, latency=0.0123 + 37 / 48000))
        self.assertEqual((o2.offset - o1.offset) % 480, 37)
        self.assertGreater(o1.align_peak_ratio, 5)


class ChainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = Frontend().process(_audio(90))

    def test_breathing_rate_and_depth(self):
        from nightecho.features.breathing import rate_bpm
        out = run_chain(self.frames)
        b = out.breath_mm[-500:]
        self.assertTrue(np.isfinite(b).all())
        self.assertAlmostEqual(rate_bpm(b), 15.0, delta=0.1)
        # circle-centred phase keeps the true 5 mm depth within 10%
        self.assertLess(abs(np.ptp(b[-300:]) - 5.0), 0.5)
        self.assertEqual(len(out.exits), 0)

    def test_output_independent_of_block_size(self):
        outs = [run_chain(self.frames, block=bs) for bs in (100, 777, 6000)]
        for o in outs[1:]:
            np.testing.assert_array_equal(o.lock_bin, outs[0].lock_bin)
            np.testing.assert_allclose(o.breath_mm, outs[0].breath_mm, rtol=0, atol=1e-9, equal_nan=True)
            np.testing.assert_allclose(o.motion, outs[0].motion, rtol=1e-9, equal_nan=True)

    def test_circle_center_exact(self):
        th = np.linspace(-0.6, 0.9, 400)
        z = 3 + 2j + 0.7 * np.exp(1j * th)
        x, y = z.real, z.imag
        r = x * x + y * y
        sums = np.array([len(z), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum(),
                         (x * r).sum(), (y * r).sum(), r.sum()])
        cx, cy, ok = circle_center(sums)
        self.assertTrue(ok)
        self.assertAlmostEqual(cx, 3.0, places=6)
        self.assertAlmostEqual(cy, 2.0, places=6)

    def test_bed_exit_detected_after_leaving(self):
        from nightecho.deploy.parity import parity_scene
        x = parity_scene(duration_s=60).astype(float) / 32768
        out = run_chain(Frontend().process(x))
        self.assertEqual(len(out.exits), 1)
        # the person stood up at 48.5 s; the alert must come within 10 s
        self.assertLess(out.exits[0].alert_s - 48.5, 10)
        self.assertGreaterEqual(len(out.bursts), 2)
