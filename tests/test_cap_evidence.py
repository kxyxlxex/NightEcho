import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from nightecho.datasets import cap_data, evidence
from nightecho.datasets.night import PsgNight


class CandidateLegTests(unittest.TestCase):
    def test_labels_and_bipolar_pairs(self):
        ch = [{"label": x} for x in ["EMG1-EMG2", "Dx1-DX2", "SX1-SX2", "EOG dx"]]
        self.assertEqual(cap_data.candidate_legs(ch), {"tib_left": ("SX1-SX2",), "tib_right": ("Dx1-DX2",)})
        ch = [{"label": x} for x in ["DX1", "DX2", "SX1", "SX2"]]
        self.assertEqual(cap_data.candidate_legs(ch), {"tib_left": ("SX1", "SX2"), "tib_right": ("DX1", "DX2")})
        self.assertEqual(cap_data.candidate_legs([{"label": "tib sin"}]), {"tib_left": ("tib sin",)})

    def test_age_sex_typos(self):
        self.assertEqual(cap_data.normalise_id("SBD1"), "sdb1")
        self.assertEqual(cap_data.normalise_id("RDB11"), "rbd11")
        self.assertEqual(cap_data.normalise_id("NARCO1 "), "narco1")


class EvidenceTests(unittest.TestCase):
    def test_emg_like_versus_eeg_like(self):
        rng = np.random.default_rng(0)
        fs = 256.0
        t = np.arange(int(600 * fs)) / fs
        eeg = np.sin(2 * np.pi * 8 * t) + 0.3 * rng.normal(size=len(t))
        emg = 0.2 * rng.normal(size=len(t))
        for k in range(20):
            a = int((20 + 25 * k) * fs)
            emg[a:a + int(fs)] += 3 * rng.normal(size=int(fs))
        self.assertLess(evidence.hf_fraction(eeg, fs), 0.3)
        self.assertGreater(evidence.hf_fraction(emg, fs), 0.6)
        ev = evidence.leg_evidence({"tib_left": emg, "tib_right": emg[::-1].copy()}, {"tib_left": fs, "tib_right": fs},
                                   emg, fs, eeg, fs)
        self.assertTrue(ev["suggest_emg"])
        ev = evidence.leg_evidence({"tib_left": eeg}, {"tib_left": fs}, None, None, eeg, fs)
        self.assertFalse(ev["suggest_emg"])

    def test_agreement_of_matching_belts(self):
        t = np.arange(36000) / 10.0
        a = np.sin(2 * np.pi * 0.25 * t)
        self.assertGreater(evidence.chest_abdomen_agreement(a, 0.5 * a), 0.99)
        rng = np.random.default_rng(1)
        self.assertLess(evidence.chest_abdomen_agreement(a, rng.normal(size=len(t))), 0.3)


class CohortTests(unittest.TestCase):
    def test_unverified_legs_exclude_until_override(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            audit = pd.DataFrame([{"record_id": "rbd1", "diagnosis": "rbd", "channels": "TORACE | DX1-DX2 | SX1-SX2"}])
            audit.to_csv(d / "audit.csv", index=False)
            meta = {"channel_sources": {"thorax": ["TORACE"], "tib_left": ["SX1-SX2"], "tib_right": ["DX1-DX2"]},
                    "verified": {"thorax": True, "tib_left": False, "tib_right": False},
                    "qc": {"thorax_rail_epoch_frac": 0.0, "thorax_p2p_counts": 200.0, "chest_abdomen_agreement": 0.9,
                           "tib_left_calibrated": True, "tib_left_rail_epoch_frac": 0.0,
                           "tib_right_calibrated": True, "tib_right_rail_epoch_frac": 0.5}}
            PsgNight("rbd1", "rbd1", "cap", "rbd", np.full(600, 2, np.int8), thorax=np.zeros(180000), meta=meta).save(d / "rbd1.npz")
            empty = d / "none.csv"
            with patch.object(cap_data, "overrides", return_value={}):
                c = cap_data.cohort_table(d / "audit.csv", qc_csv=empty, processed=d)
            self.assertFalse(c["include"].iloc[0])
            self.assertIn("not verified", c["exclusion_reason"].iloc[0])
            with patch.object(cap_data, "overrides", return_value={"rbd1": {"tib_left": "SX1-SX2", "tib_right": "DX1-DX2"}}):
                c = cap_data.cohort_table(d / "audit.csv", qc_csv=empty, processed=d)
            self.assertTrue(c["include"].iloc[0])
            # the clipped right leg is dropped, the left one is used
            self.assertEqual(c["legs_used"].iloc[0], "tib_left")


class AlignmentTests(unittest.TestCase):
    def _stages(self, clock):
        return [{"onset_seconds": 0, "duration_seconds": 30.0, "stage": "rem", "clock_time": clock},
                {"onset_seconds": 30, "duration_seconds": 30.0, "stage": "n2", "clock_time": clock}]

    def test_hypnogram_starting_before_the_edf(self):
        # rbd14: scoring starts 30 s before the recording
        ep, off, phase = cap_data.aligned_grid(self._stages("22:10:28"),
                                               {"recording_time": "22.10.58", "data_records": 120, "record_duration_seconds": 1})
        self.assertEqual((off, phase), (-30, 0))
        self.assertEqual(ep[0]["stage"], "n2")

    def test_grid_follows_an_off_phase_hypnogram(self):
        # ins3: scoring starts 10 s off the 30 s grid
        ep, off, phase = cap_data.aligned_grid(self._stages("22:00:40"),
                                               {"recording_time": "22.00.00", "data_records": 200, "record_duration_seconds": 1})
        self.assertEqual(phase, 10)
        self.assertEqual([e["stage"] for e in ep[:3]], ["unknown", "rem", "n2"])
        self.assertEqual(ep[1]["onset_seconds"], 40)


class MissingEpochTests(unittest.TestCase):
    def test_not_recorded_epochs_drop_from_index(self):
        from nightecho.rbd.index import night_features
        n_ep = 480
        p_rem = np.full(n_ep, 0.9)
        p_wake = np.full(n_ep, 0.1)
        b = pd.DataFrame({"start_s": [100.0, 7000.0], "end_s": [102.0, 7002.0], "duration_s": [2.0, 2.0],
                          "peak_rel": [20.0, 20.0], "frac_sleeper": [0.9, 0.9], "frac_partner": [0.0, 0.0],
                          "frac_chest": [0.5, 0.5]})
        usable = np.ones(n_ep, bool)
        usable[200:] = False
        f = night_features(b, p_rem, p_wake, [], np.full(n_ep * 30, 10), np.ones(n_ep * 300), usable=usable)
        self.assertEqual(f["n_kept"], 1)
        self.assertAlmostEqual(f["rem_hours"], 200 * 30 / 3600)


class RailTests(unittest.TestCase):
    def test_only_16_bit_limits_count_as_clipping(self):
        import struct
        from nightecho.datasets.edf import read_channels
        # declared digital range +-3276 (as in many cap headers), stored values use the full 16 bits
        fixed = ["0", "", "", "01.01.26", "23.59.30", "512", "", "2", "1", "1"]
        widths = [8, 80, 80, 8, 8, 8, 44, 8, 8, 4]
        head = b"".join(v.encode().ljust(w) for v, w in zip(fixed, widths))
        fields = [(["DX1-DX2"], 16), ([""], 80), (["uV"], 8), (["-100"], 8), (["100"], 8), (["-3276"], 8),
                  (["3276"], 8), ([""], 80), (["4"], 8), ([""], 32)]
        head += b"".join(v.encode().ljust(w) for vs, w in fields for v in vs)
        data = struct.pack("<4h", 5000, -3276, 32767, 0) + struct.pack("<4h", -32768, 10, 20, 30)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.edf"
            p.write_bytes(head + data)
            ch, _ = read_channels(p, ["DX1-DX2"])
        c = ch["DX1-DX2"]
        self.assertEqual(c.rail.tolist(), [False, False, True, False, True, False, False, False])
        self.assertAlmostEqual(c.data[0], 5000 * 200 / 6552, places=6)


class RetryTests(unittest.TestCase):
    def test_retries_then_succeeds(self):
        from urllib.error import URLError
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise URLError("handshake timed out")
            return "ok"
        with patch("time.sleep"):
            self.assertEqual(cap_data.retry(flaky), "ok")
        self.assertEqual(len(calls), 3)
