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
            PsgNight("rbd1", "rbd1", "cap", "rbd", np.zeros(10, np.int8), thorax=np.zeros(3000), meta=meta).save(d / "rbd1.npz")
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
