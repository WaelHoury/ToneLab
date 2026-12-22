"""Individual picks, fixed-tempo pitch shifts and tone words. All audio is generated."""

import unittest

import numpy as np

import pitch
import strings
from config import SR
from musician import interpret
from tests.synthetic import arpeggio


def hits(found, truth, tolerance=0.025):
    times = np.array([p["time"] for p in found])
    return sum(np.min(abs(times - t)) <= tolerance for t in truth)


class Picks(unittest.TestCase):
    def test_ringing_arpeggios_keep_every_pick(self):
        for count, step, seed in ((36, 0.28, 1), (40, 0.2, 2), (30, 0.36, 3)):
            x, truth = arpeggio(count, step, seed)
            found = strings.picks(x)
            self.assertGreaterEqual(hits(found, truth), count - 1)
            self.assertLessEqual(len(found), count + 2)

    def test_sustained_and_random_sounds_are_not_picks(self):
        t = np.arange(4 * SR) / SR
        steady = sum(np.sin(2 * np.pi * 110 * k * t) / k for k in range(1, 9)) * 0.1
        self.assertLessEqual(len(strings.picks(steady.astype("float32"))), 2)
        noise = np.random.default_rng(3).standard_normal(4 * SR).astype("float32") * 0.1
        self.assertLess(len(strings.picks(noise)), 16)

    def test_notes_carry_pitch_attack_and_ring(self):
        x, truth = arpeggio(24, 0.3, 4)
        d = strings.analyze(x)
        self.assertGreaterEqual(d["picks"], 23)
        self.assertGreater(d["ringing_fraction"], 0.2)
        named = [n for n in d["notes"] if n["hz"]]
        self.assertGreater(len(named), 18)
        self.assertTrue(all(1 <= n["string"] <= 6 for n in named if n["string"]))
        self.assertTrue(any(n["decay_db_s"] is not None and n["decay_db_s"] < 0 for n in named))

    def test_ringing_is_measured_not_assumed(self):
        for ring, low, high in ((True, 0.9, 1), (False, 0, 0.1)):
            with self.subTest(ring=ring):
                x, _ = arpeggio(24, 0.27, 8, ring=ring)
                self.assertTrue(low <= strings.analyze(x)["ringing_fraction"] <= high)
        self.assertEqual(strings.analyze(np.r_[x[:9000], x[:20000] * 0])["ringing_fraction"], 0)


class Matching(unittest.TestCase):
    def setUp(self):
        self.x, self.truth = arpeggio(30, 0.28, 5)
        self.match = strings.PickMatch(self.x, self.x)

    def test_offset_tempo_and_other_tuning_still_pair(self):
        other, _ = arpeggio(30, 0.284, 8, shift=-1)
        late = np.r_[np.zeros(round(0.31 * SR), "float32"), other]
        d = strings.PickMatch(self.x, late).match
        self.assertTrue(d["usable"])
        self.assertGreaterEqual(len(d["pairs"]), 26)
        self.assertAlmostEqual(d["transpose_st"], -1, delta=0.2)

    def test_unrelated_audio_abstains(self):
        noise = np.random.default_rng(1).standard_normal(len(self.x)).astype("float32") * 0.1
        m = strings.PickMatch(self.x, noise)
        self.assertFalse(m.usable)
        self.assertTrue(m.match["reason"])

    def test_each_score_part_follows_its_own_change(self):
        same = self.match.score(self.x * 0.3)
        self.assertLess(same["error"], 0.05)
        t = np.arange(len(self.x)) / SR
        since = np.min(np.where(t[:, None] >= self.truth, t[:, None] - self.truth, 9), axis=1)
        sharp = self.x * (1 + 1.2 * np.exp(-since / 0.012))
        short = self.x * np.where(since > 0.12, 0.35, 1)
        d = self.match.score(sharp.astype("float32"))
        self.assertGreater(d["attack_bias_db"], 1)
        self.assertGreater(d["components"]["attack_db"], 3 * d["components"]["ring_db"])
        d = self.match.score(short.astype("float32"))
        self.assertLess(d["ring_bias_db"], -4)
        self.assertGreater(d["components"]["ring_db"], 4 * d["components"]["attack_db"])

    def test_sections_and_requested_changes(self):
        half = self.match.part(0, 4.5)
        self.assertTrue(half.usable)
        self.assertTrue(all(half.times < 4.3))
        self.assertLess(half.score(self.x[: round(4.5 * SR)])["error"], 0.05)
        self.match.adjust(attack_db=3)
        self.assertAlmostEqual(self.match.score(self.x)["attack_bias_db"], -3, delta=0.3)


class FixedTempo(unittest.TestCase):
    def test_up_and_down_hold_first_middle_and_last_pick(self):
        x, truth = arpeggio(36, 0.28, 6)
        for steps in (1, -1, 4, -4):
            with self.subTest(steps=steps):
                y, _ = pitch.shift(x, steps)
                self.assertEqual(len(y), len(x))
                d = pitch.check(x, y, steps)
                self.assertTrue(d["passed"], d["problems"])
                for place in ("first", "middle", "last"):
                    self.assertLess(abs(d["pick_offset_ms"][place]), 12)
                self.assertLess(abs(d["tempo_drift_ms_per_s"]), 1)
                self.assertLess(abs(d["cents_error"]), 6)
                # Independent of the module's own report.
                self.assertGreaterEqual(hits(strings.picks(y), truth, 0.02), 34)

    def test_a_drifting_file_is_caught(self):
        from scipy import signal

        x, _ = arpeggio(30, 0.28, 7)
        # A plain speed change padded to the old length looks right by duration only.
        fast = signal.resample_poly(x, 17, 18)
        y = np.r_[fast, np.zeros(len(x) - len(fast), "float32")]
        d = pitch.check(x, y, 1)
        self.assertFalse(d["passed"])
        self.assertLess(d["pick_offset_ms"]["last"], -200)
        self.assertGreater(abs(d["tempo_drift_ms_per_s"]), 20)

    def test_stereo_stays_coherent_and_limits_hold(self):
        x, _ = arpeggio(12, 0.3, 2)
        y, _ = pitch.shift(np.column_stack((x, -0.5 * x)), 2)
        np.testing.assert_allclose(y[:, 1], -0.5 * y[:, 0], atol=2e-5)
        for steps in (13, -13, 0):
            with self.assertRaises(ValueError):
                pitch.shift(x, steps)


class Words(unittest.TestCase):
    def test_snap_and_smooth_are_different_requests(self):
        d = interpret("snappy but very smooth tone")
        self.assertEqual(d["unrecognized"], [])
        self.assertEqual([c["target"] for c in d["changes"]], ["snap", "smooth"])
        self.assertGreater(d["metrics"]["attack_db"], 1.5)
        self.assertLess(np.mean(d["spectrum_db"][16:]), -0.5)
        for text in ("snap", "snappier", "snappier pick attack", "more snap", "add snappiness"):
            self.assertGreater(interpret(text)["metrics"]["attack_db"], 1.5, text)
        self.assertLess(interpret("less snappy")["metrics"]["attack_db"], 0)
        self.assertNotIn("attack_db", interpret("smooth and warm")["metrics"])
        for text in ("softer attack", "smoother pick attack", "soft attack"):
            self.assertLess(interpret(text)["metrics"]["attack_db"], 0, text)
        mixed = interpret("softer attack and smoother")
        self.assertLess(mixed["metrics"]["attack_db"], 0)


if __name__ == "__main__":
    unittest.main()
