"""Synthetic, independent note schedules. No recordings or audio devices."""

import json
import unittest

import numpy as np

from alignment import aligned, regions
from config import SR

NOTES = np.array([52, 55, 57, 55, 60, 62, 60, 64, 67, 67, 69])
STARTS = np.arange(len(NOTES)) * 0.5 + 0.120


def performance(
    notes=NOTES,
    times=STARTS,
    *,
    duration=0.375,
    cents=0.0,
    bends=None,
    second=0.29,
    decay=2.2,
    attack=1.0,
    seed=1,
):
    x = np.zeros(round((max(times) + duration + 0.1) * SR), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for k, (midi, on) in enumerate(zip(notes, times, strict=True)):
        t = np.arange(round(SR * duration)) / SR
        bend = (bends or {}).get(k, 0) * np.clip((t / duration - 0.26) / 0.46, 0, 1)
        f = 440 * 2 ** ((midi - 69 + cents * 0.01 + bend) / 12)
        a = 2 * np.pi * np.cumsum(f) / SR
        y = np.sin(a) + second * np.sin(2 * a + 0.2) + 0.18 * np.sin(3 * a - 0.45)
        y += 0.06 * np.sin(4 * a) + 0.12 * rng.normal(size=len(t)) * np.exp(-220 * t)
        env = np.minimum(1, t / 0.001) * np.clip((duration - t) / 0.018, 0, 1) * np.exp(-decay * t)
        env[t < 0.026] *= attack
        i = round(on * SR)
        x[i : i + len(t)] += 0.32 * y * env
    return x


class Alignment(unittest.TestCase):
    def test_jitter_drift_skips_and_bends(self):
        x = performance(bends={3: 2, 7: -1})
        # Skip A3, insert an unrelated G5, play 4% slower and start 117 ms late.
        times = STARTS * 1.04 + 0.117
        notes = np.insert(np.delete(NOTES, 2), 5, 79)
        times = np.insert(np.delete(times, 2), 5, times[5] + 0.3)
        times += np.random.default_rng(42).normal(0, 0.01, len(times))
        y = performance(
            notes,
            times,
            second=0.2,
            attack=1.2,
            decay=3,
            cents=11,
            bends={2: 1.6, 7: -0.55},
            seed=3,
        )
        a = aligned(x, y)
        json.dumps(a, allow_nan=False)
        self.assertTrue(a["reliable"], a["reason"])
        self.assertEqual(a["matched"], 10)
        self.assertAlmostEqual(a["coverage"], 10 / 11, places=3)
        self.assertAlmostEqual(a["lag_ms"], 117, delta=9)
        self.assertAlmostEqual(a["drift_ms_per_s"], 40, delta=4)
        self.assertLess(a["timing_mae_ms"], 16)
        self.assertAlmostEqual(a["pitch_mae_cents"], 11, delta=3)
        rows = a["rows"]
        np.testing.assert_allclose(
            [r["reference_s"] for r in rows], np.delete(STARTS, 2), atol=0.01
        )
        np.testing.assert_allclose([r["take_s"] for r in rows], np.delete(times, 5), atol=0.01)
        self.assertAlmostEqual(rows[2]["bend_delta_cents"], -40, delta=7)
        self.assertAlmostEqual(rows[6]["bend_delta_cents"], 45, delta=7)
        self.assertTrue(all(r["note"] == r["take_note"] for r in rows))

    def test_missing_first_of_two_repeated_notes(self):
        y = performance(np.delete(NOTES, 8), np.delete(STARTS, 8) * 1.04 + 0.117)
        a = aligned(performance(), y)
        self.assertEqual(a["matched"], 10)
        self.assertAlmostEqual(a["rows"][-2]["reference_s"], STARTS[9], delta=0.01)

    def test_changing_tempo_and_repeated_pitches(self):
        notes = np.tile(NOTES, 2)
        t = 0.15 + np.arange(len(notes)) * 0.50
        times = 1.03 * t + 0.18 + 0.33 * np.sin(t * 0.92)
        x = performance(notes, t, duration=0.30)
        y = performance(notes, times, duration=0.30, seed=7)
        a = aligned(x, y)
        self.assertEqual(a["matched"], len(notes))
        np.testing.assert_allclose([r["take_s"] for r in a["rows"]], times, atol=0.01)
        # A local pairing must not erase the deviations from the global tempo.
        self.assertGreater(a["timing_mae_ms"], 100)

    def test_legato_without_discrete_picks(self):
        notes = np.array([45, 48, 50, 53, 55, 57, 58, 60, 62, 64, 65, 68])
        starts = np.arange(len(notes)) * 0.5 + 0.15
        freq = np.repeat(440 * 2 ** ((notes - 69) / 12), SR // 2)
        continuous = np.sin(2 * np.pi * np.cumsum(freq) / SR)
        a = aligned(performance(notes, starts), continuous)
        self.assertEqual(a["matched"], len(notes))
        self.assertAlmostEqual(a["lag_ms"], -150, delta=8)
        self.assertIsNone(a["attack_mae_db"])

    def test_deviations_are_signed_and_level_independent(self):
        x = performance()
        y = performance(second=0.07, attack=1.6, decay=4.2, cents=19, seed=5)
        a = aligned(x, 0.13 * y)
        self.assertEqual(a["matched"], len(NOTES))
        self.assertGreater(a["timbre_mae_db"], 3)
        self.assertTrue(all(r["attack_delta_db"] > 3 for r in a["rows"]))
        self.assertTrue(all(r["sustain_delta_db"] < -2 for r in a["rows"]))
        self.assertTrue(all(r["pitch_delta_cents"] > 15 for r in a["rows"]))
        stereo = np.column_stack((x, -x))
        original = stereo.copy()
        b = aligned(stereo, np.column_stack((x * 0, 0.125 * x)))
        np.testing.assert_array_equal(stereo, original)
        self.assertTrue(b["reliable"])
        for key in ("pitch_mae_cents", "timbre_mae_db", "attack_mae_db", "sustain_mae_db"):
            self.assertLess(b[key], 0.01)

    def test_short_notes_cannot_measure_sustain(self):
        a = aligned(performance(), performance(duration=0.145))
        self.assertEqual(a["matched"], len(NOTES))
        self.assertIsNone(a["sustain_mae_db"])
        self.assertTrue(all(r["sustain_delta_db"] is None for r in a["rows"]))
        self.assertIsNotNone(a["attack_mae_db"])

    def test_abstain_on_ambiguous_audio(self):
        x = performance()
        for y in (
            np.zeros(SR),
            np.ones(SR),
            np.full(SR, np.nan),
            np.random.default_rng(154).normal(size=SR * 2),
            x[:SR],
            performance(NOTES[::-1]),
            performance(NOTES + 12),
        ):
            a = aligned(x, y)
            self.assertFalse(a["reliable"])
            self.assertTrue(a["reason"])
            self.assertEqual(a["rows"], [])
            self.assertIsNone(a["timbre_mae_db"])
            json.dumps(a, allow_nan=False)
        for y in (
            performance(np.full_like(NOTES, 50)),
            x + performance(NOTES + 3),
            x + performance(NOTES + 7),
        ):
            self.assertFalse(aligned(y, y)["reliable"])


class Passages(unittest.TestCase):
    def setUp(self):
        self.a = dict(name="  Verse ", start=0, take_start=1.25, seconds=1.25, role="fit")
        self.b = dict(name="Solo", start=1.25, take_start=0, seconds=1.25, role="held")

    def test_separate_timelines_and_adjacent_windows(self):
        spec = [self.a, self.b]
        self.assertEqual(regions(spec, 3 * SR), [dict(self.a, name="Verse"), self.b])
        self.assertEqual(self.a["name"], "  Verse ")
        a = regions(
            [dict(start=0.000019, seconds=0.5, role="fit"), dict(self.b, take_start=1.25)], 3 * SR
        )
        self.assertEqual(a[0]["start"], 1 / SR)
        self.assertEqual(a[0]["take_start"], a[0]["start"])
        self.assertEqual(a[0]["name"], "Passage 1")
        json.dumps(a, allow_nan=False)

    def test_overlaps_on_either_timeline_and_bad_input(self):
        for spec in (None, {}, [], [self.a], [None, self.b], [self.a] * 13):
            with self.assertRaises(ValueError):
                regions(spec, 3 * SR)
        for override in (
            dict(start=1 / SR),
            dict(take_start=1.25 - 1 / SR),
            dict(start=2),
            dict(take_start=2),
            dict(start=-0.1),
            dict(seconds=True),
            dict(seconds=0.49),
            dict(role="held"),
            dict(role="train"),
            dict(name="SOLO"),
            dict(name=" "),
            dict(start=float("nan")),
            dict(seconds=float("inf")),
            dict(take_start=None),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                regions([dict(self.a, **override), self.b], 3 * SR)
