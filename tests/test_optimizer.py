"""Offline search tests using generated audio and analytic signal controls."""

import json
import unittest
from copy import deepcopy

import numpy as np
from scipy import signal

from benchmark import color, phrase
from config import SR
from dsp import describe, score
from optimizer import cabinet_ir, optimize, render


def unit(x):
    return x / np.sqrt(np.mean(x.astype(np.float64) ** 2))


def distance(reference):
    def objective(y):
        return np.mean((unit(y) - unit(reference)) ** 2)

    return objective


class OfflineSearch(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(0, 0.13, (SR // 2, 1)).astype(np.float32)
        self.a = np.array([1.0, 0.51, 0.16], np.float32)
        self.b = np.array([1.0, -0.47, 0.11], np.float32)
        self.mics = [("cone", self.a), ("edge", np.pad(-self.b, (17, 0)))]
        self.fx = dict(delay=16, ms=111, feedback=30, room=9, decay=0.4, chorus=1.5, rate=1.1)

    def test_select_known_cab_and_reject_substituted_ir(self):
        target = signal.lfilter(self.a, [1.0], self.x, axis=0)
        mics = list(reversed(self.mics))
        recipe, log = optimize(self.x, distance(target), impulses=mics, budget=3)
        self.assertEqual(recipe["cab"]["labels"], ["cone"])
        self.assertIsNone(recipe["cab"]["b"])
        self.assertLess(log[1]["error"], 1e-10)
        self.assertTrue(all(r["recipe"]["cab"] for r in log))
        np.testing.assert_allclose(unit(render(self.x, recipe, mics)), unit(target), atol=3e-6)
        for changed in ([], self.mics, [mics[0], ("cone", self.a * 2)]):
            with self.assertRaises(ValueError):
                render(self.x, recipe, changed)

    def test_relative_polarity_delay_and_optimal_pair(self):
        # A separately constructed equal mix. One capture is 17 samples late and inverted.
        h = self.a / np.linalg.norm(self.a) + self.b / np.linalg.norm(self.b)
        h = np.pad(h / np.linalg.norm(h), (17, 0))
        target = signal.lfilter(h, [1.0], self.x, axis=0)
        for mics in (self.mics, list(reversed(self.mics))):
            recipe, log = optimize(self.x, distance(target), impulses=mics, budget=3)
            self.assertEqual(recipe["cab"]["mix"], 0.5)
            self.assertEqual(abs(recipe["cab"]["shift"]), 17)
            self.assertEqual(recipe["cab"]["polarity"], -1)
            self.assertLess(log[2]["error"], 1e-10)
            np.testing.assert_allclose(cabinet_ir(recipe, mics)[:, 0], h, atol=2e-6)
            np.testing.assert_allclose(unit(render(self.x, recipe, mics)), unit(target), atol=4e-6)

    def test_stereo_channels_and_inverse_copy_do_not_cancel(self):
        stereo = np.column_stack((self.a, self.a * 0.24))
        mics = [("one", stereo), ("two", -stereo)]
        _, log = optimize(self.x[:, 0], lambda y: 1, impulses=mics, budget=3)
        blend = log[-1]["recipe"]
        y = render(self.x, blend, mics)
        self.assertEqual(y.shape, (len(self.x), 2))
        self.assertGreater(y.std(), 0.05)
        np.testing.assert_allclose(y[:, 1], 0.24 * y[:, 0], atol=2e-6)
        # A mono IR must keep a stereo source stereo.
        x = np.column_stack([self.x, -self.x])
        single, _ = optimize(x, lambda y: 1, impulses=self.mics[:1], budget=1)
        y = render(x, single, self.mics[:1])
        np.testing.assert_allclose(y[:, 0], -y[:, 1], atol=1e-6)

    def test_holdout_improves_on_independently_filtered_phrase(self):
        raw = phrase(193, 5)
        ref = color(raw)
        take = color(raw, 170, 2850)
        cut = round(0.72 * len(ref))
        training = describe(ref[:cut])

        def loss(y):
            self.assertEqual(len(y), cut)
            return score(training, describe(y))["error"]

        best, log = optimize(take[:cut], loss, hints=training, budget=13)
        self.assertLess(min(r["error"] for r in log), 0.85 * log[0]["error"])
        y = render(take, best)
        held = describe(ref[cut:])
        before = score(held, describe(take[cut:]))["error"]
        after = score(held, describe(y[cut:]))["error"]
        self.assertLess(after, 0.9 * before)
        self.assertIsNone(cabinet_ir(best, []))

    def test_echo_train_matches_requested_time_level_and_feedback(self):
        x = np.zeros((SR, 1), np.float32)
        x[100] = 0.6
        y = x.copy()
        lag = round(SR * 0.097)
        for k in range(1, (len(x) - 101) // lag + 1):
            y[100 + k * lag] = 0.6 * 0.25 * 0.42 ** (k - 1)
        recipe, log = optimize(
            x,
            distance(y),
            budget=4,
            fx=dict(ms=97, delay=25, feedback=42),
        )
        self.assertEqual(recipe["fx"]["ms"], 97)
        self.assertLess(log[1]["error"], 1e-10)
        out = render(x, recipe)
        np.testing.assert_allclose(out / out[100], y / y[100], atol=1e-6)

    def test_reverb_predelay_decay_and_chorus_motion(self):
        x = np.zeros((SR, 1), np.float32)
        x[0] = 0.55
        baseline, _ = optimize(x, lambda y: 0, budget=1)
        recipe = dict(baseline, fx=dict(room=15, decay=0.5))
        y = render(x, recipe)
        self.assertEqual(y.shape, (SR, 2))
        self.assertLess(np.max(abs(y[1 : round(SR * 0.017)])), 1e-6)
        self.assertGreater(y[900:2400].std(), y[12000:13500].std() * 10)
        self.assertGreater((y[:, 0] - y[:, 1]).std(), 1e-5)
        np.testing.assert_array_equal(y, render(x, json.loads(json.dumps(recipe))))
        x = 0.24 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)
        y = render(x, dict(baseline, fx=dict(chorus=3, rate=1.7)))
        self.assertEqual(y.shape, (len(x), 2))
        self.assertGreater(np.std(y[:, 0] - y[:, 1]), 0.005)
        np.testing.assert_allclose(y[:500, 0], x[:500], atol=1e-7)

    def test_journal_resume_is_identical_and_skips_completed_objectives(self):
        opts = dict(impulses=self.mics, fx=self.fx, seed=82, budget=29)
        cost = distance(np.roll(self.x, 17, axis=0))
        journal = []
        with self.assertRaises(InterruptedError):
            optimize(
                self.x,
                cost,
                checkpoint=journal.append,
                cancel=lambda: len(journal) >= 16,
                **opts,
            )
        saved = json.loads(json.dumps(journal, allow_nan=False))
        later = []
        restored, log = optimize(
            self.x,
            lambda y: later.append(1) or cost(y),
            resume=saved,
            **opts,
        )
        expected, full = optimize(self.x, cost, **opts)
        self.assertEqual(len(later), 13)
        self.assertEqual(log, full)
        self.assertEqual(restored, expected)
        self.assertEqual(saved, journal)
        np.testing.assert_array_equal(
            render(self.x, restored, self.mics),
            render(self.x, expected, self.mics),
        )
        for stale in (dict(seed=83), dict(fx={}), dict(impulses=list(reversed(self.mics)))):
            with self.assertRaises(ValueError):
                optimize(self.x, cost, resume=saved, **(opts | stale))
        saved[0]["recipe"]["drive_db"] = 20
        with self.assertRaises(ValueError):
            optimize(self.x, cost, resume=saved, **opts)

    def test_level_matched_trials_dynamics_and_dry_control(self):
        original = self.x.copy()
        levels, updates = [], []

        def objective(y):
            levels.append(np.sqrt(np.mean(y * y, dtype=np.float64)))
            return np.mean((y - original) ** 2)

        best, log = optimize(
            self.x,
            objective,
            budget=23,
            progress=lambda message, p: updates.append(p),
        )
        self.assertEqual(len(levels), 23)
        self.assertLess(np.ptp(levels), 1e-7)
        self.assertEqual(best, log[0]["recipe"])
        self.assertEqual(updates[-1], 1)
        self.assertEqual(updates, sorted(updates))
        np.testing.assert_array_equal(self.x, original)
        np.testing.assert_array_equal(render(self.x, best), original)
        for stage in ("drive", "compression", "attack", "tone", "joint refinement"):
            trial = next(row for row in log if row["stage"] == stage)
            self.assertGreater(trial["error"], 1e-8)
            self.assertFalse(trial["recipe"]["fx"])

    def test_no_gain_recalibration_from_later_samples(self):
        settings = dict(delay=19, ms=82, feedback=30, chorus=2)
        _, log = optimize(self.x, lambda y: 0, fx=settings, budget=2)
        recipe = log[1]["recipe"]
        full = np.vstack([self.x, self.x * 8])
        np.testing.assert_array_equal(
            render(self.x, recipe),
            render(full, recipe)[: len(self.x)],
        )

    def test_numeric_rms_ties_keep_the_control_at_maximum_budget(self):
        x = self.x[:12000]
        best, log = optimize(
            x,
            lambda y: -np.sqrt(np.mean(y * y)),
            budget=120,
            impulses=self.mics,
            fx=self.fx,
        )
        self.assertEqual(len(log), 120)
        self.assertEqual(best, log[0]["recipe"])
        self.assertLess(np.ptp([r["error"] for r in log]), 1e-6)
        self.assertTrue(any(row["stage"] == "joint refinement" for row in log))
        json.dumps(log, allow_nan=False)

    def test_ir_tail_survives_internal_render_boundary(self):
        x = np.zeros(13 * SR, np.float32)
        x[200] = 0.3
        x[12 * SR - 1] = 0.4
        ir = np.zeros((128, 2), np.float32)
        ir[0, 0] = 1
        ir[54, 1] = -0.5
        mics = [("stereo", ir)]
        recipe, _ = optimize(x[:SR], lambda y: 1, impulses=mics, budget=1)
        y = render(x, recipe, mics)
        self.assertEqual(y.shape, (len(x), 2))
        first = y[12 * SR - 1, 0]
        self.assertGreater(first, 0.1)
        self.assertAlmostEqual(y[12 * SR + 53, 1], -0.5 * first, places=5)

    def test_bad_trials_are_recorded_and_never_chosen(self):
        def results():
            yield np.nan
            yield float("inf")
            yield 1.0
            raise ValueError("Unmeasurable trial")

        errors = results()
        best, log = optimize(self.x, lambda y: next(errors), budget=4)
        self.assertEqual(best, log[2]["recipe"])
        self.assertEqual([r["error"] for r in log], [None, None, 1.0, None])
        self.assertIn("Unmeasurable", log[3]["reason"])
        json.dumps(log, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "No usable"):
            optimize(self.x, lambda y: np.nan, budget=3)
        with self.assertRaisesRegex(ValueError, "numeric error"):
            optimize(self.x, lambda y: None, budget=3)

    def test_invalid_budget_samples_and_saved_controls(self):
        for budget in (True, 1.2, 0, 121):
            with self.assertRaises(ValueError):
                optimize(self.x, lambda y: 0, budget=budget)
        for x in (np.zeros(SR), np.ones((100, 3)), np.full(120, np.nan)):
            with self.assertRaises(ValueError):
                optimize(x, lambda y: 0, budget=1)
        for h in (np.zeros(12), np.full(20, np.inf), np.ones(2 * SR + 1)):
            with self.assertRaises(ValueError):
                optimize(self.x, lambda y: 0, impulses=[("invalid", h)], budget=1)
        recipe, _ = optimize(self.x, lambda y: 0, budget=1)
        for changes in (
            dict(comp=1.1),
            dict(drive_db=-8),
            dict(eq_db=[0, 0, 0, 15]),
            dict(fx=dict(decay=100)),
            dict(gain_db=float("nan")),
            dict(version=0),
        ):
            with self.assertRaises(ValueError):
                render(self.x, deepcopy(recipe) | changes)

    def test_recipes_from_2_0_keep_their_sound(self):
        x = phrase(7, 3)[:, None].astype("float32") * 0.4
        old = dict(
            version=1, cab=None, comp=0.4, attack_db=3, drive_db=0, gain_db=-2, eq_db=[0] * 4, fx={}
        )
        # The published 2.0 formula, written out here so later changes cannot move it.
        power = np.mean(x * x, axis=1)

        def follow(seconds):
            a = np.exp(-1 / (48000 * seconds))
            return signal.lfilter([1 - a], [1, -a], power).astype("float32")

        fast, slow = follow(0.003), follow(0.055)
        over = np.maximum(0, 10 * np.log10(1e-12 + 0.22 * fast + 0.78 * slow) + 20)
        edge = np.clip((fast - slow) / (fast + slow + 1e-9), 0, 1)
        want = x * 10 ** ((3 * edge - 0.8 * 0.4 * over) / 20)[:, None] * 10 ** (-2 / 20)
        np.testing.assert_allclose(render(x, old), want, atol=2e-6)
        new = render(x, dict(old, version=2))
        self.assertGreater(np.max(abs(new - want)), 1e-3)
        with self.assertRaises(ValueError):
            render(x, dict(old, version=3))


if __name__ == "__main__":
    unittest.main()
