"""Synthetic reference checks. No recordings, devices, accounts or network."""

import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

import preparation
from benchmark import color, phrase
from config import SR
from preparation import metadata, prepare


def spread(x, pan):
    return np.column_stack((x * (1 - pan), x * (1 + pan))) / np.sqrt(2 + 2 * pan**2)


def drums(n, seed=12):
    t = np.arange(n) / SR
    noise = np.random.default_rng(seed).standard_normal(n)
    return (noise * np.exp(-45 * (t % 0.21))).astype("float32")


def si_sdr(y, target):
    """Scale-invariant signal-to-distortion ratio against the known source."""
    fit = target * (np.sum(target * y) / np.sum(target**2))
    return 10 * np.log10(np.sum(fit**2) / np.sum((y - fit) ** 2))


def note(hz):
    freq = np.broadcast_to(hz, (2 * SR,))
    a = 2 * np.pi * np.cumsum(freq) / SR
    return (0.6 * np.sin(a) + 0.25 * np.sin(2 * a) + 0.18 * np.sin(3 * a)).astype("float32")


def separation_sweep():
    """Optional longer benchmark. Run python -m tests.test_preparation --sweep."""
    rng = np.random.default_rng(4130)
    cases = {"focus": [], "harmonic": [], "combined": []}
    for seed in range(10):
        a = color(phrase(871 + seed, seconds=4), low=70 + 3 * seed, high=3500 + 100 * seed)
        b = color(phrase(991 + seed, seconds=4), low=140, high=4600)
        d = 2 * color(drums(len(a), seed), low=180, high=8200)
        pan = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.36, 1))
        target = spread(a, pan)
        duet = target + spread(b, 0)
        for method, source, truth, position in (
            ("focus", duet, target, pan),
            ("harmonic", np.c_[a + d, a + d], np.c_[a, a], 0),
            ("combined", duet + spread(d, 0), target, pan),
        ):
            y, _ = prepare(source, method, position)
            cases[method].append(float(si_sdr(y, truth) - si_sdr(source, truth)))
    return {
        method: dict(
            cases=len(gains),
            improved=sum(gain > 0 for gain in gains),
            minimum_gain_db=round(min(gains), 2),
            median_gain_db=round(float(np.median(gains)), 2),
            maximum_gain_db=round(max(gains), 2),
        )
        for method, gains in cases.items()
    }


class Prepare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = color(phrase(481, seconds=4))
        cls.b = color(phrase(10, seconds=4))
        cls.d = drums(len(cls.a))

    def test_survey_preserves_samples_and_reports_overlapping_parts(self):
        source = spread(self.a, -0.6) + spread(self.b, 0)
        original = source.copy()
        y, r = prepare(source)
        np.testing.assert_array_equal(y, original)
        np.testing.assert_array_equal(source, original)
        json.dumps(r, allow_nan=False)
        self.assertFalse(r["applied"])
        self.assertFalse(r["abstained"])
        self.assertEqual(r["change_db"], 0)
        self.assertEqual(r["original"]["layering"], "possible")
        self.assertFalse(r["original"]["technique"])
        self.assertEqual(r["original"], r["prepared"])
        self.assertEqual(
            {v["channel"] for v in r["views"]}, {"mix", "center", "side", "left", "right"}
        )
        values = [v["score"] for v in r["views"]]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertTrue(any(abs(p["pan"] + 0.6) < 0.06 for p in r["pan_candidates"]))

    def test_focus_matches_requested_position(self):
        for pan in (-1, -0.55, -0.32, 0, 0.42, 0.8, 1):
            with self.subTest(pan=pan):
                target = spread(self.a, pan)
                x = target + spread(self.b, -0.6 if pan == 0 else 0)
                before = si_sdr(x, target)
                y, r = prepare(x, "focus", pan)
                self.assertTrue(r["applied"])
                self.assertFalse(r["abstained"])
                self.assertGreater(si_sdr(y, target) - before, 7)
                self.assertTrue(np.isfinite(y).all())
                self.assertEqual(x.shape, y.shape)
                np.testing.assert_array_equal(x, target + spread(self.b, -0.6 if pan == 0 else 0))

    def test_focus_retains_pitched_source_against_percussion(self):
        target = spread(self.a, -0.65)
        x = target + spread(self.d, 0)
        y, r = prepare(x, "focus", -0.65)
        self.assertAlmostEqual(r["suggested_pan"], -0.65, delta=0.07)
        self.assertGreater(si_sdr(y, target) - si_sdr(x, target), 9)

    def test_combined_multiple_sources_and_wrong_pan(self):
        target = spread(self.a, 0.68)
        x = target + spread(self.b, 0) + spread(self.d, -0.5)
        y, r = prepare(x, "combined", 0.68)
        self.assertTrue(r["applied"])
        self.assertGreater(si_sdr(y, target) - si_sdr(x, target), 8)
        self.assertLess(r["change_db"], 0)
        for method in ("focus", "combined"):
            y, r = prepare(x, method, -1)
            self.assertTrue(r["abstained"])
            np.testing.assert_array_equal(x, y)

    def test_harmonic_mono(self):
        x = self.a + self.d
        y, r = prepare(x, "harmonic")
        self.assertEqual(y.shape, (len(x), 2))
        np.testing.assert_array_equal(y[:, 0], y[:, 1])
        self.assertGreater(si_sdr(y[:, 0], self.a) - si_sdr(x, self.a), 7)
        self.assertGreater(r["prepared"]["harmonic_fraction"], r["original"]["harmonic_fraction"])
        self.assertTrue(any("attack" in s for s in r["warnings"]))
        fallback, flags = prepare(x[:, None], "combined", -0.7)
        np.testing.assert_array_equal(fallback, y)
        self.assertTrue(any("skipped" in s for s in flags["warnings"]))

    def test_no_spatial_information(self):
        a = self.a[:SR]
        for x in (np.c_[a, a], np.c_[a, -a], np.c_[a, 0 * a], spread(a, -0.6)):
            y, r = prepare(x, "focus", -0.6)
            self.assertTrue(r["abstained"])
            self.assertIsNone(r["suggested_pan"])
            self.assertEqual(r["confidence"], "low")
            np.testing.assert_array_equal(y, x)

    def test_negative_controls(self):
        sine = np.sin(2 * np.pi * 440 * np.arange(SR) / SR)
        noise = np.random.default_rng(128).normal(0, 0.1, (SR, 2))
        for x in (np.c_[sine, sine], noise, np.c_[self.d[:SR], self.d[:SR]]):
            for method in ("focus", "harmonic", "combined"):
                y, r = prepare(x, method, 0.5)
                json.dumps(r, allow_nan=False)
                self.assertTrue(r["abstained"])
                self.assertFalse(r["applied"])
                self.assertIsNone(r["suggested_pan"])
                self.assertFalse(r["original"]["technique"])
                np.testing.assert_array_equal(y, x)

    def test_pitch_motion_and_ambiguous_mono_chord(self):
        t = np.arange(2 * SR) / SR
        vibrato = note(330 * 2 ** (0.25 * np.sin(2 * np.pi * 5.2 * t) / 12))
        glide = note(220 * 2 ** (2 * np.clip((t - 0.3) * 4, 0, 1) / 12))
        for x, label in ((glide, "Bend or slide"), (vibrato, "Vibrato")):
            info = prepare(x)[1]["original"]
            self.assertTrue(any(label in s for s in info["technique"]))
        for x in (note(230), note(np.where(t < 0.7, 220, 440))):
            self.assertFalse(prepare(x)[1]["original"]["technique"])
        chord = prepare(note(230) + note(377))[1]
        self.assertEqual(chord["original"]["layering"], "possible")
        self.assertNotEqual(chord["confidence"], "high")

    def test_overlap_add_preserves_edges_and_partial_blocks(self):
        x = np.random.default_rng(10).normal(size=(3 * SR + 217, 2)).astype("float32")
        with patch.object(
            preparation, "_mask", side_effect=lambda z, *args: np.ones_like(z[:, 0].real)
        ):
            y = preparation._filter(x, 0, False)
        np.testing.assert_allclose(x, y, atol=1.5e-6)

    def test_tracker_rounding_at_end_of_excerpt(self):
        x = note(280)
        for extra in range(-4, 5):
            part = x[: 3360 + 720 * 40 + extra]
            y, r = prepare(part)
            self.assertEqual(len(y), len(part))
            self.assertEqual(r["original"]["pitched_fraction"], 1.0)

    def test_bad_arguments(self):
        for x in (np.zeros(SR), np.ones((SR, 3)), np.full(SR, np.inf), np.zeros(400)):
            with self.assertRaises(ValueError):
                prepare(x)
        for opts in (dict(method="auto"), dict(pan=1.01), dict(low=44), dict(pan=float("nan"))):
            with self.assertRaises(ValueError):
                prepare(self.a, **opts)


class Link(unittest.TestCase):
    def test_sanitized_link_roundtrips(self):
        key = "aBcd3f-h_12"
        canonical = f"https://www.youtube.com/watch?v={key}"
        self.assertIsNone(metadata(canonical)["start_s"])
        for prefix, stamp, seconds in (
            ("https://youtu.be/", "?t=1m45s&si=ignore", 105),
            ("m.youtube.com/watch?v=", "&t=02%3A05", 125),
            ("https://www.youtube.com/embed/", "?start=0", 0),
            ("https://www.youtube-nocookie.com/embed/", "?start=90", 90),
            ("http://youtube.com/shorts/", "#t=1h4m2s", 3842),
            ("https://youtube.com/live/", "?t=115.125", 115.125),
            ("music.youtube.com/watch?v=", "&list=omit&time_continue=45", 45),
        ):
            info = metadata(prefix + key + stamp)
            self.assertEqual(
                info, dict(url=f"{canonical}&t={seconds}s", video_id=key, start_s=seconds)
            )
            self.assertEqual(metadata(info["url"]), info)

    def test_invalid_links(self):
        key = "abcdefghijk"
        for value in (
            "https://youtube.com.evil.test/watch?v=" + key,
            "https://youtube.com@evil.test/watch?v=" + key,
            "https://example.test@youtu.be/" + key,
            "ftp://youtu.be/" + key,
            "https://youtu.be/short",
            "https://youtube.com/watch?v=abcdefghijk&v=123456789ab",
            "https://youtu.be/abcdefghijk?t=1&start=2",
            "https://youtu.be/abcdefghijk?t=25h",
            "https://youtu.be/abcdefghijk?t=-1",
            "https://youtu.be/abcdefghijk?t=00:75",
            "https://youtu.be/abcdefghijk?t=",
            "file:///C:/test.mp3",
            None,
        ):
            with self.assertRaises(ValueError):
                metadata(value)


if __name__ == "__main__":
    if sys.argv[1:] == ["--sweep"]:
        print(json.dumps(separation_sweep(), indent=2, allow_nan=False))
    else:
        unittest.main()
