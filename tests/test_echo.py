"""Synthetic dry controls and known echoes, independent of any recorded audio."""

import unittest

import numpy as np
from scipy import signal

from config import SR
from dsp import effects


def riff(seed, chord=False, seconds=9.51):
    """Regular distorted chords or palm-muted playing, including high pick noise."""
    rng = np.random.default_rng(seed)
    pitches = [
        45,
        52,
        55,
        50,
        53,
        60,
        55,
        52,
        44,
        55,
        52,
        50,
        45,
        57,
        65,
        57,
        50,
        57,
        68,
        64,
        69,
        67,
        62,
        52,
        55,
        45,
        52,
        55,
        64,
    ]
    gap = 0.375 if chord else 0.185
    track = np.zeros(round(seconds * SR))
    start = 0.18
    step = 0
    while start < seconds - 0.28:
        n = round(start * SR)
        t = np.arange(min(round(gap * SR * 1.25), len(track) - n)) / SR
        note = np.zeros_like(t)
        for offset in [-5, 2, 7] if chord else [-5]:
            pitch = pitches[step % len(pitches)] + offset
            hz = 440 * 2 ** ((pitch - 69) / 12) * rng.uniform(0.999, 1.001)
            phase = 2 * np.pi * hz * np.cumsum(1 + 0.0012 * np.exp(-8 * t)) / SR
            for h in range(1, 20):
                decay = (0.3 * h + 1.15) * (1 if chord else 7)
                note += (
                    np.sin(phase * h * (1 + 1e-5 * h * h) + rng.uniform(-1, 1))
                    * np.exp(-decay * t)
                    / h**1.06
                )
        note += rng.standard_normal(len(t)) * np.exp(-250 * t) * 0.26
        note *= np.clip(t / 0.0012, 0, 1) * np.clip((t[-1] - t) / 0.055, 0, 1)
        track[n : n + len(note)] += note * rng.uniform(0.36, 0.88)
        start += gap
        step += 1
    driven = np.tanh((track * 0.35).astype("float32") * (4.3 if chord else 4.7)) * 0.52
    cab = signal.butter(3, [82, 4750], fs=SR, btype="bandpass", output="sos")
    return signal.sosfilt(cab, driven).astype("float32")


def repeat(x, ms, mix):
    wet = x.copy()
    for k in range(1, 5):
        i = round(ms * SR * k / 1000)
        wet[i:] += x[:-i] * mix * 0.2 ** (k - 1)
    return wet


class EchoTests(unittest.TestCase):
    def test_dry_beats_and_chord_harmonics_are_not_delays(self):
        for seed, chord in [(101, False), (103, False), (105, False), (101, True), (102, True)]:
            with self.subTest(seed=seed, chord=chord):
                self.assertIsNone(effects(riff(seed, chord))["delay"])

    def test_weak_repeat_beside_stronger_beat_harmonics(self):
        x = riff(992, seconds=11.4)
        d = effects(repeat(x, 617, 0.08))["delay"]
        self.assertIsNotNone(d)
        self.assertAlmostEqual(d["ms"], 617, delta=1)
        self.assertEqual(d["confidence"], "tentative")
        self.assertGreaterEqual(d["agreeing_bands"], 4)

    def test_broadband_repeat_is_strong(self):
        x = riff(992, chord=True, seconds=11.4)
        d = effects(repeat(x, 312.5, 0.28))["delay"]
        self.assertIsNotNone(d)
        self.assertAlmostEqual(d["ms"], 312.5, delta=1)
        self.assertEqual(d["confidence"], "strong")
        self.assertGreaterEqual(d["agreeing_windows"], 3)

    def test_short_or_tonal_passages_are_inconclusive(self):
        self.assertIsNone(effects(riff(21, seconds=3))["delay"])
        sine = np.sin(2 * np.pi * 220 * np.arange(6 * SR) / SR)
        self.assertIsNone(effects(sine)["delay"])


if __name__ == "__main__":
    unittest.main()
