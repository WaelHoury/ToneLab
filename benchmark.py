"""Reproducible, offline benchmark. No IK files, accounts or training assets."""

import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import signal

from audioio import level_match, load, loudness, wav
from config import SR
from dsp import convolve, describe, design_ir, effects, score, track


def phrase(seed=481, seconds=10, regular=False):
    rng = np.random.default_rng(seed)
    y = np.zeros(round(SR * seconds))
    start = 0.05
    while start < seconds - 0.46:
        t = np.arange(round(SR * 0.46)) / SR
        freq = 440 * 2 ** ((rng.integers(43, 79) - 69) / 12)
        phase = 2 * np.pi * freq * (t + 0.00011 * np.sin(2 * np.pi * 5.2 * t))
        x = sum(
            np.exp(-(2 + j * 0.25) * t) * np.sin(j * phase + rng.uniform(-0.5, 0.5)) / j
            for j in range(1, 20)
        )
        x += rng.standard_normal(len(t)) * 0.27 * np.exp(-120 * t)
        x *= np.minimum(1, t / 0.001) * np.clip((0.46 - t) * 24, 0, 1) * rng.uniform(0.2, 0.8)
        i = round(start * SR)
        y[i : i + len(t)] += x
        start += 0.49 if regular else rng.uniform(0.26, 0.65)
    return (0.6 * np.tanh(1.7 * y)).astype("float32")


def echo(x, ms, mix=0.26, feedback=0.28):
    out = x.copy()
    for k in range(1, 6):
        n = round(SR * ms / 1000 * k)
        out[n:] += x[:-n] * mix * feedback ** (k - 1)
    return out


def color(x, low=96, high=5200):
    return signal.sosfilt(
        signal.butter(3, [low, high], btype="bandpass", fs=SR, output="sos"), x
    ).astype("float32")


def measure():
    t0 = time.perf_counter()
    x = phrase()
    ref = color(x)
    pitch_errors = []
    for f in [82.407, 110, 146.83, 196, 246.94, 329.63, 440, 587.33, 880, 1174.66]:
        t = np.arange(SR) / SR
        z = (
            0.45 * np.sin(2 * np.pi * t * f)
            + 0.25 * np.sin(4 * np.pi * t * f)
            + 0.07 * np.sin(6 * np.pi * t * f)
        )
        h = track(z)
        if not h:
            raise RuntimeError("Pitch tracker missed a test tone.")
        pitch_errors.append(abs(1200 * np.log2(np.median(np.asarray(h)[:, 1]) / f)))
    delays = []
    fp = []
    timings = []
    for seed in range(6):
        y = color(phrase(101 + seed, regular=seed % 2 == 0))
        fp.append(effects(y)["delay"])
        for ms in [115, 242, 374, 516]:
            est = effects(echo(y, ms))["delay"]
            delays.append(abs(est["ms"] - ms) if est else None)
    clean = [d for d in delays if d is not None]
    improvements = []
    for seed in range(4):
        base = phrase(193 + seed)
        i = round(0.72 * len(base))
        target = color(base)
        for low, high in ((170, 2850), (80, 7900), (145, 6400)):
            take = color(base, low, high)
            a, b = describe(target[:i]), describe(take[:i])
            h, _ = design_ir(a, b, 0.9)
            fit = convolve(take, h)
            held = describe(target[i:])
            before = score(held, describe(take[i:]))["error"]
            after = score(held, describe(fit[i:]))["error"]
            improvements.append([before, after])
    a, b = np.array(improvements).T
    with tempfile.TemporaryDirectory() as dirname:
        folder = Path(dirname)
        for i, k in enumerate([1, 0.3, 0.04]):
            wav(folder / f"{i}.wav", ref * k, True)
        outs = level_match(["0.wav", "1.wav", "2.wav"], folder)
        diff = float(np.ptp([loudness(load(folder / z["file"])) for z in outs]))
    for _ in range(5):
        t = time.perf_counter()
        describe(ref, True)
        effects(ref)
        timings.append(time.perf_counter() - t)
    return dict(
        python=platform.python_version(),
        sample_rate_hz=SR,
        known_pitch=dict(
            tones=len(pitch_errors),
            median_abs_cents=round(float(np.median(pitch_errors)), 3),
            worst_abs_cents=round(float(max(pitch_errors)), 3),
        ),
        known_delay=dict(
            n=len(delays),
            detections=len(clean),
            within_1ms=sum(e is not None and e <= 1 for e in delays),
            dry_false_positives=sum(d is not None for d in fp),
            dry_controls=len(fp),
        ),
        ir_fit=dict(
            cases=len(a),
            improved=int(sum(b < a)),
            held_before_mean_db=round(float(a.mean()), 3),
            held_after_mean_db=round(float(b.mean()), 3),
        ),
        matched_loudness_spread_lu=round(diff, 6),
        analysis=dict(
            seconds_of_audio=10,
            passes=5,
            median_wall_ms=round(1000 * float(np.median(timings)), 1),
            realtime_factor=round(float(10 / np.median(timings)), 1),
        ),
        elapsed_s=round(time.perf_counter() - t0, 2),
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
