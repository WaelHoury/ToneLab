"""Harder offline checks. The optional codec matrix uses FFmpeg already on PATH."""

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import signal

from audioio import db, load, loudness, mono, wav
from benchmark import color, echo, phrase
from config import SR
from dsp import describe, effects, matched_events, track
from engine import Session


def pitch_sweep():
    freqs = [
        46.25,
        49.0,
        55.0,
        61.735,
        65.41,
        69.30,
        73.42,
        82.407,
        98.0,
        110.0,
        127.8,
        130.81,
        164.81,
        196,
        220,
        246,
        293.66,
        329.63,
        392,
        440,
        523,
        659,
        784,
        880,
        987.77,
        1108.7,
        1174.66,
        1318.51,
        1396.91,
        1567.9,
        1760,
    ]
    rng = np.random.default_rng(116)
    errors = []
    for ratio in [1, 0.2, 0.07]:
        for f in freqs:
            p = 2 * np.pi * f * np.arange(SR) / SR
            y = (
                0.45 * ratio * np.sin(p)
                + 0.25 * np.sin(2 * p)
                + 0.14 * np.sin(3 * p)
                + 0.03 * np.sin(4 * p)
            )
            y = np.tanh(2.2 * y + 0.003 * rng.standard_normal(len(y)))
            values = track(y, 45)
            if values:
                hz = np.median(np.asarray(values)[:, 1])
                errors.append(float(abs(1200 * np.log2(hz / f))))
    return dict(
        cases=len(freqs) * 3,
        hz=[freqs[0], freqs[-1]],
        detections=len(errors),
        within_12_cents=sum(c <= 12 for c in errors),
        median_cents=round(float(np.median(errors)), 3),
        worst_cents=round(float(max(errors)), 3),
    )


def formats(root):
    if not shutil.which("ffmpeg"):
        return dict(skipped="FFmpeg unavailable")
    x = echo(color(phrase(782, seconds=12)) * 0.36, 374)
    tests = []
    for channels in [1, 2]:
        y = x if channels == 1 else np.c_[x, np.roll(0.48 * x, 48)]
        p = root / ("source " + str(channels) + ".wav")
        wav(p, y, True)
        for ext in ["mp3", "m4a", "mp4", "webm", "flac", "opus", "ogg"]:
            target = p.with_suffix("." + ext)
            args = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(p)]
            if ext in ("mp4", "webm"):
                args += ["-f", "lavfi", "-i", "color=c=gray:size=64x64:r=10:d=12"]
            result = subprocess.run(
                [*args, str(target)],
                capture_output=True,
                timeout=45,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            test = dict(channels=channels, format=ext)
            tests.append(test)
            if result.returncode:
                test["skipped"] = "Encoder unavailable"
                continue
            z = load(target, 1.7, 8)
            start = round(1.7 * SR)
            ref = y[start : start + 8 * SR]
            d = effects(z)["delay"] or {}
            lag = matched_events(ref, z)
            test.update(
                decoded_channels=z.shape[1],
                samples=len(z),
                delay_ms=d.get("ms"),
                level_delta_db=round(float(db(mono(z).std() / mono(ref).std())), 3),
                lag_ms=lag["lag_ms"] if lag else None,
            )
    passed = sum(
        t.get("decoded_channels") == t["channels"]
        and t["samples"] == SR * 8
        and abs(t["level_delta_db"]) < 0.6
        and t["lag_ms"] is not None
        and abs(t["lag_ms"]) <= 4
        and t["delay_ms"] is not None
        and abs(t["delay_ms"] - 374) <= 1
        for t in tests
    )
    return dict(cases=len(tests), passed=passed, results=tests)


def batch(root):
    ref = color(phrase(781, 6)) * 0.3
    target = root / "reference.wav"
    wav(target, ref, True)
    takes = []
    for j in range(32):
        p = root / f"take-{j}.wav"
        # Include two extreme gain values and a range of progressively brighter takes.
        x = signal.sosfilt(signal.butter(2, 1800 + j * 300, fs=SR, output="sos"), ref)
        wav(p, x * (0.0001 if j == 0 else 0.015 if j == 1 else 0.85), True)
        takes.append(str(p))
    folder = root / "batch"
    folder.mkdir()
    t = time.perf_counter()
    d = Session(
        dict(task="compare", reference=str(target), wet=takes, seconds=6), folder, lambda *a: None
    ).run()
    elapsed = time.perf_counter() - t
    levels = [loudness(load(folder / c["audition"])) for c in d["clips"]]
    return dict(
        takes=len(takes),
        scores=sum(bool(c.get("held")) for c in d["clips"]),
        matched_spread_lu=round(float(np.ptp(levels)), 5),
        wall_s=round(elapsed, 3),
    )


def long_pass():
    x = color(phrase(900, 8))
    z = np.tile(np.column_stack([x, np.roll(x, 25)]), (23, 1))[: 180 * SR]
    t = time.perf_counter()
    d = describe(z, True)
    effects(z)
    elapsed = time.perf_counter() - t
    return dict(
        seconds=d["metrics"]["seconds"], pitch_frames=len(d["pitch"]), wall_s=round(elapsed, 3)
    )


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        return dict(
            pitch=pitch_sweep(),
            codecs=formats(root),
            max_batch=batch(root),
            long_stereo=long_pass(),
        )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
