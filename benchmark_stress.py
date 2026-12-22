"""Independent held-out audio evaluation, no host access."""

import json

import numpy as np
from scipy import signal

from config import SR
from dsp import convolve, describe, design_ir, effects, matched_events, score


def tone(y, hp=82, lp=4750):
    return signal.sosfilt(
        signal.butter(3, [hp, lp], fs=SR, btype="bandpass", output="sos"), y
    ).astype("float32")


def audio(style, seed=992, length=11.4):
    rng = np.random.default_rng(seed)
    y = np.zeros(round(length * SR))
    frets = np.array(
        [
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
    )
    i = 0.18
    step = 0
    while i < length - 0.28:
        note = frets[step % len(frets)]
        gap = {"lead": 0.545, "clean": 0.625, "mute": 0.185, "power": 0.375, "sustained": 1.52}[
            style
        ]
        if style in ("lead", "sustained", "clean"):
            gap *= 0.78 + 0.45 * (1 + np.sin(0.71 * step)) / 2
        n = round(i * SR)
        t = np.arange(min(round(gap * SR * 1.25), len(y) - n)) / SR
        chord = {
            "clean": [0, 7],
            "lead": [12],
            "power": [-5, 2, 7],
            "mute": [-5],
            "sustained": [7],
        }[style]
        wave = np.zeros_like(t)
        for offset in chord:
            f = 440 * 2 ** ((note + offset - 69) / 12) * rng.uniform(0.999, 1.001)
            bend = (
                (0.0057 * np.exp(-6 * t) + 0.0013 * np.sin(29 * t))
                if style in ("lead", "sustained")
                else 0.0012 * np.exp(-8 * t)
            )
            phase = 2 * np.pi * f * np.cumsum(1 + bend) / SR
            for j in range(1, 20):
                damping = (j * 0.3 + 1.15) * (7 if style == "mute" else 1)
                wave += (
                    np.sin(phase * j * (1 + 1e-5 * j * j) + rng.uniform(-1, 1))
                    * np.exp(-damping * t)
                    / j**1.06
                )
        wave += rng.standard_normal(len(t)) * np.exp(-250 * t) * 0.26
        wave *= np.clip(t / 0.0012, 0, 1) * np.clip((t[-1] - t) / 0.055, 0, 1)
        y[n : n + len(t)] += wave * rng.uniform(0.36, 0.88)
        i += gap
        step += 1
    return (y * 0.35).astype("float32")


def amp(x, style):
    drive = {"clean": 1, "lead": 2.7, "power": 4.3, "mute": 4.7, "sustained": 3.1}[style]
    return np.tanh(x * drive) * 0.52


def add_delay(y, ms, mix, fb, filtered=False):
    a = y.copy()
    src = tone(y, 180, 2850) if filtered else y.copy()
    for j in range(1, 5):
        d = round(j * SR * ms / 1000)
        a[d:] += src[:-d] * mix * fb ** (j - 1)
    return a


def matches():
    records = []
    for style in ["lead", "clean", "mute", "power", "sustained"]:
        x = audio(style, seed=396)
        ref = tone(amp(x, style))
        for case in ["replay", "replay+lag", "different-performance"]:
            src = audio(style, seed=1098) if case == "different-performance" else x.copy()
            if "lag" in case:
                src = np.r_[np.zeros(round(0.047 * SR)), src][: len(x)]
            a = tone(amp(src, style), 92, 4710) * 0.25
            b = tone(amp(src * 0.40, style), 160, 2590)
            n = round(0.72 * len(x))
            refit = describe(ref[:n])
            refheld = describe(ref[n:])
            row = dict(style=style, case=case)
            for label, y in [("near", a), ("far", b)]:
                fit = describe(y[:n])
                held = describe(y[n:])
                errs = [score(refit, fit)["error"], score(refheld, held)["error"]]
                h, _ = design_ir(refit, fit, 0.85)
                z = convolve(y, h)
                errs.extend(
                    [
                        score(refit, describe(z[:n]))["error"],
                        score(refheld, describe(z[n:]))["error"],
                    ]
                )
                row[label] = errs
                row[label + "_alignment"] = matched_events(ref, y)
            records.append(row)

    return dict(
        cases=len(records),
        closer_rig_wins_fit=sum(r["near"][0] < r["far"][0] for r in records),
        closer_rig_wins_reserved=sum(r["near"][1] < r["far"][1] for r in records),
        shift_input_ms=47,
        shift_detected_ms=[
            (r["near_alignment"] or {}).get("lag_ms") for r in records if r["case"] == "replay+lag"
        ],
    )


def stress():
    results = {}
    for style in ["power", "mute", "lead", "sustained", "clean"]:
        counts = dict(dry=0, false_positives=0, echoes=0, within_1ms=0, abstained=0, wrong=0)
        for seed in range(21, 27):
            x = audio(style, seed=seed, length=10 + 0.1 * seed)
            x = signal.resample_poly(x, seed + 20, 45)
            y = tone(amp(x, style))
            counts["dry"] += 1
            counts["false_positives"] += int(effects(y)["delay"] is not None)
            for ms in [147.2 + seed, 305.6 + seed * 3, 590.2 + seed * 6]:
                v = add_delay(y, ms, 0.09 if ms < 200 else 0.18, 0.31, filtered=ms > 600)
                d = effects(v)["delay"]
                counts["echoes"] += 1
                counts[
                    "abstained"
                    if d is None
                    else "within_1ms"
                    if abs(d["ms"] - ms) <= 1
                    else "wrong"
                ] += 1
        results[style] = counts
    total = {k: sum(r[k] for r in results.values()) for k in counts}
    return dict(echoes=total, details=results, pairwise_ranking=matches())


if __name__ == "__main__":
    print(json.dumps(stress(), indent=2))
