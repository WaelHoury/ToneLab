"""Reproducible, vendor-free 2.0 accuracy checks. Optional private mono or stereo DI."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from alignment import aligned
from audioio import load, mono, wav
from benchmark import color, phrase
from benchmark_real import evaluate
from config import SR, VERSION, dump
from dsp import describe, rnd, score
from optimizer import optimize, render
from tests.test_preparation import separation_sweep


def check_di(path):
    x = mono(load(path, 0, 50))
    if len(x) < 8 * SR:
        raise ValueError("Provide at least eight seconds of playing.")
    variants = [
        color(np.tanh(x * 3), 105, 4650),
        color(np.tanh(x * 2.8), 115, 4520),
        color(np.tanh(x * 7), 215, 3150),
        color(x, 80, 7200),
    ]
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        for k, y in enumerate(variants):
            wav(folder / f"{k}.wav", y, True)
        cases = []
        for i in range(len(x) // (8 * SR)):
            if np.std(x[8 * i * SR : 8 * (i + 1) * SR]) < 1e-5:
                continue
            order = np.roll([1, 2, 3], -(i % 3)).tolist()

            def item(k, offset=i):
                return dict(file=f"{k}.wav", start=8 * offset)

            cases.append(
                dict(
                    reference=item(0),
                    takes=[item(k) for k in order],
                    expected=order.index(1),
                    seconds=8,
                )
            )
        if not cases:
            raise ValueError("No active 8-second sections.")
        dump(folder / "suite.json", dict(cases=cases))
        return evaluate(folder / "suite.json")


def run():
    t = time.perf_counter()
    offset = []
    chains = []
    for seed in range(193, 196):
        x = phrase(seed, 5)
        reference = color(x, 96, 5400)
        source = color(x, 220, 2600)[:, None]
        delayed = np.pad(source, ((round(0.047 * SR), 0), (0, 0)))[: len(source)]
        aligned_pair = aligned(reference, delayed)
        n = round(0.72 * len(source))
        target = describe(reference[:n])

        def objective(y, t=target):
            return score(t, describe(y))["error"]

        start = time.perf_counter()
        recipe, log = optimize(source[:n], objective, hints=target, budget=24)
        full = render(source, recipe)
        elapsed = time.perf_counter() - start
        check = describe(reference[n:])
        before = score(check, describe(source[n:]))["error"]
        after = score(check, describe(full[n:]))["error"]
        chains.append(
            dict(seed=seed, trials=len(log), before=before, after=after, seconds=rnd(elapsed))
        )
        offset.append(
            dict(
                seed=seed,
                lag_ms=aligned_pair["lag_ms"],
                matched=aligned_pair["matched"],
                reliable=aligned_pair["reliable"],
            )
        )
    isolation = separation_sweep()
    return dict(
        version=VERSION,
        source="Synthetic phrases, known filters and 47 ms offset",
        alignment=offset,
        optimization=chains,
        separation=isolation,
        runtime_s=rnd(time.perf_counter() - t),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--di",
        help="Optional local recording. Generate a controlled contrast per eight-second passage.",
    )
    args = parser.parse_args()
    print(json.dumps(check_di(args.di) if args.di else run(), indent=2, allow_nan=False))
