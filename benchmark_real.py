"""Replay a private reference benchmark from ordinary local recordings, without a plugin."""

import json
import time
from pathlib import Path

import numpy as np

from alignment import aligned, regions
from audioio import load, wav
from config import VERSION, read
from dsp import describe, rnd, score
from studio import part


def evaluate(path):
    path = Path(path).resolve()
    suite = read(path)
    cases = suite["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 128:
        raise ValueError("Supply 1–128 cases.")
    started = time.perf_counter()
    reports = []
    for i, case in enumerate(cases, 1):
        inputs = case["takes"]
        expected = case.get("expected")
        if (
            not isinstance(inputs, list)
            or not 2 <= len(inputs) <= 32
            or (
                expected is not None
                and (type(expected) is not int or expected < 0 or expected >= len(inputs))
            )
        ):
            raise ValueError("Supply 2–32 takes and an optional zero-based expected index.")
        sec = float(case.get("seconds", 20))
        low = float(case.get("low", 69))

        def audio(item, sec=sec):
            if isinstance(item, str):
                item = {"file": item}
            return load(
                path.parent / item["file"], item.get("start", 0), sec, item.get("channel", "mix")
            )

        ref = audio(case["reference"])
        frames = min([len(ref), *[len(audio(item)) for item in inputs]])
        spans = regions(case["passages"], frames) if case.get("passages") else None
        if not spans:
            from config import SR

            spans = [
                dict(name="Evaluation", start=0, take_start=0, seconds=frames / SR, role="held")
            ]
        targets = [describe(part(ref, p, "start"), low=low) for p in spans]
        results = []
        for idx, item in enumerate(inputs):
            x = audio(item)[:frames]
            details = []
            for target, p in zip(targets, spans, strict=True):
                loss = score(target, describe(part(x, p, "take_start"), low=low))
                details.append(dict(name=p["name"], role=p["role"], error=loss["error"]))
            mean = rnd(np.mean([r["error"] for r in details if r["role"] == "held"]))
            pair = aligned(ref[:frames], x, low)
            results.append(
                dict(
                    index=idx,
                    error=mean,
                    passages=details,
                    matched=pair["matched"],
                    reliable=pair["reliable"],
                    pitch_mae_cents=pair["pitch_mae_cents"],
                    attack_mae_db=pair["attack_mae_db"],
                )
            )
        ranking = sorted(results, key=lambda v: v["error"])
        margin = rnd(ranking[1]["error"] - ranking[0]["error"])
        winner = ranking[0]["index"] if margin > 0 else None
        reports.append(
            dict(
                case=i,
                winner=winner,
                margin=margin,
                ranking=ranking,
                expected=expected,
                correct=winner == expected if expected is not None else None,
            )
        )
    labeled = [c for c in reports if c["expected"] is not None]
    return dict(
        version=VERSION,
        cases=reports,
        labeled=len(labeled),
        correct=sum(c["correct"] for c in labeled),
        seconds=rnd(time.perf_counter() - started),
        note="Unmodified recorded takes. Lower score is closer. Only labeled cases count. Ties are inconclusive. Use a fresh recording to test generalization.",
    )


def demo(folder):
    """Generate an original practice phrase, two exports and a tiny reproducible case."""
    from benchmark import color, echo, phrase

    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    di = phrase(938, 8)
    base = color(di, 110, 4400) * 0.46
    ref = echo(base, 322, 0.20)
    other = color(np.tanh(di * 6), 225, 2400) * 0.36
    for name, x in (("DI", di * 0.5), ("Target", ref), ("Ribbon", base), ("Drive", other)):
        wav(folder / (name + ".wav"), x, True)
    case = dict(
        reference="Target.wav",
        takes=["Ribbon.wav", "Drive.wav"],
        expected=0,
        seconds=8,
        passages=[
            dict(name="Opening", start=0, seconds=4, role="fit"),
            dict(name="Ending", start=4.5, seconds=3.5, role="held"),
        ],
    )
    file = folder / "suite.json"
    file.write_text(json.dumps(dict(cases=[case]), indent=2), encoding="utf-8")
    return dict(
        task="compare",
        title="Studio demo",
        align=True,
        reference=str(folder / "Target.wav"),
        wet=[str(folder / k) for k in case["takes"]],
        seconds=8,
        passages=case["passages"],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.suite), indent=2, allow_nan=False))
