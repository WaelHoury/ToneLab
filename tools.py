"""Standalone jobs on finished recordings: pitch preview and mono repair."""

from pathlib import Path

import numpy as np

import pitch
import stereo
from audioio import load
from dsp import rnd


def _takes(s):
    for i, path in enumerate(s.r["wet"]):
        name = s.label(i, path, Path(path).stem)
        s.note("Reading " + name, 0.1 + 0.7 * i / len(s.r["wet"]))
        try:
            yield i, name, load(path, s.opt("wet_start", 0), s.seconds)
        except ValueError as exc:
            _exclude(s, name, exc)


def _exclude(s, name, exc):
    if len(s.r["wet"]) == 1:
        raise exc
    s.excluded.append(dict(name=name, reason=str(exc)))


def _checked(s, count):
    """A result about no recordings at all is a failure, never a pass."""
    if not count:
        raise ValueError(
            "No usable takes remain. "
            + " ".join(f"{v['name']}: {v['reason']}" for v in s.excluded)
        )
    return dict(takes_requested=len(s.r["wet"]), takes_checked=count)


def _difference(s, reference, x):
    """Tuning of a take against the reference, from its paired picks."""
    from strings import PickMatch

    m = PickMatch(reference, x, s.low)
    d = m.match
    if not m.usable or d["transpose_st"] is None or d["pitch_agreement"] < 0.5:
        raise ValueError(
            "Could not compare the tuning. Set semitones yourself. " + (d["reason"] or "")
        )
    return d


def run_pitch(s):
    reference = None
    if s.r.get("reference"):
        reference = load(s.r["reference"], s.opt("start", 0), s.seconds, s.r.get("channel", "mix"))
        s.add("Reference", reference, "reference")
    rows, unchanged = [], []
    for _, name, x in _takes(s):
        s.check_cancel()
        steps = s.r.get("semitones")
        detected = None
        try:
            if steps is None:
                detected = _difference(s, reference, x)
                steps = -round(detected["transpose_st"])
                if not steps:
                    s.warnings.append(name + " is already in the tuning of the reference.")
                    s.add(name, x, "baseline")
                    unchanged.append(name)
                    continue
            s.note(f"Shifting {name} by {steps:+g} semitones", 0.5)
            y, report = pitch.shift(x, steps, s.low)
            s.check_cancel()
            verified = pitch.check(x, y, steps, s.low)
        except ValueError as exc:
            _exclude(s, name, exc)
            continue
        s.add(name + " · original", x, "baseline")
        clip = s.add(f"{name} · {steps:+g} st", y)
        clip["pitch"] = dict(verified, semitones=steps, detected=None)
        if detected:
            clip["pitch"]["detected"] = {
                k: detected[k] for k in ("transpose_st", "confidence", "pitch_agreement")
            }
        clip["pitch"]["method"] = report
        rows.append(dict(name=name, file=clip["file"], **clip["pitch"]))
        s.warnings.extend(f"{name} · {p}" for p in verified["problems"])
    s.result["pitch"] = dict(
        takes=rows,
        unchanged=unchanged,
        **_checked(s, len(rows) + len(unchanged)),
        passed=all(r["passed"] for r in rows),
        note="Every pick keeps its original time. Offsets are measured at the first, middle and "
        "last pick of the finished file. Use this to preview a tuning. For recording, retune "
        "the guitar.",
    )


def run_mono(s):
    rows = []
    for _, name, x in _takes(s):
        s.check_cancel()
        if x.ndim == 1 or x.shape[1] == 1 or np.array_equal(x[:, 0], x[:, 1]):
            s.add(name, x, "baseline")
            rows.append(dict(name=name, applied=False, method="unchanged", verdict="mono"))
            continue
        fix = s.r.get("mono_safe", True)
        if fix:
            y, d = stereo.correct(x)
        else:
            before = stereo.compatibility(x)
            y, d = x, dict(applied=False, method="report only", before=before, after=before)
        clip = s.add(name + (" · original" if d["applied"] else ""), x, "baseline")
        row = dict(name=name, file=clip["file"], verdict=d["before"]["verdict"], **d)
        if d["applied"]:
            out = s.add(name + " · mono safe", y)
            row["corrected_file"] = out["file"]
            row["gain_in_mono_db"] = rnd(d["after"]["loss_db"] - d["before"]["loss_db"])
            for label, v in (("before", x), ("after", y)):
                total = v.mean(1, keepdims=True)
                if total.std() > 1e-4 * v.std():
                    s.add(f"{name} · mono sum {label}", total, "original")
                else:
                    s.warnings.append(f"{name} was silent in mono before the correction.")
            if not d["after"]["safe"]:
                s.warnings.append(
                    f"{name} · Some cancellation remains. " + " ".join(d["after"]["issues"])
                )
        elif not d["before"]["safe"]:
            s.warnings.append(f"{name} · " + " ".join(d["before"]["issues"]))
        rows.append(row)
    s.result["mono"] = dict(
        takes=rows,
        **_checked(s, len(rows)),
        safe=all((r.get("after") or {}).get("safe", True) for r in rows),
        note="Loss compares the mono sum with the stereo energy. Unrelated channels lose 3 dB, "
        "which is normal width. More than that is cancellation.",
    )
