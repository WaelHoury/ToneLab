"""Tools for the operator. Survey a passage, shortlist measured models and make a listening reel."""

import sqlite3
from pathlib import Path

import numpy as np
import soundfile as sf

from audioio import load, wav
from config import SR, catalog, dump, prints, read
from dsp import describe, effects, rnd, score


def stamp(value):
    out = 0
    for part in str(value).split(":"):
        v = float(part)
        if v < 0 or not np.isfinite(v):
            raise ValueError("Invalid timestamp")
        out = out * 60 + v
    return out


def survey(source, start, seconds, low, output):
    """Provide comparable excerpts. High single-note coverage isn't proof of source identity."""
    if not 45 <= low <= 350:
        raise ValueError("Choose a pitch floor between 45 and 350 Hz.")
    folder = Path(output).resolve()
    a = load(source, stamp(start), seconds)
    folder.mkdir(exist_ok=False, parents=True)
    signals = {"mix": a}
    if a.shape[1] == 2 and np.std(a[:, 0] - a[:, 1]) > 1e-6:
        signals.update(
            left=a[:, 0], right=a[:, 1], center=a.mean(axis=1), side=(a[:, 0] - a[:, 1]) / 2
        )
    result = []
    for k, x in signals.items():
        if np.std(x) < 1e-6:
            continue
        d = describe(x, True, low)
        times = np.array([p[0] for p in d["pitch"]])
        picks = np.array([p["time"] for p in d["events"]])
        regions = []
        dur = len(x) / SR
        span = min(4, dur)
        for t in np.arange(0, dur - span + 0.001, 1.0):
            valid = (times >= t) & (times < t + span)
            attacks = np.sum((picks >= t) & (picks < t + span))
            coverage = rnd(min(1.0, valid.sum() * 0.015 / span))
            regions.append(
                dict(
                    start_s=rnd(t + stamp(start)),
                    duration_s=rnd(span),
                    pitch_coverage=coverage,
                    picks=int(attacks),
                    priority=rnd(0.8 * coverage + 0.2 * min(1.0, attacks / 5)),
                )
            )
        best = []
        for r in sorted(regions, key=lambda r: -r["priority"]):
            if all(abs(r["start_s"] - q["start_s"]) >= span for q in best):
                best.append(r)
            if len(best) == 3:
                break
        p = folder / (k + ".wav")
        wav(p, x, True)
        result.append(
            dict(
                channel=k,
                file=str(p),
                level_db=d["metrics"]["level_db"],
                picks=d["metrics"]["picks"],
                pitched_fraction=d["metrics"]["pitched_fraction"],
                sections=best,
                echo=effects(x)["delay"],
            )
        )
    from audioio import level_match

    for row, o in zip(
        result, level_match([Path(v["file"]).name for v in result], folder), strict=True
    ):
        row["preview"] = str(folder / o["file"])
    report = dict(
        passage=str(source),
        start=stamp(start),
        channels=result,
        note="Check these equal-loudness previews by ear. A rhythm part, vocal or bass can also have stable pitch. The side channel cancels centered content.",
    )
    dump(folder / "survey.json", report)
    return report


def shortlist(folder, focus, limit, query="", profile=None):
    """Use fingerprints. Keep untested metadata suggestions out of measured scores."""
    if not 1 <= limit <= 100:
        raise ValueError("Use a shortlist length between 1 and 100.")
    d = read(folder / "result.json")
    target = d.get("reference")
    if target is None:
        raise ValueError("Start with a reference analysis session.")
    try:
        meta = {m["id"]: m for m in catalog(query, amps=True)}
    except (OSError, RuntimeError, sqlite3.Error):
        if query:
            raise
        meta = {}
    candidates = []
    source = None
    if profile:
        prof = read(profile / "result.json").get("profile")
        if not prof:
            raise ValueError("Choose a guitar profile session.")
        source = prof["source"]
    raw = prints(source)
    for key, row in raw.items():
        f = row["features"]
        if (
            row["status"] not in ("imported", "rendered")
            or "spectrum" not in f
            or (query and key not in meta)
        ):
            continue
        loss = score(target, f, focus)
        candidates.append(
            dict(
                guid=key,
                name=f.get("name", key),
                status=row["status"],
                same_di=(row["source"] == source) if source else None,
                window=f.get("window"),
                rig=row["rig"],
                mixed_version=f.get("analysis_version", 1) != target.get("analysis_version", 1),
                at5_candidate=key in meta,
                **loss,
            )
        )
    candidates.sort(key=lambda c: (c["same_di"] == False, c["error"]))
    untested = [
        dict(guid=k, name=m["name"], amp=m["amp"], category=m["category"])
        for k, m in meta.items()
        if k not in raw
    ]
    note = "Cross-performance measurements are provisional. Reamp finalists with the same unaltered DI. Untested items are metadata matches only."
    if any(c["mixed_version"] for c in candidates[:limit]):
        note += " Different analysis versions detected. Harmonics were omitted in those comparisons. Reanalyze finalists together before judging."
    return dict(measured=candidates[:limit], untested=untested[:limit] if query else [], note=note)


def reel(folder, seconds=4):
    """Concatenate matched candidates in order, never the source reference or DI."""
    if not 0.5 <= seconds <= 12:
        raise ValueError("Use an excerpt length from 0.5 to 12 seconds.")
    d = read(folder / "result.json")
    clips = [c for c in d["clips"] if c["role"] in ("take", "baseline")][:6]
    if len(clips) < 2:
        raise ValueError("A reel needs at least two candidates.")
    length = min(sf.info(folder / c["audition"]).frames for c in clips)
    n = min(round(seconds * SR), length)
    bounds = sorted(set([0, (length - n) // 2, length - n])) if length >= 3 * n else [0]
    # Keep a rest in one take if the others are playing. If every take is
    # resting skip the whole group. Fall back to an interior phrase.
    fallback = [*range(0, length - n + 1, max(1, n // 2)), length - n]
    segments = []
    cue = []
    offset = 0
    for i, start in enumerate([*bounds, *fallback]):
        if i >= len(bounds) and segments:
            break
        group = [
            sf.read(folder / c["audition"], start=start, frames=n, dtype="float32", always_2d=True)[
                0
            ]
            for c in clips
        ]
        if not any(x.std() > 1e-6 for x in group):
            continue
        for clip, y in zip(clips, group, strict=True):
            k = min(len(y) // 4, 960)
            y[:k] *= np.linspace(0, 1, k)[:, None]
            y[-k:] *= np.linspace(1, 0, k)[:, None]
            cue.append(dict(at=rnd(offset / SR), phrase=rnd(start / SR), take=clip["name"]))
            gap = np.zeros((round(0.35 * SR), 2), dtype="float32")
            segments.extend([y, gap])
            offset += len(y) + len(gap)
    if not segments:
        raise ValueError("No active shared section for a listening reel.")
    out = folder / "Audition.wav"
    wav(out, np.concatenate(segments[:-1]))
    report = dict(file=str(out), order=cue)
    dump(folder / "Audition.json", report)
    return report
