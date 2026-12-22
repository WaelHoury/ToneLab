"""Local guitar calibration, relative listening preferences and explicit tone requests."""

import re
from copy import deepcopy

import numpy as np

import config
from audioio import db, mono
from config import SR
from dsp import balance, clamp, med, rnd, score

# Spectral offsets are interpolated in octave space like the underlying analyzer.
BANDS = (0, 5, 9, 12, 15, 18, 21)
WORDS = {
    "warm": ([0, 1.8, 1, 0.1, -0.4, -1, -1.2], {}),
    "bright": ([-0.8, -1, -0.6, 0, 1, 1.8, 2], {}),
    "dark": ([0, 0.6, 0.4, 0, -1, -2, -2.5], {}),
    "fizz": ([0, 0, 0, 0, 0.2, 2.4, 3], {}),
    "harsh": ([0, 0, 0, 0, 2.3, 1.6, 0.6], {}),
    "edge": ([0, 0, 0, 0.2, 1.5, 1.1, 0], {"edge_db": 1.5}),
    "full": ([1, 2, 1, 0, 0, 0, 0], {}),
    "bass": ([2.2, 1.7, 0.3, 0, 0, 0, 0], {}),
    "mud": ([0.3, 2, 1.8, 0, 0, 0, 0], {}),
    "vocal": ([-0.4, -0.5, 0.4, 2.3, 1, -1, -1], {}),
    "mids": ([0, -0.2, 1.2, 1.8, 0.4, 0, 0], {}),
    "scoop": ([0.4, 0, -1.3, -1.8, -0.4, 0.4, 0], {}),
    "attack": ([0, -0.3, 0, 0, 0.6, 0, 0], {"attack_db": 2, "edge_db": 0.7}),
    "snap": ([0, -0.3, 0, 0.1, 0.7, 0.2, 0], {"attack_db": 2.2, "edge_db": 1}),
    # Smooth describes the tone of a note. It leaves the pick attack alone.
    "smooth": ([0, 0.4, 0.3, 0, -0.7, -1.4, -1.2], {}),
    "soft": ([0, 0.3, 0, 0, -0.4, -0.6, 0], {"attack_db": -1.6, "edge_db": -0.6}),
    "sustain": ([0] * 7, {"tail_db": 2.5, "spread_db": -1}),
    "drive": ([0, 0, 0, 0.2, 0.3, 0.2, 0], {"harmonics_db": 2, "spread_db": -1.5}),
    "clean": ([0] * 7, {"harmonics_db": -2, "spread_db": 1.5}),
    "compressed": ([0] * 7, {"spread_db": -2.5, "attack_db": -1, "tail_db": 1}),
    "open": ([0, 0, 0, 0, 0.4, 0.7, 1], {"spread_db": 1.5}),
}
ALIASES = dict(
    warmer="warm",
    warmth="warm",
    brighter="bright",
    brightness="bright",
    darker="dark",
    fizzy="fizz",
    fizziness="fizz",
    shrill="harsh",
    harshness="harsh",
    treble="bright",
    presence="edge",
    bite="edge",
    thicker="full",
    thick="full",
    fuller="full",
    body="full",
    lows="bass",
    bottom="bass",
    muddy="mud",
    boxy="mud",
    singing="vocal",
    nasal="vocal",
    midrange="mids",
    mid="mids",
    scooped="scoop",
    punch="attack",
    punchy="attack",
    punchier="attack",
    tighter="attack",
    tight="attack",
    softer="soft",
    smoother="smooth",
    smoothness="smooth",
    snappy="snap",
    snappier="snap",
    snappiness="snap",
    plucky="snap",
    pluckier="snap",
    longer="sustain",
    gain="drive",
    distortion="drive",
    saturation="drive",
    dirtier="drive",
    crunch="drive",
    cleaner="clean",
    compression="compressed",
    dynamics="open",
    dynamic="open",
)


def interpret(text=""):
    """Deliberately small grammar. No command execution or online language model."""
    if not isinstance(text, str) or len(text) > 300:
        raise ValueError("Use a tone request of up to 300 characters.")
    spec = np.zeros(22)
    knobs = {}
    used = []
    unknown = []
    text = text.lower().replace("’", "'")
    text = re.sub(
        r"\band\s+(?=(?:(?:a|an|slightly|little|bit|make|it)\s+)*(?:softer|smoother|snappier|tighter|punchier|stronger|sharper|weaker|lighter|warmer|brighter|darker|fuller|thicker|cleaner|dirtier|longer|shorter)\b)",
        "and resetdirection ",
        text,
    )
    text = re.sub(
        r"\b(soft(?:er)?|smooth(?:er)?|snapp(?:y|ier)|tighter|punchier|stronger|sharper|weaker|lighter)\s+(?:pick\s+)?attack\b",
        lambda m: "snap"
        if m[1].startswith("snap")
        else "soft"
        if m[1] in ("weaker", "lighter", "soft", "softer", "smooth", "smoother")
        else "attack",
        text,
    )
    text = re.sub(r"\b(longer|more)\s+sustain\b", "more sustain", text)
    text = re.sub(r"\bshorter\s+sustain\b", "less sustain", text)
    text = re.sub(r"\b(tighter|tighter low)\s+(?:bass|low end|end)\b", "less mud", text)
    tokens = re.findall(r"[a-z']+|[,.;]", text)
    sign = amount = 1
    skip = False
    for i, t in enumerate(tokens):
        if t == "resetdirection":
            sign = amount = 1
            continue
        if t == "and":
            if i + 1 < len(tokens) and tokens[i + 1] in (
                "more",
                "less",
                "raise",
                "add",
                "lower",
                "increase",
                "reduce",
                "boost",
                "tame",
                "cut",
                "decrease",
            ):
                skip = False
            continue
        if t in (",", ";", "but", ".", "with"):
            sign = amount = 1
            skip = False
        elif t in ("keep", "preserve", "unchanged", "same", "leave"):
            skip = True
        elif t in ("less", "tame", "reduce", "lower", "cut", "remove", "without", "decrease"):
            sign = -1
        elif t in ("more", "increase", "boost", "raise", "add", "extra"):
            sign = 1
        elif t in ("not", "no", "don't", "dont", "never", "avoid"):
            skip = True
            unknown.append(t)
        elif t in ("slightly", "little", "bit", "subtle", "touch", "gently"):
            amount = 0.5
        elif t in ("much", "lot", "very", "strong", "really"):
            amount = 1.5
        elif ALIASES.get(t, t) in WORDS and not skip:
            key = ALIASES.get(t, t)
            if t.endswith("er") and i and tokens[i - 1] == "and":
                sign = 1
            gain = sign * amount
            pattern, metrics = WORDS[key]
            spec += gain * np.interp(np.arange(22), BANDS, pattern)
            for k, v in metrics.items():
                knobs[k] = knobs.get(k, 0) + gain * v
            used.append(dict(target=key, amount=gain))
            amount = 1
            if i + 1 >= len(tokens) or tokens[i + 1] != "and":
                sign = 1
        elif (
            t
            not in "i want a an please make it sound sounds feel tone give me this the that my with of pick and to like in end high low just".split()
        ):
            unknown.append(t)
    return dict(
        changes=used,
        unrecognized=unknown,
        spectrum_db=np.round(np.clip(spec, -5, 5), 3).tolist(),
        metrics={k: rnd(clamp(v, -4, 4)) for k, v in knobs.items()},
    )


def listening_profile():
    """One vote per completed session. Contrast the pick against its actual rivals."""
    votes = []
    for f in config.RUNS.glob("*/preference.json"):
        try:
            if f.parent.resolve().parent != config.RUNS.resolve():
                continue
            pref = config.read(f)
            result = config.read(f.parent / "result.json")
            if result.get("id") != f.parent.name:
                continue
            if (f.parent / "state.json").exists() and config.read(f.parent / "state.json").get(
                "status"
            ) != "done":
                continue
            takes = [c for c in result["clips"] if c.get("role") in ("take", "baseline")]
            chosen = next(c for c in takes if c["file"] == pref["file"])
            others = [c for c in takes if c is not chosen]
            if not others:
                continue
            vectors = np.array([c["spectrum"] for c in [chosen, *others]], float)
            if vectors.shape != (len(takes), 22) or not np.isfinite(vectors).all():
                continue
            delta = vectors[0] - np.median(vectors[1:], axis=0)
            delta = np.clip(delta - np.median(delta[5:17]), -4, 4)
            knobs = {}
            for k in ("attack_db", "edge_db", "tail_db", "spread_db", "harmonics_db"):
                vals = [c.get("metrics", {}).get(k) for c in [chosen, *others]]
                if all(type(v) in (float, int) and np.isfinite(v) for v in vals):
                    knobs[k] = clamp(vals[0] - np.median(vals[1:]), -3, 3)
            votes.append((delta, knobs))
        except (
            AttributeError,
            TypeError,
            KeyError,
            ValueError,
            OSError,
            StopIteration,
            OverflowError,
        ):
            continue
    n = len(votes)
    scale = min(n, 5) * 0.10
    spectral = np.median([v[0] for v in votes], axis=0) * scale if n else np.zeros(22)
    changes = {}
    for k in {key for _, knobs in votes for key in knobs}:
        vals = [a[k] for _, a in votes if k in a]
        changes[k] = rnd(np.median(vals) * min(len(vals), 5) * 0.1)
    return dict(
        sessions=n,
        spectrum_db=np.round(spectral, 3).tolist(),
        metrics=changes,
        note="One pick per session. A small relative bias is applied only when requested. A picked take can reflect playing as well as tone.",
    )


def objective_target(d, r, prefs=None):
    target = deepcopy(d)
    for bias in (interpret(r.get("direction", "")), prefs):
        if not bias:
            continue
        target["spectrum"] = np.round(
            np.array(target["spectrum"]) + bias["spectrum_db"], 3
        ).tolist()
        for k, delta in bias["metrics"].items():
            if target["metrics"].get(k) is not None:
                target["metrics"][k] = rnd(target["metrics"][k] + delta)
    if target["metrics"].get("attack_db") is not None:
        target["metrics"]["attack_db"] += float(r.get("attack_bias", 0))
    return target


def dynamics(x, di=None):
    """Fixed 90 ms analysis windows sorted by dry intensity whenever DI is available."""
    a = mono(x)
    src = mono(di) if di is not None and len(di) == len(a) else a
    n = round(SR * 0.09)

    def blocks(z):
        return z[: len(z) // n * n].reshape(-1, n)

    raw, wet = blocks(src), blocks(a)
    if not len(raw):
        return {}
    lvl = db(np.sqrt(np.mean(raw**2, axis=1)))
    active = np.flatnonzero(lvl > max(-108, np.percentile(lvl, 95) - 26))
    measured = src is not a
    if len(active) < 6 or np.ptp(lvl[active]) < 3:
        return dict(
            basis="DI" if measured else "recording",
            groups=[],
            note="Include soft and strong attacks for a response curve.",
        )
    groups = []
    for name, ids in zip(
        ("soft", "medium", "hard"), np.array_split(active[np.argsort(lvl[active])], 3), strict=True
    ):
        sig = wet[np.sort(ids)].ravel()
        if sig.std() < 1e-6:
            return dict(
                groups=[],
                basis="DI" if measured else "recording",
                note="One intensity range was silent.",
            )
        bands = balance(sig)
        groups.append(
            dict(
                name=name,
                blocks=len(ids),
                input_db=med(lvl[ids]),
                output_db=med(db(np.sqrt(np.mean(wet[ids] ** 2, axis=1)))),
                bite_db=rnd(np.mean(bands[14:18])),
                spectrum=np.round(bands, 2).tolist(),
            )
        )
    in_span = groups[-1]["input_db"] - groups[0]["input_db"]
    out_span = groups[-1]["output_db"] - groups[0]["output_db"]
    return dict(
        basis="DI" if measured else "recording",
        groups=groups,
        input_span_db=rnd(in_span),
        output_span_db=rnd(out_span),
        response_ratio=rnd(out_span / in_span) if measured and in_span >= 3 else None,
        note="Relative levels in the recorded performance. Compare aligned exports with unchanged input gain.",
    )


def calibrate(stats, profile, baseline=None):
    m = stats["metrics"]
    g = profile["groups"]
    warnings = []
    if m["peak_db"] >= -0.1:
        warnings.append("Clipped or near clipping. Record a fresh DI.")
    if m["peak_db"] < -40:
        warnings.append("Very low DI level. Check the noise floor.")
    span = rnd(g[-1]["body_db"] - g[0]["body_db"]) if g else None
    if m["picks"] < 9 or span is None or span < 5:
        warnings.append(
            "Play three soft, three normal and three hard notes at a fixed interface gain."
        )
    out = dict(
        usable=not warnings,
        warnings=warnings,
        span_db=span,
        headroom_db=rnd(-m["peak_db"]),
        note="Use the same phrase, tuning and hardware gain across pickup profiles. Suggested trim is never applied automatically.",
    )
    if baseline:
        import app

        b = app.report(app.session(baseline))
        if not b.get("profile") or not b.get("di"):
            raise ValueError("Choose a saved guitar profile as the calibration reference.")
        q = b["profile"]
        pairs = []
        for cur, previous in zip(g, q["groups"], strict=False):
            pairs.append(
                {
                    "name": cur["name"],
                    **{k: rnd(cur[k] - previous[k]) for k in ("body_db", "attack_db", "edge_db")},
                }
            )
        out.update(
            baseline=baseline,
            label=f"{q['guitar']} · {q['pickup']} · {q['volume']}/{q['tone']}",
            changes=pairs,
            warmth_delta_db=rnd(m["warmth_db"] - b["di"]["metrics"]["warmth_db"]),
        )
        if (
            pairs
            and out["usable"]
            and b["di"]["metrics"]["picks"] >= 9
            and -40 <= b["di"]["metrics"]["peak_db"] < -0.1
            and q["groups"][-1]["body_db"] - q["groups"][0]["body_db"] >= 5
        ):
            out["match_trim_db"] = rnd(
                clamp(-np.median([p["body_db"] for p in pairs]), -12, min(9, -1 - m["peak_db"]))
            )
        else:
            warnings.append("Insufficient calibration evidence for a relative trim.")
    return out


def library(
    reference=None, profile=None, query="", focus="balanced", touch="all", limit=60, exact=False
):
    """All compatible settings, with a newer rejection taking priority over stale successes."""
    import app

    if (
        touch not in ("soft", "medium", "hard", "all")
        or focus not in ("balanced", "punch", "sustain")
        or not isinstance(query, str)
        or not 1 <= limit <= 500
    ):
        raise ValueError("Choose a valid intensity, focus and result count.")
    target = app.report(app.session(reference)).get("reference") if reference else None
    if reference and not target:
        raise ValueError("Choose a session with a reference.")
    source = app.report(app.session(profile)).get("profile", {}).get("source") if profile else None
    if profile and not source:
        raise ValueError("Choose a guitar profile.")
    if exact and not source:
        raise ValueError("Choose a guitar profile to filter by DI.")
    variants = config.prints(variants=True)
    found = []
    for (guid, src, rig), row in variants.items():
        f = row["features"]
        nm = f.get("name", guid)
        if not all(word in f"{nm} {guid} {rig}".lower() for word in query.lower().split()):
            continue
        same = src == source if source else None
        if exact and not same:
            continue
        groups = f.get("dynamics", {}).get("groups", [])
        hit = next((v for v in groups if v.get("name") == touch), None)
        if touch != "all" and not hit:
            continue
        loss = None
        if target:
            if hit:
                loss = score(target, {**f, "spectrum": hit["spectrum"]}, focus)["components"][
                    "spectrum"
                ]
            else:
                loss = score(target, f, focus)["error"]
        found.append(
            dict(
                guid=guid,
                name=nm,
                source=src,
                rig=rig,
                status=row["status"],
                same_di=same,
                error=loss,
                intensity=touch,
                dynamics=f.get("dynamics"),
                metrics=f.get("metrics"),
                window=f.get("window"),
                version=f.get("analysis_version", 1),
            )
        )
    found.sort(key=lambda c: (c["same_di"] is False, c["error"] or 0))
    return dict(
        count=len(found),
        items=found[:limit],
        note="Intensity filters rank the spectrum of that group against the whole reference. Full takes use the feature score. Different DIs are provisional.",
    )


def edit_recipe(req, prefs):
    """Apply a stated request directly to the exported rig without fitting away the change."""
    base = {
        "spectrum": [0] * 22,
        "metrics": {k: 0 for k in ("harmonics_db", "spread_db", "attack_db", "edge_db", "tail_db")},
    }
    d = objective_target(base, req, prefs)
    offsets = np.array(d["spectrum"])
    v = d["metrics"]
    gains = [
        rnd(np.clip(np.mean(offsets[i:j]), -6, 6)) for i, j in [(0, 6), (6, 12), (12, 17), (17, 22)]
    ]
    if v["harmonics_db"] < 0:
        raise ValueError(
            "A finished recording cannot be undistorted here. Lower the rig gain or try Match."
        )
    r = dict(
        version=2,
        cab=None,
        eq_db=gains,
        comp=rnd(clamp(max(-v["spread_db"] / 5, v["tail_db"] / 6), 0, 1)),
        attack_db=rnd(clamp(v["attack_db"] + 0.2 * v["edge_db"], -6, 6)),
        drive_db=rnd(clamp(3 * v["harmonics_db"], 0, 12)),
        gain_db=0,
        fx={},
    )
    if not any([*gains, r["comp"], r["attack_db"], r["drive_db"]]):
        raise ValueError("No direct adjustment was recognized. Try 'less fizz' or 'warmer'.")
    return r
