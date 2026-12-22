"""Reproducible, vendor-free 2.1 accuracy checks. Every part runs in its own process."""

import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PARTS = ("picks", "pitch", "attack", "cabinets", "mono", "single", "dual")


def _hits(found, truth, tolerance=0.025):
    """Each true pick can claim one detection."""
    import numpy as np

    free, n = list(found), 0
    for t in truth:
        if free:
            i = int(np.argmin([abs(v - t) for v in free]))
            if abs(free[i] - t) <= tolerance:
                free.pop(i)
                n += 1
    return n, len(free)


def picks():
    """Known pick times in ringing arpeggios, clean and driven. 2.0 detector for comparison."""
    import numpy as np

    from benchmark import color
    from dsp import mono, transients
    from strings import picks as find
    from tests.synthetic import arpeggio

    d = dict(true_picks=0, found=0, extra=0, v2_0_found=0, v2_0_extra=0)
    for seed, step in enumerate((0.2, 0.24, 0.27, 0.3, 0.33, 0.28, 0.25, 0.36)):
        x, truth = arpeggio(36, step, 20 + seed, bright=0.35 + 0.05 * seed)
        for y in (x, color(np.tanh(6 * x), 110, 4800)):
            new = _hits([p["time"] for p in find(y)], truth)
            old = _hits([e["time"] for e in transients(mono(y))[1]], truth)
            d["true_picks"] += len(truth)
            for key, v in zip(("found", "extra", "v2_0_found", "v2_0_extra"), new + old):
                d[key] += v
    return dict(tolerance_ms=25, recordings=16, **d)


def pitch():
    """Time of the first, middle and last pick after a shift, against the known times."""
    import numpy as np

    from pitch import check, shift
    from strings import picks as find
    from tests.synthetic import arpeggio

    x, truth = arpeggio(48, 0.28, 31)
    rows = []
    for steps in (-5, -3, -1, 1, 3, 5):
        y, _ = shift(x, steps)
        found = np.array([p["time"] for p in find(y)])
        off = [1000 * float(found[np.argmin(abs(found - t))] - t) for t in truth]
        d = check(x, y, steps)
        rows.append(
            dict(
                semitones=steps,
                seconds=round(len(x) / 48000, 2),
                first_ms=round(off[0], 1),
                middle_ms=round(off[len(off) // 2], 1),
                last_ms=round(off[-1], 1),
                found=_hits(found, truth)[0],
                picks=len(truth),
                drift_ms_per_s=d["tempo_drift_ms_per_s"],
                cents_error=d["cents_error"],
                attack_change_db=d["attack_change_db"],
                sustain_change_db=d["sustain_change_db"],
                passed=d["passed"],
            )
        )
    return rows


def attack():
    """Measured attack change on ringing notes for a requested change."""
    from optimizer import render
    from strings import PickMatch
    from tests.synthetic import arpeggio

    x, _ = arpeggio(28, 0.27, 5)
    match = PickMatch(x, x)
    recipe = dict(cab=None, comp=0, drive_db=0, gain_db=0, eq_db=[0] * 4, fx={})

    def measured(db, version):
        y = render(x, dict(recipe, attack_db=db, version=version))
        return match.score(y)["attack_bias_db"]

    return [
        dict(requested_db=db, version_2=measured(db, 2), version_1=measured(db, 1))
        for db in (-4, -2, 2, 4)
    ]


def cabinets():
    """Separate left/right responses against one shared response."""
    import numpy as np

    from dsp import balance, convolve, describe, design_ir
    from stereo import compatibility, design_pair
    from tests.synthetic import _shape, arpeggio

    rng, rows = np.random.default_rng(4), []
    for seed in range(4):
        x, _ = arpeggio(26, 0.27, 40 + seed)
        sides = [
            _shape(x, [(f, float(rng.uniform(-6, 5))) for f in (80, 300, 1200, 3500, 8000)])
            for _ in range(2)
        ]
        ref, base = np.column_stack(sides), x[:, None]
        n = round(0.72 * len(x))

        def error(y, ref=ref, n=n):
            d = [(balance(ref[n:, k]) - balance(y[n:, min(k, y.shape[1] - 1)]))[3:] for k in (0, 1)]
            return round(float(np.mean([np.std(v) for v in d])), 3)

        shared = design_ir(describe(ref[:n]), describe(base[:n]), 1.0)[0]
        pair = convolve(base, design_pair(ref[:n], base[:n], 1.0)[0])
        rows.append(
            dict(
                before_db=error(base),
                shared_db=error(convolve(base, shared)),
                separate_db=error(pair),
                mono_safe=compatibility(pair)["safe"],
            )
        )
    return rows


def mono():
    """Loss of level in mono before and after the smallest repair."""
    import numpy as np

    from stereo import compatibility, correct
    from tests.synthetic import _shape, arpeggio, noise_wide

    x, _ = arpeggio(24, 0.28, 50)
    late = np.r_[np.zeros(23, "float32"), x[:-23]]
    cases = {
        "inverted side": np.column_stack((x, -0.9 * x)),
        "late side": np.column_stack((x, late)),
        "late and inverted": np.column_stack((x, -late)),
        "partly cancelled lows": np.column_stack((x, x - 1.9 * _shape(x, [(90, 0), (250, 0), (500, -40)]))),
        "wide with comb filtering": noise_wide(np.column_stack((x, x))),
    }
    rows = []
    for name, y in cases.items():
        before = compatibility(y)
        fixed, info = correct(y.astype("float32"))
        after = compatibility(fixed)
        rows.append(
            dict(
                case=name,
                loss_db=before["loss_db"],
                worst_band_db=before["worst_band_db"],
                method=info["method"],
                loss_after_db=after["loss_db"],
                worst_band_after_db=after["worst_band_db"],
                safe=after["safe"],
            )
        )
    return rows


def hidden(kind):
    """Recover a hidden AmpliTube-like rig from a different performance through it.

    The simulator, its devices and its amps are invented. true_rig is the error that remains
    with the exact hidden settings, because the reference is another performance.
    """
    import numpy as np

    import audioio
    import chain
    import config
    import engine
    import native
    import rig
    from dsp import CENTERS, minimum_ir
    from tests import synthetic as syn

    config.init()
    syn.install(config.TEMPLATES, config.PRESETS)
    models = [dict(id=k, name=k.title(), target=1) for k in syn.VOICES]
    native.catalog = lambda **_: models
    rig.Host = syn.Plugin
    palette = chain.Palette(config.PRESETS)

    def cabinet(points):
        f, g = zip(*points)
        h = minimum_ir(np.interp(np.log2(CENTERS), np.log2(f), g), True)
        return (h * 0.6 / abs(h).max()).astype("float32")

    left = cabinet([(80, -4), (150, 3), (800, -2), (2500, 3), (5000, -4), (9000, -20)])
    right = cabinet([(80, -6), (200, 0), (800, 1), (2500, 4), (5000, -1), (9000, -14)])

    def tonex(key, gain, *pedals):
        return chain.path(chain.tonex(next(m for m in models if m["id"] == key), gain=gain), pedals)

    pedal = palette.pedal("acoustic-1", Mix=0.7, Body=6, Top=8, BodyType="2", ABC="B")
    paths, irs = [tonex("clean", 3, pedal)], [np.c_[left, right]]
    if kind == "dual":
        paths.append(tonex("lead", 5.5))
        irs.append(0.4 * np.c_[right, left])
    secret = chain.build(dict(paths=paths), palette, irs)
    di, other = syn.arpeggio(36, 0.26, 1)[0], syn.arpeggio(36, 0.26, 9)[0]
    root = Path(config.DATA)
    y = syn.simulate(other, secret)
    audioio.wav(root / "ref.wav", 0.5 * y / abs(y).max(), True)
    audioio.wav(root / "di.wav", di, True)
    job = dict(
        task="match",
        mode="at5",
        allow_plugin=True,
        chain="auto",
        reference=str(root / "ref.wav"),
        di=str(root / "di.wav"),
        models=[m["id"] for m in models],
        seconds=9,
        budget=40,
    )
    s = engine.Session(job, engine.folder_new(), lambda *_: None)
    r = s.run()
    true = s.evaluate(syn.simulate(s.di, secret))
    best = next(c for c in r["clips"] if c["file"] == r["chain"]["selected"])
    start = next(c for c in r["clips"] if c["role"] == "baseline")
    return dict(
        hidden_paths=len(paths),
        chosen_paths=len(r["chain"]["settings"]["paths"]),
        renders=r["chain"]["renders_used"],
        held_start=start["held"]["error"],
        held_result=best["held"]["error"],
        held_true_rig=true["held"]["error"],
        verified=best["verified"],
        confidence=best["confidence"]["level"],
    )


def part(name, folder):
    # Set before the first project import in this process, so no user data is involved.
    os.environ.update(
        TONELAB_HOME=str(Path(folder) / name),
        TONELAB_DATA=str(Path(folder) / name),
        TONELAB_IK=str(Path(folder) / name / "IK"),
    )
    start = time.perf_counter()
    f = globals().get(name)
    return f() if f else hidden(name), round(time.perf_counter() - start, 1)


def run(names=PARTS, workers=4):
    start = time.perf_counter()
    result = {}
    with (
        tempfile.TemporaryDirectory() as folder,
        ProcessPoolExecutor(min(workers, len(names)), max_tasks_per_child=1) as pool,
    ):
        # The slow chain searches start first.
        jobs = {k: pool.submit(part, k, folder) for k in sorted(names, key=PARTS.index)[::-1]}
        for k in names:
            result[k], seconds = jobs[k].result()
            result.setdefault("seconds", {})[k] = seconds
    from config import VERSION

    return dict(
        version=VERSION,
        source="Synthetic phrases and an invented plugin. No recordings or vendor data.",
        **result,
        runtime_s=round(time.perf_counter() - start, 1),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", metavar="part", help="Any of " + ", ".join(PARTS))
    parser.add_argument("--workers", type=int, default=4, help="Processes at once.")
    args = parser.parse_args()
    if set(args.parts) - set(PARTS):
        parser.error("Choose from " + ", ".join(PARTS))
    print(json.dumps(run(args.parts or PARTS, max(1, args.workers)), indent=2, allow_nan=False))
