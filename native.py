"""Explicit, isolated Windows adapter for user-owned TONEX models in AmpliTube."""

import hashlib
import json
import time
from xml.etree import ElementTree as ET

import rig
from audioio import db, wav
from config import SR, catalog
from dsp import clamp, rnd
from musician import dynamics
from stereo import plugin_ir


def refine_space(s, host, x, winners, rounds):
    """Keep actual stock controls and cabinet coupled when testing the wet chain."""
    settings = {}
    if not s.extra_search or not s.fx:
        return settings
    alternatives = [
        dict(delay=0, room=0, chorus=0),
        dict(delay=min(35, s.fx["delay"] * 1.35), room=s.fx["room"] * 0.65),
        dict(room=min(35, s.fx["room"] * 1.35), delay=s.fx["delay"] * 0.65),
        dict(decay=max(0.3, s.fx["decay"] * 0.7), feedback=min(65, s.fx["feedback"] * 1.25)),
        dict(room=s.fx["room"] * 0.55, chorus=min(6, s.fx["chorus"] * 1.5)),
    ]
    for j in range(rounds):
        i = j % len(winners)
        loss, m, p, h = winners[i]
        step = j // len(winners)
        if step > len(alternatives):
            break
        # A manually supplied effect value is locked.
        delta = alternatives[step - 1] if step else {}
        fx = dict(s.fx, **{k: v for k, v in delta.items() if k not in s.r})
        s.note(f"Testing space and repeats · {m['name']}", 0.78 + 0.015 * j / rounds)
        try:
            y = host.render(x, rig.build(m, p, h, fx))
            if rig.gain_only(x, y):
                raise rig.Rejected("Only DI gain changed during effect search.")
            fit = s.objective(y)
            s.trials.append(
                dict(name=m["name"], id=m["id"], params=dict(p, **fx), phase="space", fit=fit)
            )
            if m["id"] not in settings or fit["error"] + 0.005 < loss:
                winners[i] = (fit["error"], m, p, h)
                settings[m["id"]] = fx
        except (rig.Rejected, ValueError) as exc:
            s.warnings.append(str(exc))
    return settings


def run_native(s):
    if s.r.get("base_preset"):
        from refinement import run

        return run(s)
    if s.r.get("chain"):
        from chainfit import run_chain

        return run_chain(s)
    wanted = list(dict.fromkeys(s.r.get("models", [])))
    if not wanted:
        raise ValueError("Select TONEX amp models from the library.")
    models = {m["id"]: m for m in catalog(amps=True)}
    matching = s.task == "match"
    # Exclude stale selections and cabless captures before opening any vendor code.
    # A model skipped for the chosen task has not failed an audio or recall test.
    eligible = []
    for key in wanted:
        m = models.get(key)
        if m is None or m["target"] not in (1, 2, 3, 4):
            s.excluded.append(
                dict(name=str(key), reason="Missing or incompatible TONEX amp model.")
            )
        elif m["target"] in (1, 2) and (not matching or not s.r.get("custom_ir", True)):
            s.excluded.append(
                dict(name=m["name"], reason="Amp-only model requires cabinet fitting in Match.")
            )
        else:
            eligible.append(m)
    s.result.update(
        models_requested=len(wanted), models_checked=0, models_passed=0, plugin_passes=0
    )
    if not eligible:
        s.warnings.append("No compatible models selected. AmpliTube was not opened.")
        return
    if matching:
        s.target()
    x = s.split(s.di)[0] if matching else s.di
    # Audition a loud, active stretch for catalog scans. Preserve the recorded level.
    window_start = 0
    if s.task == "scan" and len(x) > 6 * SR:
        starts = sorted({*range(0, len(x) - 6 * SR + 1, 3 * SR), len(x) - 6 * SR})
        window_start = max(starts, key=lambda j: float(x[j : j + 6 * SR].std()))
        x = x[window_start : window_start + 6 * SR]
    if x.std() < 1e-6:
        raise ValueError("No active DI in the test window. Adjust DI start before scanning.")
    excerpt = hashlib.sha256(x.tobytes()).hexdigest()[:16]
    window = dict(start_s=rnd(window_start / SR), seconds=rnd(len(x) / SR), source=excerpt)
    s.result["model_window"] = window
    s.note("Opening AmpliTube offline. A cold start can take several minutes.", 0.09)
    t = time.perf_counter()
    host = s.open_host()
    s.timings["plugin_init_s"] = rnd(time.perf_counter() - t)
    t = time.perf_counter()
    base = dict(
        gain=s.opt("gain", 4.5),
        trim=s.opt("trim", 0),
        bass=5.0,
        mid=5.0,
        treble=5.0,
        presence=5.0,
        comp=False,
        output=0.0,
    )
    pick = s.r.get("pickup", "Neck")
    title = s.result["title"]
    valid = []

    def record(m, p, y, phase="model", ir=None):
        if s.task != "scan" and rig.gain_only(x, y):
            raise rig.Rejected("Only DI gain changed. Check for a bypassed model.")
        try:
            d = s.desc(y)
            fit = s.objective(y, d) if matching else None
        except ValueError as exc:
            raise rig.Rejected("Unusable model response. " + str(exc)) from exc
        entry = dict(
            name=m["name"], id=m["id"], params=p, phase=phase, fit=fit, metrics=d["metrics"]
        )
        s.trials.append(entry)
        if phase in ("model", "sweep") and ir is None:
            # A fitted cabinet is target-dependent. Do not mix it into the
            # catalog as if it were the sound of the unmodified model.
            bypass = rig.gain_only(x, y)
            if bypass:
                s.warnings.append(m["name"] + " only changed DI gain. Check for a bypassed model.")
            s.stage(
                m,
                s.fingerprint,
                json.dumps(dict(p, window=window), sort_keys=True),
                "check gain" if bypass else "rendered",
                dict(
                    d, name=m["name"], window=window, full_di=s.fingerprint, dynamics=dynamics(y, x)
                ),
            )
        return (fit["error"] if fit else 0, m, p, ir)

    def reject(m, err):
        s.excluded.append({"name": m["name"], "reason": str(err)})
        s.stage(
            m,
            s.fingerprint,
            json.dumps(dict(base, window=window), sort_keys=True),
            "rejected",
            dict(name=m["name"], reason=str(err)),
        )

    for i, m in enumerate(eligible):
        s.note(f"Testing {i + 1}/{len(eligible)} · {m['name']}", 0.13 + 0.28 * i / len(eligible))
        try:
            if m["target"] in (1, 2):
                raw = host.stable(x, rig.build(m, dict(base, raw=True)))
                if rig.gain_only(x, raw):
                    raise rig.Rejected("Cabless amp only changed DI gain.")
                ir, _ = s.cabinet(raw, s.desc(raw), s.opt("strength", 0.85), True)
                ir = plugin_ir(ir)
            else:
                ir = None
            y = host.stable(x, rig.build(m, base, ir))
            valid.append(record(m, base, y, ir=ir))
            if s.task == "scan" and len(valid) <= 12:
                clip = s.add(m["name"], y, model=m["id"])
                clip["dynamics"] = s.pending[-1][-1]["dynamics"]
            if s.task == "scan" and s.r.get("sweep") and s.pending[-1][3] == "rendered":
                for v in (max(0, base["gain"] - 2), min(10, base["gain"] + 2)):
                    if v == base["gain"]:
                        continue
                    s.check_cancel()
                    try:
                        option = dict(base, gain=v)
                        extra = host.stable(x, rig.build(m, option))
                        record(m, option, extra, "sweep")
                    except rig.Rejected as e:
                        s.excluded.append(
                            dict(name=m["name"], stage="sweep", reason=f"Gain {v:g} · {e}")
                        )
        except rig.Rejected as e:
            reject(m, e)
    s.timings["model_scan_s"] = rnd(time.perf_counter() - t)
    s.result.update(
        models_passed=len(valid),
        initial_models_passed=len(valid),
        verified_presets=0,
        models_checked=len(eligible),
        plugin_passes=host.n,
    )
    if not valid:
        s.warnings.append(
            "No repeatable, enabled models were returned. No preset created. Check your licenses or use exported audio."
        )
        return
    if s.task == "scan":
        return
    winners = sorted(valid, key=lambda a: a[0])[: 3 if matching else 32]
    if len(winners) < len(valid) and not matching:
        s.warnings.append(
            "Rendering the first 32 verified models. Start another batch for the rest."
        )
    baseline_held = None
    spaces = {}
    if matching:
        budget = int(s.opt("budget", 12))
        first = winners[0]
        s.result["baseline_model"] = first[1]["name"]
        # Alternate between controls for each contender. Only a strictly better fit replaces it.
        moves = [
            ("gain", -1.7),
            ("gain", 1.6),
            ("presence", -1.8),
            ("presence", 1.8),
            ("mid", 1.5),
            ("mid", -1.5),
            ("comp", 1),
            ("bass", -1.6),
            ("treble", 1.5),
            ("treble", -1.5),
            ("bass", 1.4),
        ]
        room_trials = min(6 * len(winners), budget // 3) if s.extra_search and s.fx else 0
        if room_trials < 2 * len(winners):
            room_trials = 0
        for j in range(budget - room_trials):
            idx = j % len(winners)
            loss, m, p, h = winners[idx]
            step = j // len(winners)
            key, delta = moves[step % len(moves)]
            value = (
                not p[key]
                if key == "comp"
                else clamp(p[key] + delta * 0.55 ** (step // len(moves)), 0, 10)
            )
            trial = {**p, key: value}
            if s.extra_search and step % 4 == 2:
                trial.update(
                    gain=clamp(p["gain"] + (1 if step % 8 == 2 else -1), 0, 10),
                    bass=clamp(p["bass"] - 0.8, 0, 10),
                    mid=clamp(p["mid"] + 0.9, 0, 10),
                )
            s.note(
                f"Refining {j + 1}/{budget} · {m['name']} · {key}", 0.43 + 0.26 * j / max(1, budget)
            )
            try:
                y = host.render(x, rig.build(m, trial, h))
                candidate = record(m, trial, y, "controls", h)
                if candidate[0] + 0.005 < loss:
                    winners[idx] = candidate
            except rig.Rejected as e:
                s.warnings.append(str(e))
        if s.r.get("custom_ir", True):
            for i, (_, m, p, _) in enumerate(winners):
                s.note(
                    "Testing a replacement cabinet · " + m["name"], 0.70 + 0.08 * i / len(winners)
                )
                try:
                    raw = host.render(x, rig.build(m, dict(p, raw=True)))
                    if rig.gain_only(x, raw):
                        raise rig.Rejected("Cabless amp only changed DI gain.")
                    source = s.desc(raw)
                    for amt in [s.opt("strength", 0.85) * 0.65, s.opt("strength", 0.85)]:
                        s.check_cancel()
                        impulse, _ = s.cabinet(raw, source, amt, True)
                        impulse = plugin_ir(impulse)
                        y = host.render(x, rig.build(m, p, impulse))
                        candidate = record(m, p, y, "cabinet", impulse)
                        if candidate[0] + 0.005 < winners[i][0]:
                            winners[i] = candidate
                except rig.Rejected as e:
                    s.warnings.append(str(e))
        spaces = refine_space(s, host, x, winners, room_trials)
        winners.sort(key=lambda t: t[0])
        # Only now render the test phrase, including the original unoptimized contender.
        try:
            original = host.stable(s.di, rig.build(first[1], first[2], first[3]))
            d = s.add(first[1]["name"] + " · starting rig", original, "baseline")
            d.update(s.evaluate(original))
            baseline_held = d.get("held")
        except rig.Rejected as e:
            s.warnings.append("Baseline unavailable. " + str(e))
    for j, (selection_error, m, p, h) in enumerate(winners, 1):
        s.note(f"Checking preset recall {j}/{len(winners)}", 0.80 + 0.12 * (j - 1) / len(winners))
        try:
            p = dict(p)
            fx = spaces.get(m["id"], s.fx)
            r = rig.build(m, p, h, fx, title, pick)
            z = host.render(s.di, r)
            # Attenuate the preset itself before saving. Listening normalization is independent.
            p["output"] = rnd(min(0, -6 - db(abs(z).max())))
            r = rig.build(m, p, h, fx, title, pick)
            name = f"ToneLab-{j:02}.at5p"
            tmp = s.folder / (name + ".tmp")
            try:
                rig.save_preset(r, tmp)
                # Check the exact serialized file, including its final output level.
                preset = tmp.read_bytes()
                z = host.stable(s.di, ET.fromstring(preset), ceiling=0.94)
                if rig.gain_only(s.di, z):
                    raise rig.Rejected("Final recall only changed DI gain.")
                if matching:
                    check = s.split(z)[0]
                    if check.std() < 1e-6:
                        raise rig.Rejected("Silent fitting audio on final recall.")
                    try:
                        s.objective(check)
                    except ValueError as exc:
                        raise rig.Rejected("Unusable final recall. " + str(exc)) from exc
                tmp.replace(s.folder / name)
            finally:
                tmp.unlink(missing_ok=True)
            d = s.add(m["name"], z, preset=name, model=m["id"])
            d.update(params=p, fx=fx, verified=True, digest=hashlib.sha256(preset).hexdigest())
            if h is not None:
                d["ir"] = f"Cabinet-{j:02}.wav"
                wav(s.folder / d["ir"], h, True)
            if matching:
                d.update(s.evaluate(z), selection_error=selection_error)
                if (
                    d.get("held")
                    and baseline_held
                    and d["held"]["error"] > baseline_held["error"] + 0.005
                ):
                    s.warnings.append(
                        m["name"]
                        + " scored worse than the starting rig on the reserved passage. Compare the baseline."
                    )
                elif (
                    d.get("held") and d.get("fit") and d["held"]["error"] > d["fit"]["error"] + 1.5
                ):
                    s.warnings.append(m["name"] + " generalizes poorly. Compare another passage.")
        except rig.Rejected as e:
            s.excluded.append(
                {"name": m["name"], "stage": "preset", "reason": "Final preset · " + str(e)}
            )
    s.result["verified_presets"] = sum(bool(c.get("verified")) for c in s.clips)
    s.result["plugin_passes"] = host.n
    if not any(d.get("verified") for d in s.clips):
        s.warnings.append("No final preset passed verification.")
