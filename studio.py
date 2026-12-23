"""ToneLab 2.0 additions to a Session. All fit choices are made on training audio only."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from audioio import local_audio, wav
from config import SR, VERSION, dump, read, safe
from dsp import combine, design_ir, rnd, score
from musician import interpret, listening_profile, objective_target


PICK_WEIGHT = 0.35  # share of a score that comes from individual picks, when they pair
RINGING = 0.6  # Share of picks that start while the previous note still sounds.


def validate(r):
    from refinement import validate_precision

    validate_precision(r)
    task = r["task"]
    mode = r.get("mode", "audio")
    for key in ("align", "search", "use_preferences", "sweep", "retouch"):
        if key in r and type(r[key]) is not bool:
            raise ValueError(key + " needs true or false.")
    if r.get("sweep") and (task != "scan" or mode != "at5"):
        raise ValueError("Gain sweep is for selected model scans only.")
    if r.get("retouch"):
        if (
            task != "match"
            or mode != "audio"
            or r.get("amp_only")
            or r.get("search")
            or r.get("ambience")
        ):
            raise ValueError(
                "Direct adjustments need full audio exports with rig search and ambience off."
            )
        if not (
            r.get("direction")
            or r.get("use_preferences")
            or r.get("attack_bias")
            or r.get("review")
        ):
            raise ValueError("Enter a tone request or select listening preferences.")
    if r.get("search") and (task != "match" or (mode != "at5" and r.get("budget", 24) < 1)):
        raise ValueError("Choose Match and at least one search trial.")
    if r.get("preparation", "off") not in ("off", "survey", "focus", "combined", "harmonic"):
        raise ValueError("Unknown preparation method.")
    if "pan" in r and (type(r["pan"]) not in (int, float) or not -1 <= r["pan"] <= 1):
        raise ValueError("Set pan between -1 and 1.")
    if r.get("song_url"):
        from preparation import metadata

        metadata(r["song_url"])
    if r.get("direction") or r.get("use_preferences"):
        if task not in ("match", "ir"):
            raise ValueError("Use the tuning controls in Match or Cabinet IR.")
        if r.get("direction") and not interpret(r["direction"])["changes"]:
            raise ValueError("No supported changes. Try 'less fizz, more vocal, tighter attack'.")
    if "passages" in r:
        if task not in ("match", "compare", "ir") or not r.get("reference"):
            raise ValueError("Passages need a reference and takes.")
        from alignment import regions

        regions(r["passages"], round(SR * float(r.get("seconds", 20))))
    if "impulses" in r:
        paths = r["impulses"]
        if (
            not isinstance(paths, list)
            or not 1 <= len(paths) <= 32
            or any(not isinstance(p, (str, Path)) for p in paths)
        ):
            raise ValueError("Choose 1–32 short cabinet IR files.")
        if mode == "at5" or not r.get("amp_only") or not r.get("search"):
            raise ValueError(
                "Enable joint search on amp-only exports or VST presets to use microphone IRs."
            )
        if len(paths) > r.get("budget", 24):
            raise ValueError("Choose at least one trial per IR.")
    if r.get("search") and mode != "at5" and r.get("amp_only") and not r.get("impulses"):
        raise ValueError(
            "Supply cabinet IRs for amp-only search, or disable joint search to design an IR."
        )
    if r.get("resume") and (not r.get("search") or mode != "audio"):
        raise ValueError("Only a local audio search can resume.")
    if r.get("calibrate") and task != "profile":
        raise ValueError("Calibration needs a DI profile.")
    if r.get("stereo_ir") and r.get("search") and mode != "at5":
        raise ValueError(
            "Left and right fitting runs in Cabinet IR, or in Match without joint search."
        )
    if r.get("stereo_ir") and mode == "at5" and r.get("custom_ir") is False:
        raise ValueError("Left and right fitting needs custom_ir in at5 mode.")
    if (r.get("amps") or "pedals" in r) and not r.get("chain"):
        raise ValueError("amps and pedals need chain set to single, dual or auto.")
    if r.get("chain"):
        from chain import PEDALS

        if r.get("custom_ir") is False:
            raise ValueError("A chain search fits the cabinet. Leave custom_ir on.")
        wrong = [k for k in r.get("pedals", []) if k not in PEDALS]
        if wrong:
            raise ValueError(f"Unknown pedal {wrong[0]}. Use " + ", ".join(PEDALS) + ".")
        if r.get("budget", 48) < 6:
            raise ValueError("A chain search needs a budget of at least 6 renders.")
    if task == "pitch":
        if not r.get("wet"):
            raise ValueError("Add at least one recording in wet.")
        if "semitones" in r and abs(r["semitones"]) < 0.01:
            raise ValueError(
                "semitones must be at least 0.01 up or down. Leave it out and add a reference "
                "to detect the difference."
            )
        if "semitones" not in r and not r.get("reference"):
            raise ValueError("Set semitones, or add a reference to detect the difference.")
    if 0 < abs(r.get("reference_shift", 0)) < 0.01:
        raise ValueError("reference_shift must be 0, or at least 0.01 semitones up or down.")
    if task == "mono" and not r.get("wet"):
        raise ValueError("Add at least one stereo recording in wet.")


def read_irs(paths, labels=None):
    labels = labels or {}
    result = []
    for path in paths:
        f = local_audio(path)
        with sf.SoundFile(f) as reader:
            rate = reader.samplerate
            if (
                not 8000 <= rate <= 192000
                or not 1 <= reader.channels <= 2
                or len(reader) > rate * 2
                or len(reader) < 4
                or f.suffix.lower() not in (".wav", ".wave", ".aif", ".aiff", ".flac")
            ):
                raise ValueError(
                    "Provide short mono or stereo WAV, AIFF or FLAC impulse responses up to two seconds."
                )
            y = reader.read(dtype="float32", always_2d=True)
        if not np.isfinite(y).all() or abs(y).max() < 1e-8:
            raise ValueError("Invalid or silent IR.")
        if rate != SR:
            g = math.gcd(rate, SR)
            y = signal.resample_poly(y, SR // g, rate // g, axis=0)
        result.append((safe(labels.get(str(path), f.stem)), y))
    return result


def aggregate(rows):
    if not rows or any(r is None for r in rows):
        return None
    if len(rows) == 1:
        return rows[0]
    keys = {k for r in rows for k in r["components"]}

    def component(k):
        vals = [r["components"][k] for r in rows if k in r["components"]]
        return None if None in vals else rnd(np.mean(vals))

    return dict(
        error=rnd(np.mean([r["error"] for r in rows])),
        components={k: component(k) for k in sorted(keys)},
    )


def part(x, row, key):
    start = round(row[key] * SR)
    return x[start : start + round(row["seconds"] * SR)]


def integrity(signature, rows):
    payload = json.dumps([signature, rows], sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def diagnosis(d):
    hints = []
    issues = {
        "body": ("thin", "heavy", "bass or cab low end"),
        "mids": ("scooped", "mid-forward", "amp mids"),
        "presence": ("dull", "edgy", "presence or mic angle"),
        "top": ("dark", "bright", "cab high cut"),
    }
    for k, v in sorted(d["band_delta_db"].items(), key=lambda kv: -abs(kv[1])):
        if k not in issues or abs(v) < 1.5:
            continue
        lo, hi, knob = issues[k]
        hints.append(f"{k.title()} {v:+.1f} dB · {hi if v > 0 else lo}. Check {knob}.")
    a = d.get("alignment") or {}
    if a.get("reliable"):
        for key, label in (("attack_delta_db", "pick attack"), ("sustain_delta_db", "sustain")):
            vals = [r[key] for r in a["rows"] if r.get(key) is not None]
            if len(vals) >= 3 and abs(np.median(vals)) >= 1.2:
                hints.insert(
                    0,
                    f"Matched {label} {np.median(vals):+.1f} dB. Compare picking and compression.",
                )
    if d.get("fit") and d.get("held") and d["held"]["error"] > d["fit"]["error"] + 1.0:
        hints.insert(
            0,
            "Larger error on the reserved passage. Check a fresh performance before keeping this setting.",
        )
    return hints[:3]


class Studio:
    def setup_studio(self):
        self.result["version"] = VERSION
        self.passages = []
        self.prefs = None
        self.irs = []
        self.resume_source = None
        self.extra_search = bool(self.r.get("search"))
        self.extended = (self.extra_search and self.mode != "at5") or self.r.get("retouch", False)
        if self.r.get("retouch"):
            self.result["retouch"] = True
        if self.r.get("song_url"):
            from preparation import metadata

            self.result["song"] = metadata(self.r["song_url"])
        if self.r.get("direction"):
            self.result["direction"] = interpret(self.r["direction"])
            if self.result["direction"]["unrecognized"]:
                self.warnings.append(
                    "Some words were skipped. Check the interpreted tuning changes."
                )
        if self.r.get("use_preferences"):
            self.prefs = self.result["preferences"] = listening_profile()
            if not self.prefs["sessions"]:
                self.warnings.append("No saved listening picks. Personal bias is zero.")
        if self.r.get("impulses"):
            self.irs = read_irs(self.r["impulses"], self.r.get("labels"))
        if self.r.get("resume"):
            from app import session

            self.resume_source = session(self.r["resume"])
        if self.r.get("parent"):
            from app import report, session

            parent = report(session(self.r["parent"]))
            self.result["parent"] = dict(id=parent["id"], title=parent["title"])

    def prepare_reference(self):
        method = self.r.get("preparation", "off")
        demucs = self.r.get("channel") == "guitar"
        if method == "off" and not demucs:
            return
        import tempfile
        import time

        from audioio import isolate
        from preparation import prepare

        self.note(
            "Separating the guitar locally" if demucs else "Checking local reference views", 0.06
        )
        original = self.ref
        # A filter decision or model inference on the ending may never change training audio.
        compare = self.task in ("compare", "match", "ir")
        blocks = [("Reference", 0, len(original))]
        if compare and self.r.get("passages"):
            from alignment import regions

            blocks = [
                (p["name"], round(SR * p["start"]), round(SR * p["seconds"]))
                for p in regions(self.r["passages"], len(original))
            ]
        elif compare:
            a, b = self.split(original)
            self.cut = len(a) if b is not None else 0
            if b is not None:
                blocks = [("Fit", 0, len(a)), ("Reserved", len(a), len(b))]
        out = np.repeat(original, 2, axis=1) if original.shape[1] == 1 else original.copy()
        reports = []
        elapsed = 0
        for label, j, n in blocks:
            self.check_cancel()
            segment = original[j : j + n]
            if segment.std() < 1e-6:
                raise ValueError("Silent reference passage · " + label)
            if demucs:
                t = time.perf_counter()
                with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
                    segment = isolate(segment, Path(tmp))
                if len(segment) != n:
                    raise ValueError("Separated audio has a different length.")
                elapsed += time.perf_counter() - t
            if method != "off":
                segment, d = prepare(segment, method, self.opt("pan", 0), self.low)
                reports.append(dict(d, section=label))
                self.warnings.extend(label + " · " + v for v in d["warnings"])
            out[j : j + n] = segment
        if demucs:
            self.timings["isolation_s"] = rnd(elapsed)
        if reports:
            report = dict(reports[0])
            if len(reports) > 1:
                report.update(
                    sections=reports,
                    applied=any(v["applied"] for v in reports),
                    abstained=all(v["abstained"] for v in reports),
                )
                report["note"] = (
                    "First passage shown. Each section was processed separately. " + report["note"]
                )
            self.result["preparation"] = report
        if demucs or any(v["applied"] for v in reports):
            self.add("Before cleanup", original, "original")
            self.ref = out
            if self.r.get("passages"):
                self.warnings.append(
                    "Cleanup was applied within each named section. Unmarked gaps retain the original audio."
                )

    def sections(self, x):
        """Sample ranges of the reference that must never influence each other.

        Named passages and every gap between them stand alone. Otherwise the fit and the
        reserved ending do.
        """
        n = len(x)
        if self.task not in ("compare", "match", "ir"):
            return [(0, n)]
        if not self.r.get("passages"):
            a, b = self.split(x)
            if self.cut is None:
                self.cut = len(a) if b is not None else 0
            return [(0, n)] if b is None else [(0, len(a)), (len(a), n)]
        from alignment import regions

        out, end = [], 0
        # These are places in the reference. Takes keep their own offsets.
        for p in sorted(regions(self.r["passages"], n), key=lambda p: p["start"]):
            a = round(p["start"] * SR)
            b = a + round(p["seconds"] * SR)
            out += [(end, a)] if a > end else []
            out.append((a, b))
            end = b
        return out + ([(end, n)] if end < n else [])

    def tune_reference(self):
        """Move the reference onto the tuning of the take, one independent section at a time."""
        steps = self.opt("reference_shift", 0)
        if not steps:
            return
        from pitch import check, shift

        self.note("Tuning the reference to the take", 0.07)
        original = self.ref
        moved = np.array(original, dtype=np.float32)
        for a, b in self.sections(original):
            self.check_cancel()
            block = moved[a:b].copy()
            if block.std() <= 1e-6:
                continue
            # A gap can be shorter than the shifter accepts. Silence completes it.
            short = max(0, SR // 2 - len(block))
            block = np.pad(block, ((0, short), (0, 0))) if short else block
            moved[a:b] = shift(block, steps, self.low)[0][: b - a]
        report = check(original, moved, steps, self.low)
        self.result["reference_shift"] = dict(report, semitones=steps)
        self.warnings.extend("Reference tuning · " + p for p in report["problems"])
        self.add("Reference · original tuning", original, "original")
        self.ref = moved

    def follow(self, source):
        """Pair the picks of a performance once. Every version of it then reuses the timing."""
        self.picks = (None, None)
        if self.r.get("strings") is False or getattr(self, "fit_ref", None) is None:
            return
        from strings import PickMatch, analyze

        a, b = self.split(source)
        found = []
        for i, (ref, take) in enumerate(((self.fit_ref, a), (self.held_ref, b))):
            if ref is None or take is None or min(ref.std(), take.std()) < 1e-6:
                found.append(None)
                continue
            if self.known[i] is None:
                self.known[i] = analyze(ref, self.low)
            m = PickMatch(ref, take, self.low, known=self.known[i], focus=self.focus)
            if i == 0:
                m.adjust(*self.pick_bias)
            found.append(m)
        self.picks = tuple(found)
        fit = found[0]
        if fit is None:
            return
        self.result["strings"] = dict(
            used=bool(fit.usable), weight=PICK_WEIGHT if fit.usable else 0.0, **fit.summary()
        )
        moved = fit.match["transpose_st"]
        if fit.usable and moved is not None and abs(moved) >= 0.5 and fit.match["confidence"] > 0.5:
            text = (
                f"The take plays {moved:+.0f} semitones from the reference. "
                f"Add reference_shift={round(moved)} to fit in the same tuning."
            )
            if text not in self.warnings:
                self.warnings.append(text)
        if not fit.usable and self.r.get("strings"):
            text = "Per-pick matching is off. " + str(fit.match["reason"])
            if text not in self.warnings:
                self.warnings.append(text)

    def blend(self, fit, match, y):
        """Add per-pick attack, tone and ring to a whole-phrase score."""
        if fit is None or match is None or not match.usable:
            return fit
        p = match.score(y)
        # A phrase statistic can be missing in a short ringing passage. The paired picks
        # measure the same attack and ring directly, so do not add a fixed penalty.
        parts = dict(fit["components"])
        unused = [k for k, v in parts.items() if v is None]
        if match.reference["ringing_fraction"] > RINGING and parts.get("harmonics_db") is not None:
            # One pitch per moment says nothing about a chord that is still ringing. Per-pick
            # tone measures the harmonics of each string instead.
            parts["harmonics_db"] = None
            unused.append("harmonics_db")
        whole = combine(parts, self.focus, missing=None)
        return dict(
            error=rnd((1 - PICK_WEIGHT) * whole + PICK_WEIGHT * p["error"]),
            unused=unused,
            components=dict(
                fit["components"], **{"pick_" + k: v for k, v in p["components"].items()}
            ),
            picks=p["pairs"],
        )

    def cabinet(self, audio, desc, amount, cab):
        """One shared response, or left and right fitted separately."""
        from precision import fit_cabinet

        if not self.r.get("stereo_ir"):
            h, curve = design_ir(self.training, desc, amount, cab, self.opt("tilt", 0))
            if not (self.r.get("harmonic_ir") or self.r.get("ir_bands")):
                return h, curve
            info = dict(average=curve)
            (h,) = fit_cabinet(self, [audio], [h], info, amount)
            return h, info
        from stereo import design_pair

        h, d = design_pair(
            self.fit_ref, audio, amount, cab, self.opt("tilt", 0), self.opt("width", 1),
            self.training,
        )
        average = np.round((np.array(d["left"]) + d["right"]) / 2, 2).tolist()
        if self.r.get("harmonic_ir") or self.r.get("ir_bands"):
            (h,) = fit_cabinet(self, [audio], [h], d, amount)
        return h, dict(d, average=average)

    def pick_report(self, x, data):
        """Every detected pick with note, likely string, attack, level and decay."""
        from strings import analyze

        d = analyze(x, self.low)
        data["strings"] = d
        data["metrics"]["picks"] = d["picks"]

    def write_picks(self):
        if not self.pick_rows:
            return
        import csv

        with (self.folder / "Strings.csv").open("w", encoding="utf-8", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=self.pick_rows[0].keys())
            out.writeheader()
            out.writerows(self.pick_rows)

    def pick_details(self, x):
        parts = self.split(x)
        out = {}
        starts = (0, self.cut or 0)
        for label, match, y, offset in zip(("fit", "held"), self.picks, parts, starts, strict=True):
            if match is None or y is None or not match.usable or y.std() < 1e-6:
                continue
            out[label] = match.score(y)
            for row in match.rows(y):
                # Joined passages have their own clock. Absolute times apply otherwise.
                if not self.passages:
                    row["reference_s"] = rnd(row["reference_s"] + offset / SR)
                    row["take_s"] = rnd(row["take_s"] + offset / SR)
                self.pick_rows.append(dict(file=self.clips[-1]["file"], section=label, **row))
        if out:
            out["confidence"] = (self.picks[0] or self.picks[1]).match["confidence"]
        return out or None

    def partition(self, x, key="take_start"):
        layers = []
        for role in ("fit", "held"):
            rows = [part(x, p, key) for p in self.passages if p["role"] == role]
            layers.append(np.concatenate(rows) if rows else None)
        return tuple(layers)

    def train_target(self):
        if self.r.get("passages"):
            from alignment import regions

            self.passages = regions(self.r["passages"], len(self.ref))
            a, b = self.partition(self.ref, "start")
        else:
            a, b = self.split(self.ref)
        if self.cut is None:
            self.cut = len(a) if b is not None else 0
        elif self.cut and b is None:
            self.warnings.append(
                "Reserved audio is too quiet after cleanup. It was kept out of the fit."
            )
        raw = self.desc(a)
        self.training = (
            raw if self.r.get("retouch") else objective_target(raw, self.r, self.prefs)
        )
        self.fit_ref, self.held_ref = a, b
        self.known = [None, None]

        def moved(k):
            old, new = raw["metrics"].get(k), self.training["metrics"].get(k)
            return 0.0 if old is None or new is None else float(new - old)

        self.pick_bias = (
            np.array(self.training["spectrum"]) - raw["spectrum"],
            moved("attack_db"),
            moved("tail_db"),
        )
        self.fx = self.effect_settings(a)
        self.check = self.desc(b) if b is not None and b.std() >= 1e-6 else None
        if self.passages:
            self.region_targets = []
            for p in self.passages:
                chunk = part(self.ref, p, "start")
                if chunk.std() < 1e-6:
                    raise ValueError("Silent reference passage · " + p["name"])
                raw = self.desc(chunk)
                self.region_targets.append(
                    (
                        p,
                        raw,
                        raw if self.r.get("retouch") else objective_target(raw, self.r, self.prefs),
                    )
                )
                if (
                    self.mode != "audio"
                    and p["role"] == "fit"
                    and part(self.di, p, "take_start").std() < 1e-6
                ):
                    raise ValueError("Silent DI in fitting passage · " + p["name"])
        if self.mode != "audio" and self.di is not None:
            self.follow(self.di)
        return a, b

    def objective(self, training_audio, desc=None, *, tilt=None, raw=False):
        def adjusted(target):
            if tilt is None:
                return target
            return dict(target, spectrum=target["spectrum"] + tilt)

        if not self.passages:
            target = self.desc(self.fit_ref) if raw else adjusted(self.training)
            fit = score(target, desc or self.desc(training_audio), self.focus)
            return fit if raw else self.blend(fit, self.picks[0], training_audio)
        start = 0
        rows = []
        for p, original, target in self.region_targets:
            if p["role"] != "fit":
                continue
            end = start + round(p["seconds"] * SR)
            y = training_audio[start:end]
            if y.std() < 1e-6:
                raise ValueError("Silent fitting passage · " + p["name"])
            rows.append(score(original if raw else adjusted(target), self.desc(y), self.focus))
            start = end
        fit = aggregate(rows)
        return fit if raw else self.blend(fit, self.picks[0], training_audio)

    def evaluate_regions(self, x):
        rows = []
        for p, raw, target in self.region_targets:
            audio = part(x, p, "take_start")
            desc = self.desc(audio) if audio.std() >= 1e-6 else None
            if not desc:
                self.warnings.append("No score for a silent take passage · " + p["name"])
            rows.append(
                dict(
                    **p,
                    measured=score(raw, desc, self.focus) if desc else None,
                    objective=score(target, desc, self.focus)
                    if desc and p["role"] == "fit"
                    else None,
                )
            )
        fit = aggregate([v["objective"] for v in rows if v["role"] == "fit"])
        held = aggregate([v["measured"] for v in rows if v["role"] == "held"])
        a, b = self.partition(x)
        fit, held = self.blend(fit, self.picks[0], a), self.blend(held, self.picks[1], b)
        return dict(fit=fit, held=held, passages=rows)

    def details(self, d, x):
        if self.task not in ("compare", "scan"):
            d["metrics"] = self.desc(x)["metrics"]
        if self.r.get("align"):
            from alignment import aligned

            self.check_cancel()
            d["alignment"] = aligned(self.ref, x, self.low)
        picks = self.pick_details(x) if self.clips else None
        if picks:
            d["strings"] = picks
        d["diagnosis"] = diagnosis(d)
        return d

    def joint(self, name, x, a, index):
        from optimizer import optimize, render

        if self.r.get("retouch"):
            from musician import edit_recipe

            recipe = edit_recipe(self.r, self.prefs)
            y = render(a, recipe)
            recipe["gain_db"] = rnd(min(0, 20 * np.log10(0.89 / max(1e-8, abs(y).max()))))
            fit = self.objective(y)
            self.trials.append(dict(name=name, phase="direct", params=recipe, fit=fit))
            self.contenders += 1
            self.work.append((fit["error"], name, x, recipe))
            self.work.sort(key=lambda c: c[0])
            del self.work[3:]
            return
        key = f"Trials-{index:02}.json"
        params = dict(
            training=self.training,
            focus=self.focus,
            regions=[row for row in getattr(self, "region_targets", []) if row[0]["role"] == "fit"],
            version=VERSION,
            low=self.low,
            source=hashlib.sha256(a.tobytes()).hexdigest(),
        )
        signature = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        rows = []
        if self.resume_source:
            path = self.resume_source / key
            if path.is_file():
                old = read(path)
                if old["signature"] != signature:
                    raise ValueError("Changed fit target or take. Start a new search.")
                rows = old["rows"]
                if old.get("checksum") != integrity(signature, rows):
                    raise ValueError(
                        "The saved search checkpoint has changed. Start a fresh search."
                    )
            elif index == 1:
                raise ValueError("This session has no audio search checkpoint.")

        def persist():
            dump(
                self.folder / key,
                dict(signature=signature, rows=rows, checksum=integrity(signature, rows)),
            )

        def checkpoint(row):
            rows.append(row)
            persist()

        if rows:
            persist()
        n = len(self.r.get("wet") or self.r.get("presets", []))

        def progress(msg, v):
            self.note(f"{name} · {msg}", 0.13 + 0.47 * ((index - 1) + v) / max(1, n))

        recipe, log = optimize(
            a,
            lambda y: self.objective(y)["error"],
            impulses=self.irs,
            budget=int(self.opt("budget", 24)),
            fx=self.fx,
            hints=self.training,
            progress=progress,
            cancel=self.check_cancel,
            resume=list(rows),
            checkpoint=checkpoint,
        )
        for t in log:
            self.trials.append(
                dict(
                    name=name,
                    phase=t["stage"],
                    params=t["recipe"],
                    fit=dict(error=t["error"]),
                    reason=t.get("reason"),
                )
            )
        loss = next(t["error"] for t in log if t["recipe"] == recipe and t["error"] is not None)
        self.contenders += 1
        self.work.append((loss, name, x, recipe))
        self.work.sort(key=lambda c: c[0])
        del self.work[3:]

    def finish_chain(self, rank, name, x, recipe):
        from optimizer import cabinet_ir, render

        y = render(x, recipe, self.irs)
        self.input_level(name + (" · adjusted" if self.r.get("retouch") else " · search"), y)
        d = self.add(name + (" · adjusted" if self.r.get("retouch") else " · search"), y)
        d.update(self.evaluate(y), recipe=recipe, kind="Rendered chain")
        h = cabinet_ir(recipe, self.irs)
        if h is not None:
            d["ir"] = f"Mic-{rank}.wav"
            wav(self.folder / d["ir"], h, True)
        file = f"Recipe-{rank}.json"
        dump(self.folder / file, dict(tonelab=VERSION, rate=SR, recipe=recipe))
        d["recipe_file"] = file
        if (
            d["held"]
            and self.clips[-2].get("held")
            and d["held"]["error"] > self.clips[-2]["held"]["error"]
        ):
            self.warnings.append(
                name
                + (" adjustment" if self.r.get("retouch") else " search")
                + " lost to the baseline on reserved audio. Audition both."
            )
        self.result["ir_usage"] = (
            "The recipe describes a local processing chain on the original input. Use the same IRs in the same order. No change was made to a plugin."
        )
