"""Job engine shared by the desktop UI, offline CLI and the Codex skill."""

import hashlib
import time
import uuid
from contextlib import nullcontext
from pathlib import Path

import numpy as np

import options
from audioio import db, level_match, load, mono, wav, wave_plot, window_length
from config import (
    ANALYSIS_VERSION,
    RUNS,
    SR,
    TASKS,
    dump,
    render_lock,
    safe,
    store_prints,
)
from dsp import (
    balance,
    clamp,
    convolve,
    describe,
    diagnostics,
    effects,
    rnd,
    score,
)
from musician import calibrate, dynamics
from studio import Studio, part, validate


def limits(req):
    from config import audio_only

    if audio_only() and isinstance(req, dict) and req.get("mode", "audio") != "audio":
        raise ValueError("Plugin access is disabled in this audio-only instance.")
    if (
        not isinstance(req, dict)
        or not isinstance(req.get("task"), str)
        or req["task"] not in TASKS
    ):
        raise ValueError("Choose a valid ToneLab task.")
    mode = req.get("mode", "audio")
    if mode not in ("audio", "at5", "tonex", "amplitube"):
        raise ValueError("Unknown render mode")
    if req["task"] not in ("scan", "reamp", "match") and mode != "audio":
        raise ValueError("This operation takes audio files.")
    if req["task"] == "reamp" and mode == "audio":
        raise ValueError("Select a plugin for reamping.")
    for k in ("allow_plugin", "custom_ir", "amp_only", "ambience"):
        if k in req and type(req[k]) is not bool:
            raise ValueError(k + " expects true or false.")
    if req.get("channel", "mix") not in ("mix", "left", "right", "center", "side", "guitar"):
        raise ValueError("Unknown reference channel.")
    if req.get("di_channel", "mix") not in ("mix", "left", "right"):
        raise ValueError("Choose an automatic, left or right DI channel.")
    options.check(req)
    if not isinstance(req.get("labels", {}), dict) or not all(
        isinstance(v, str) for v in req.get("labels", {}).values()
    ):
        raise ValueError("Take labels must be text.")
    for k in ("wet", "models", "presets"):
        if k in req and (
            not isinstance(req[k], list)
            or len(req[k]) > (256 if k == "models" else 32)
            or any(not isinstance(v, (str, Path)) or not str(v).strip() for v in req[k])
        ):
            raise ValueError("Invalid input list " + k)
    if "take_labels" in req:
        labels = req["take_labels"]
        if (
            not isinstance(labels, list)
            or not all(isinstance(v, str) for v in labels)
            or len(labels) != len(req.get("wet" if mode == "audio" else "presets", []))
        ):
            raise ValueError("Provide one label per take.")
    if req["task"] == "scan" and mode == "audio" and req.get("models"):
        if len(req["models"]) != len(req.get("wet", [])) or len(set(req["models"])) != len(
            req["models"]
        ):
            raise ValueError("Provide one distinct model ID per exported file, in order.")
    if req.get("pickup", "Neck") not in ("Neck", "Bridge", "Middle"):
        raise ValueError("Choose a pickup.")
    if req.get("focus", "balanced") not in ("balanced", "punch", "sustain"):
        raise ValueError("Choose a valid focus.")
    validate(req)


def ready(req):
    """Stop a job that lacks a required input before any audio or plugin work."""
    lack = options.missing(req)
    if lack:
        raise ValueError(" ".join(v["message"] for v in lack))


def folder_new():
    folder = RUNS / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    return folder


def metric_hints(d):
    m = d["metrics"]
    w = []
    if m["peak_db"] >= -0.1:
        w.append("Near full scale. Check the original recording for clipping.")
    if m["peak_db"] < -50:
        w.append(
            "Very quiet recording. Loudness is estimated with a level offset. Check the source gain and noise floor."
        )
    if m["pitched_fraction"] < 0.28:
        w.append("Few stable single notes. Treat pitch, bends and harmonic estimates cautiously.")
    if m["picks"] < 3:
        w.append("Few clear pick attacks. Include distinct notes and rests.")
    if m["seconds"] < 4:
        w.append("Short clip. Use a longer phrase for validation.")
    return w


class Session(Studio):
    def __init__(self, req, folder, progress, persistent=False):
        limits(req)
        self.r = dict(req)
        # Only the job worker shares a warm plugin. Direct use keeps a private one.
        self.persistent = persistent
        self.host = None
        self.mode = req.get("mode", "audio")
        self.task = req["task"]
        self.folder = folder
        self.progress = progress
        self.seconds = float(req.get("seconds", 20))
        self.start = time.perf_counter()
        self.low = float(req.get("low", 69))
        self.focus = req.get("focus", "balanced")
        self.warnings = options.warnings(req)
        self.ref = self.di = None
        self.picks = (None, None)
        self.pick_rows = []
        self.work = []
        self.contenders = 0
        self.pending = []
        self.cut = None
        self.frames = None
        self.skip_wet = set()
        self.excluded = []
        self.clips = []
        self.trials = []
        self.timings = {}
        self.result = dict(
            id=folder.name,
            analysis_version=ANALYSIS_VERSION,
            title=safe(req.get("title") or self.task.title()),
            task=self.task,
            mode=self.mode,
            warnings=self.warnings,
            excluded=self.excluded,
            trials=self.trials,
            clips=self.clips,
            time=self.timings,
            created=time.time(),
            artifacts=[],
        )
        self.fx = {}

    def opt(self, k, v):
        return float(self.r.get(k, v))

    def note(self, msg, p):
        self.progress(msg, float(p))

    def check_cancel(self):
        if (self.folder / "cancel").exists():
            raise InterruptedError("Cancelled between processing steps.")

    def desc(self, x, detail=False):
        return describe(x, detail, self.low)

    def stage(self, model, source, rig, status, features):
        self.pending.append((model["id"], source, rig, status, features))

    def label(self, index, path, fallback):
        supplied = self.r.get("take_labels")
        return supplied[index] if supplied else self.r.get("labels", {}).get(str(path), fallback)

    def common_window(self):
        """Use a single evaluation timeline, including the decoding offsets."""
        if self.task not in ("compare", "match", "ir"):
            return
        paths = []
        if self.r.get("reference"):
            paths.append((self.r["reference"], "start"))
        if self.mode != "audio" or self.r.get("di"):
            paths.append((self.r.get("di"), "di_start"))
        if self.mode == "audio":
            wet = self.r.get("wet", [])
            # A rejected short export must not truncate every functioning candidate.
            longest = (
                max(
                    [window_length(p, self.opt(k, 0), self.seconds) for p, k in paths],
                    default=round(self.seconds * SR),
                )
                if len(wet) > 1
                else 0
            )
            for i, path in enumerate(wet):
                if len(wet) > 1:
                    try:
                        n = window_length(path, self.opt("wet_start", 0), self.seconds)
                        if n < round(0.48 * SR):
                            raise ValueError("Less than half a second remains.")
                        if n < longest:
                            load(path, self.opt("wet_start", 0), self.seconds)
                    except ValueError as exc:
                        if not str(exc).startswith(
                            (
                                "Silent or invalid recording",
                                "Less than half a second",
                                "Start time is beyond",
                            )
                        ):
                            raise
                        self.skip_wet.add(i)
                        self.excluded.append(
                            dict(name=self.label(i, path, Path(path).stem), reason=str(exc))
                        )
                        continue
                paths.append((path, "wet_start"))
            if self.skip_wet and len(self.skip_wet) == len(wet):
                raise ValueError("No audible candidates remain. Check export lengths and offsets.")
        if len(paths) < 2:
            return
        sizes = [window_length(p, self.opt(k, 0), self.seconds) for p, k in paths]
        self.frames = min(sizes)
        if self.frames < round(SR * 0.48):
            raise ValueError(
                "Less than half a second remains in the shortest clip. Check start times."
            )
        if max(sizes) - self.frames > round(0.001 * SR):
            self.warnings.append(
                f"Unequal lengths. Comparing the first {self.frames / SR:.3f} s shared by every clip after offsets."
            )
        self.result["window"] = dict(
            requested_s=self.seconds,
            common_frames=self.frames,
            available_s=[rnd(n / SR) for n in sizes],
        )

    def audio(self, path, start, channel="mix", recording=None):
        opts = {}
        if recording and self.r.get("cleanup"):
            opts["process_source"] = lambda x, sr: self.clean(x, recording, sr)
        x = load(path, self.opt(start, 0), self.seconds, channel, **opts)
        if self.frames is not None:
            if len(x) < self.frames:
                raise ValueError("Recording duration changed. Try a shorter shared passage.")
            x = x[: self.frames]
        return x

    def split(self, x):
        if self.passages:
            return self.partition(x)
        if self.cut is not None:
            if not self.cut:
                return x, None
            a, b = x[: self.cut], x[self.cut :]
            if len(b) < round(0.48 * SR) or b.std() < max(1e-6, a.std() * 0.015):
                return a, None
            return a, b
        if len(x) < SR * 4:
            return x, None
        n = round(len(x) * 0.72)
        a, b = x[:n], x[n:]
        if b.std() < max(1e-6, a.std() * 0.015) or a.std() < 1e-6:
            return x, None
        return a, b

    def add(self, name, x, role="take", preset=None, model=""):
        file = f"Take-{len(self.clips) + 1:02}.wav"
        wav(self.folder / file, x, True)
        d = dict(
            name=name,
            file=file,
            role=role,
            model=model,
            wave=wave_plot(x),
            duration=rnd(len(x) / SR),
        )
        d["spectrum"] = np.round(balance(x), 2).tolist()
        d["peak_db"] = rnd(db(np.max(abs(x))))
        if x.ndim == 2 and x.shape[1] == 2 and not np.array_equal(x[:, 0], x[:, 1]):
            d["mono"] = self.mono_report(name, x, role)
        if preset:
            d["preset"] = preset
        self.clips.append(d)
        return d

    def mono_report(self, name, x, role):
        from stereo import compatibility

        d = compatibility(x)
        if role in ("take", "baseline") and d["verdict"] == "cancels":
            self.warnings.append(
                f"{name} loses {-d['loss_db']:.1f} dB in mono. Run the mono task to correct it."
            )
        return {k: v for k, v in d.items() if k not in ("bands", "stereo")}

    def open_host(self):
        """Reuse the warm render host in the job worker, or load a private plugin."""
        import rig

        if not self.persistent:
            self.host = rig.Host()
            if hasattr(self.host, "check_cancel"):
                self.host.check_cancel = self.check_cancel
            return self.host
        from renderhost import IDLE_MINUTES, Client

        self.host = Client(
            lambda text: self.note(text, 0.1),
            self.check_cancel,
            self.opt("host_idle_minutes", IDLE_MINUTES),
        )
        self.result["render_host"] = dict(
            reused=self.host.reused,
            init_s=self.host.record.get("init_s"),
            idle_minutes=self.host.minutes,
        )
        return self.host

    def plugin_access(self):
        """One plugin user at a time. The warm host holds the lock for its own lifetime."""
        if not self.persistent:
            return render_lock()
        if self.mode == "at5":
            return nullcontext()
        from renderhost import exclusive

        return exclusive(replace=True)

    def run(self):
        try:
            return self._run()
        finally:
            if self.host is not None and hasattr(self.host, "close"):
                self.host.close()

    def _run(self):
        r = self.r
        if self.mode != "audio" and r.get("allow_plugin") is not True:
            raise ValueError("Explicit local plugin opt-in is required.")
        ready(r)
        if any(k in r for k in ("delay_mode", "delay_filter", "reverb_color", "reverb_density")):
            import rig

            rig.rack_controls(rig.template("space").find("RackMaster"), r)
        self.note("Reading local audio", 0.02)
        self.check_cancel()
        if r.get("review"):
            from listening import feedback

            self.result["review"] = feedback(r)
        self.setup_studio()
        self.common_window()
        if self.task in ("pitch", "mono"):
            from tools import run_mono, run_pitch

            (run_pitch if self.task == "pitch" else run_mono)(self)
        elif self.task in ("analyze", "effects", "match", "ir") or r.get("reference"):
            c = r.get("channel", "mix")
            self.ref = self.audio(r.get("reference"), "start", c)
            self.prepare_reference()
            self.tune_reference()
            data = self.desc(self.ref, True)
            self.pick_report(self.ref, data)
            self.warnings.extend(metric_hints(data))
            self.result.update(reference=data, effects=effects(self.ref))
            self.add("Reference", self.ref, "reference")
        if self.task in ("pitch", "mono"):
            pass
        elif self.task == "profile" or self.mode != "audio" or r.get("di"):
            x = self.audio(r.get("di"), "di_start", r.get("di_channel", "mix"), "DI")
            probe = None
            if self.task == "match" and x.shape[1] == 2:
                if r.get("passages"):
                    from alignment import regions

                    spans = regions(r["passages"], len(x))
                    probe = np.concatenate(
                        [part(x, p, "take_start") for p in spans if p["role"] == "fit"]
                    )
                else:
                    probe = x[: len(self.split(self.ref)[0])]
            self.di = mono(x, self.warnings, probe)
            if self.di.std() < 1e-6:
                raise ValueError("DI is silent. Select the active input channel.")
            self.fingerprint = hashlib.sha256(self.di.tobytes()).hexdigest()[:16]
            self.add("Dry guitar", self.di, "di")
            stats = self.desc(self.di, True)
            self.pick_report(self.di, stats)
            self.warnings.extend(metric_hints(stats))
            self.result["di"] = stats
            if self.task == "profile":
                self.profile(stats)
        if self.task in ("ir", "match", "compare", "scan", "reamp"):
            if self.mode == "audio":
                self.from_files()
            else:
                with self.plugin_access():
                    if self.mode == "at5":
                        from native import run_native

                        run_native(self)
                    else:
                        self.standard()
        if self.r.get("align") and self.ref is None:
            self.warnings.append("Add a reference to align notes.")
        if self.r.get("align") and self.ref is not None:
            import csv

            rows = [
                dict(file=c["file"], **row)
                for c in self.clips
                for row in c.get("alignment", {}).get("rows", [])
            ]
            if rows:
                with (self.folder / "Notes.csv").open("w", encoding="utf-8", newline="") as stream:
                    csvout = csv.DictWriter(stream, fieldnames=rows[0].keys())
                    csvout.writeheader()
                    csvout.writerows(rows)
        self.write_picks()
        self.note("Matching audition levels", 0.94)
        if self.clips:

            def progress(i, n):
                self.note("Matching audition levels", 0.94 + 0.05 * i / n)

            copies = level_match([c["file"] for c in self.clips], self.folder, progress)
            for d, play in zip(self.clips, copies, strict=True):
                d.update(
                    audition=play["file"],
                    audition_lufs=play["lufs"],
                    audition_adjustment_db=play["gain"],
                )
            self.result["listening_note"] = (
                "Match playback levels after rendering. Raw DI and preset gain are unchanged."
            )
        if r.get("blind_review"):
            from listening import prepare

            prepare(self)
        self.timings["total_s"] = rnd(time.perf_counter() - self.start)
        self.result["artifacts"] = [
            p.name
            for p in self.folder.iterdir()
            if (
                p.suffix.lower() in (".at5p", ".wav", ".csv", ".txt")
                or (p.suffix == ".json" and p.name.startswith(("Recipe-", "Chain-")))
            )
            and not p.name.startswith("Listen-")
        ]
        self.note("Saving verified session", 0.999)
        report = self.folder / "result.json"
        dump(report, self.result)
        try:
            store_prints(self.pending)
        except Exception:
            report.unlink(missing_ok=True)
            raise
        return self.result

    def profile(self, d):
        r = self.r
        vals = d["events"]
        groups = []
        if len(vals) >= 3:
            ordered = sorted(vals, key=lambda a: a["body_db"])
            for lab, part in zip(
                ("Soft", "Medium", "Hard"), np.array_split(ordered, 3), strict=True
            ):
                groups.append(
                    dict(
                        name=lab,
                        n=len(part),
                        **{
                            k: rnd(np.median([v[k] for v in part]))
                            for k in ("body_db", "attack_db", "edge_db")
                        },
                    )
                )
        self.result["profile"] = dict(
            guitar=safe(r.get("guitar") or "Guitar"),
            pickup=r.get("pickup", "Neck"),
            volume=self.opt("volume", 10),
            tone=self.opt("tone", 10),
            source=self.fingerprint,
            groups=groups,
            suggested_trim_db=rnd(clamp(-12 - d["metrics"]["peak_db"], -12, 9)),
            note="Intensity groups use note body levels. Optional trim targets a -12 dBFS peak. Original DI retained.",
        )
        self.result["calibration"] = calibrate(d, self.result["profile"], self.r.get("calibrate"))
        self.result["touch"] = dynamics(self.di)
        self.warnings.extend(self.result["calibration"]["warnings"])

    def effect_settings(self, x):
        if not self.r.get("ambience"):
            return {}
        e = effects(x)
        d = e["delay"] or {}
        return dict(
            **{
                k: self.r[k]
                for k in ("delay_mode", "delay_filter", "reverb_color", "reverb_density")
                if k in self.r
            },
            ms=self.opt("ms", clamp(d.get("ms", 325), 50, 900)),
            delay=self.opt("delay", 7 if d.get("confidence") == "strong" else 0),
            feedback=self.opt("feedback", clamp(d.get("feedback_hint_pct") or 16, 0, 45)),
            room=self.opt("room", 9 if e["decay60_s"] else 4),
            decay=self.opt("decay", clamp(e["decay60_s"] or 1.8, 0.4, 5)),
            chorus=self.opt("chorus", 1.4 if e["modulation_hz"] else 0),
            rate=clamp(e["modulation_hz"] or 0.7, 0.25, 4),
        )

    def target(self):
        a, b = self.train_target()
        if self.mode != "audio" and self.di is not None:
            fit_di, _ = self.split(self.di)
            if fit_di.std() < 1e-6:
                raise ValueError(
                    "The DI is silent during the fitting passage. Change DI start or trim the opening rest. No plugin was opened."
                )
        self.result["validation"] = dict(
            fit_seconds=rnd(len(a) / SR),
            reserved_seconds=rnd(len(b) / SR) if b is not None else 0,
            method="First 72% for fitting. Final 28% reserved. Scores are weighted feature deviations in dB. Compare similar phrases."
            if b is not None
            else "In-sample only. No usable second phrase.",
        )
        if self.passages:
            self.result["validation"].update(
                passages=self.passages,
                method="Equal weight per named passage. Only fitting passages drive the search. Reserved scores use the unchanged reference.",
            )
            if self.task == "match":
                self.result["validation"]["method"] += (
                    " Selection uses joined fit audio. Playback includes real gaps and effect tails, which can change its fit score."
                )
        if self.r.get("retouch"):
            self.result["validation"]["method"] = (
                "Direct adjustments use the requested settings. All measurements compare with the unchanged reference."
            )
        if b is None:
            self.warnings.append("No holdout. Use at least 4 seconds with sound near the end.")

    def evaluate(self, x):
        if self.passages:
            return self.details(
                dict(
                    **self.evaluate_regions(x), **diagnostics(self.ref, x, self.result["reference"])
                ),
                x,
            )
        a, b = self.split(x)
        if a.std() < 1e-6:
            self.warnings.append(
                "A take is silent in the fitting passage. Listen to the take or adjust its start. No fit score was assigned."
            )
            return dict(fit=None, held=None, **diagnostics(self.ref, x, self.result["reference"]))
        if self.check is not None and b is None:
            self.warnings.append("A candidate has no usable test section.")
        fit = self.blend(score(self.training, self.desc(a), self.focus), self.picks[0], a)
        held = (
            self.blend(score(self.check, self.desc(b), self.focus), self.picks[1], b)
            if self.check is not None and b is not None
            else None
        )
        return self.details(
            dict(fit=fit, held=held, **diagnostics(self.ref, x, self.result["reference"])), x
        )

    def input_level(self, name, x):
        peak = float(db(np.max(abs(x))))
        if peak >= -0.1:
            self.warnings.append(
                f"{name} peaks at {peak:.2f} dBFS. Check for clipping before using the raw take."
            )
        if peak < -50:
            self.warnings.append(
                f"{name} is very quiet ({peak:.1f} dBFS peak). Check the noise floor."
            )

    def clean(self, x, name, sr):
        from audioio import resample
        from precision import cleanup

        source = x
        if self.frames is not None:
            x = x[: (self.frames * sr + SR - 1) // SR]
        y, stats = cleanup(x, self.r["cleanup"], self.r.get("block_sizes"))
        stats["sample_rate"] = sr
        self.result.setdefault("recordings", []).append(dict(name=name, **stats))
        if stats["edited"]:
            self.add(name + " · original", resample(source, sr)[: self.frames], "original")
        if stats["click_count"]:
            self.warnings.append(
                f"{name} · {stats['click_count']} isolated click candidates ({stats['mode']})."
            )
        if stats["repeated_blocks"]:
            self.warnings.append(
                f"{name} · {stats['repeated_blocks']} repeated buffers. "
                + ("Smoothed joins on a copy." if stats["smoothed_joins"] else "No joins changed.")
            )
        # Keep the decoder's tail for the resampling filter at the shared boundary.
        if not stats["edited"]:
            return source
        if len(y) < len(source):
            return np.concatenate((y, source[len(y) :]))
        return y

    def from_files(self):
        wet = self.r.get("wet", [])
        if not wet:
            raise ValueError("Add at least one processed guitar recording.")
        if self.task == "compare" and len(wet) < 2:
            raise ValueError("Select two or more takes for blind comparison.")
        if self.task in ("match", "ir") or (self.task == "compare" and self.ref is not None):
            self.target()
        for i, path in enumerate(wet):
            if i in self.skip_wet:
                continue
            self.note("Measuring take " + str(i + 1), 0.13 + 0.48 * i / len(wet))
            name = self.label(i, path, Path(path).stem)
            try:
                x = self.audio(path, "wet_start", recording=name)
            except ValueError as exc:
                if (
                    len(wet) == 1
                    or self.task == "scan"
                    or not str(exc).startswith("Silent or invalid recording")
                ):
                    raise
                self.excluded.append(dict(name=name, reason=str(exc)))
                continue
            self.input_level(name, x)
            if self.task in ("compare", "scan"):
                d = self.add(name, x)
                description = self.desc(x)
                d["metrics"] = description["metrics"]
                if self.task == "compare" and self.ref is not None:
                    self.follow(x)
                    d.update(self.evaluate(x))
                if self.task == "scan":
                    if self.di is not None and len(x) != len(self.di):
                        raise ValueError(
                            "The DI and indexed export have different durations after offsets. Trim them to the same length or omit the DI."
                        )
                    response = dynamics(x, self.di)
                    d["dynamics"] = response
                    ident = (
                        self.r["models"][i]
                        if self.r.get("models")
                        else "file-" + hashlib.sha256(x.tobytes()).hexdigest()[:16]
                    )
                    d["model"] = ident
                    self.stage(
                        {"id": ident},
                        getattr(self, "fingerprint", "external"),
                        "exported " + safe(self.r["setting"])
                        if self.r.get("setting")
                        else "exported",
                        "imported",
                        dict(description, name=name, dynamics=response),
                    )
            elif self.task in ("match", "ir"):
                self.consider(name, x, i + 1)
                if self.task == "ir" and self.work:
                    self.portable_match(i + 1)
                    self.work.clear()
        if self.task == "compare" and sum(c["role"] == "take" for c in self.clips) < 2:
            raise ValueError("At least two audible takes are required for comparison.")
        if self.task == "match":
            self.portable_match()

    def standard(self):
        import rig

        files = self.r.get("presets", [])
        if not files:
            raise ValueError("Provide trusted .vstpreset files from your DAW.")
        if self.task == "match":
            self.target()
        trim = self.opt("trim", 0)
        raw = self.di * 10 ** (trim / 20)
        seen = {}

        def reject(i, reason):
            name = self.label(i, files[i], Path(files[i]).stem)
            self.excluded.append(dict(name=name, reason=reason))

        def progress(msg, n):
            self.note(msg, 0.1 + 0.5 * n)

        for i, (name, y, source_digest) in enumerate(
            rig.standard_batch(self.mode, files, raw, progress, on_reject=reject)
        ):
            if y is None:
                continue
            name = self.label(i, files[i], name)
            self.input_level(name, y)
            preset_id = f"vst-{self.mode}-{source_digest}"
            digest = hashlib.sha256(y.tobytes()).hexdigest()
            if digest in seen and seen[digest][0] != preset_id:
                self.warnings.append(
                    f"{name} and {seen[digest][1]} produced identical audio. Different preset files can store the same sound. Check recall if a difference was expected."
                )
            seen[digest] = (preset_id, name)
            gain_only = rig.gain_only(raw, y)
            if gain_only:
                self.warnings.append(
                    f"{name} only changed the DI level. Check for a bypassed preset."
                )
                if self.task != "scan":
                    self.excluded.append(
                        dict(name=name, reason="Only the DI gain changed. Check for plugin bypass.")
                    )
                    continue
            if self.task == "match":
                self.consider(name, y, i + 1)
            else:
                d = self.add(name, y, model=preset_id)
                description = self.desc(y)
                d["metrics"] = description["metrics"]
                if self.task == "scan":
                    d["dynamics"] = dynamics(y, raw)
                    self.stage(
                        {"id": preset_id},
                        self.fingerprint,
                        f"{self.mode} trim={trim:g}",
                        "check gain" if gain_only else "rendered",
                        dict(
                            description,
                            name=name,
                            trim_db=trim,
                            render_digest=digest,
                            dynamics=d["dynamics"],
                        ),
                    )
        if not seen:
            raise ValueError(
                "No usable presets. "
                + " · ".join(e["name"] + " — " + e["reason"] for e in self.excluded)
            )
        if self.task == "match":
            self.portable_match()

    def consider(self, name, x, index=1):
        # Only the training phrase influences filter choice and ranking.
        # Retain the best three full recordings as we go, even in a 32-take batch.
        a, _ = self.split(x)
        if a.std() < 1e-6 or any(
            p["role"] == "fit" and part(x, p, "take_start").std() < 1e-6 for p in self.passages
        ):
            self.excluded.append(
                dict(name=name, reason="Silent fitting section. Check the take start.")
            )
            return
        self.follow(x)
        if self.extended:
            return self.joint(name, x, a, index)
        base = self.desc(a)
        initial = self.objective(a, base)
        best = (initial["error"], None, None, 0)
        amount = self.opt("strength", 0.85)
        cab = bool(self.r.get("amp_only"))
        steps = (
            [amount]
            if self.task == "ir"
            else sorted({0.35 * amount, 0.7 * amount, amount, min(1.25, 1.25 * amount)})
        )
        for amount in steps:
            h, curve = self.cabinet(a, base, amount, cab)
            fit = self.objective(convolve(a, h))
            self.trials.append(dict(name=name, strength=rnd(amount), fit=fit))
            if (best[1] is None and (cab or self.task == "ir")) or fit["error"] < best[0]:
                best = (fit["error"], h, curve, amount)
        self.contenders += 1
        self.work.append((best[0], name, x, best))
        self.work.sort(key=lambda r: r[0])
        del self.work[3:]

    def portable_match(self, first=1):
        if self.task == "match" and self.contenders > 3:
            self.warnings.append(
                "Only the three closest fits are exported. The trial log includes every evaluated take."
            )
        if not self.work:
            self.warnings.append("No usable fitting sections. Adjust the starting times and retry.")
        for rank, (selected_loss, name, x, solution) in enumerate(self.work, first):
            if self.task == "match":
                self.note(
                    "Evaluating finalist " + str(rank), 0.65 + 0.21 * (rank - 1) / len(self.work)
                )
            self.follow(x)
            d = self.add(name, x, "baseline")
            d.update(self.evaluate(x))
            if self.extended:
                self.finish_chain(rank, name, x, solution)
                if not self.r.get("retouch"):
                    self.clips[-1]["selection_error"] = selected_loss
                continue
            _, h, curve, amount = solution
            if h is None:
                d["selection_error"] = selected_loss
                self.warnings.append(name + " already scores better than the correction trials.")
                continue
            irname = f"Filter-{rank}.wav"
            wav(self.folder / irname, h, True)
            z = convolve(x, h)
            z *= min(0.85 / abs(z).max(), x.std() / max(1e-9, z.std()))
            out = self.add(name + " · fitted", z)
            out.update(
                self.evaluate(z),
                selection_error=selected_loss,
                curve=curve if isinstance(curve, list) else curve["average"],
                ir=irname,
                strength=rnd(amount),
                kind="Cabinet" if self.r.get("amp_only") else "Post EQ",
            )
            if isinstance(curve, dict):
                if "left" in curve:
                    out["stereo_ir"] = curve
                if "harmonics" in curve:
                    out["harmonics"] = curve["harmonics"]
                    if out["harmonics"].get("reason"):
                        self.warnings.append(out["harmonics"]["reason"])
                if "bands" in curve:
                    out["ir_bands"] = curve["bands"]
            if out["held"] and d["held"] and out["held"]["error"] > d["held"]["error"]:
                self.warnings.append(
                    name
                    + " fit was worse on the reserved section. Keep the baseline for comparison."
                )
        if self.extended:
            return
        self.result["ir_usage"] = (
            "Use in place of a cabinet on an amp-only signal."
            if self.r.get("amp_only")
            else "Post-EQ correction for a completed rig. Keep its cabinet and apply this filter after it."
        )
