"""ToneLab desktop launcher and local command line. No account or network service required."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager

from config import (
    CONFIG_WARNING,
    DATA,
    DEMUCS,
    LIBRARY,
    PRESETS,
    ROOT,
    RUNS,
    TASKS,
    TEMPLATES,
    VERSION,
    WEIGHTS,
    Path,
    audio_only,
    catalog,
    dump,
    host_record,
    ik_idle,
    init,
    prints,
    read,
    render_lock,
    safe,
    still_safe,
    vst_version,
)


def report(folder):
    """Prevent broken or unfinished sessions from blocking the studio on startup."""
    status = folder / "state.json"
    if status.exists() and read(status).get("status") != "done":
        raise ValueError("This session has not completed.")
    d = read(folder / "result.json")
    if (
        not isinstance(d, dict)
        or d.get("id") != folder.name
        or d.get("task") not in TASKS
        or d.get("mode") not in ("audio", "amplitube", "tonex", "at5")
        or not isinstance(d.get("title"), str)
        or not isinstance(d.get("created"), (float, int))
        or not math.isfinite(d["created"])
        or not isinstance(d.get("time"), dict)
        or any(
            not isinstance(d.get(k), list)
            for k in ("clips", "trials", "warnings", "artifacts", "excluded")
        )
    ):
        raise ValueError("Incomplete session report.")
    for role in ("reference", "di"):
        if role in d:
            section = d[role]
            if (
                not isinstance(section, dict)
                or not isinstance(section.get("metrics"), dict)
                or any(
                    not isinstance(section.get(k), list)
                    for k in ("spectrum", "notes", "pitch", "events")
                )
            ):
                raise ValueError("Incomplete analysis data.")
    if "profile" in d and not isinstance(d["profile"].get("groups"), list):
        raise ValueError("Invalid guitar profile.")
    for c in d["clips"]:
        if (
            not isinstance(c, dict)
            or not all(c.get(key) for key in ("file", "audition", "role", "duration", "wave"))
            or any(not (folder / c[k]).is_file() for k in ("file", "audition"))
        ):
            raise ValueError("Incomplete session audio.")
        if c.get("preset"):
            p = (folder / c["preset"]).resolve()
            try:
                intact = (
                    p.parent == folder.resolve()
                    and p.is_file()
                    and hashlib.sha256(p.read_bytes()).hexdigest() == c.get("digest")
                )
            except OSError:
                intact = False
            if not intact:
                c["verified"] = False
                if c["preset"] in d["artifacts"]:
                    d["artifacts"].remove(c["preset"])
                c.pop("preset", None)
                c.pop("digest", None)
                d["warnings"].append(
                    "A preset is missing or changed. Its download and install controls were removed."
                )
        if c.get("ir_b") and not (folder / c["ir_b"]).is_file():
            del c["ir_b"]
        if c.get("ir") and not (folder / c["ir"]).is_file():
            del c["ir"]
            c["missing_ir"] = True
            d["warnings"].append("An exported IR file is missing.")
    if "verified_presets" in d:
        d["verified_presets"] = sum(c.get("verified") is True for c in d["clips"])
    return d


def history():
    out = []
    for f in sorted(RUNS.glob("*/result.json"), reverse=True):
        try:
            d = report(session(f.parent.name))
            out.append(
                {k: d[k] for k in ("id", "title", "task", "created", "mode")}
                | {
                    "profile": d.get("profile"),
                    "reference": bool(d.get("reference")),
                    "version": d.get("version", "1"),
                    "parent": d.get("parent"),
                }
            )
        except (KeyError, ValueError, OSError, AttributeError, TypeError, OverflowError):
            continue
    out.sort(key=lambda d: d["created"], reverse=True)
    return out


def session(sid):
    if not isinstance(sid, str) or not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}", sid):
        raise ValueError("Invalid session identifier")
    folder = RUNS / sid
    if not folder.is_dir() or folder.resolve().parent != RUNS.resolve():
        raise ValueError("No such session")
    return folder


def choose(sid, file, install=False):
    f = session(sid)
    d = report(f)
    clip = next(
        (c for c in d["clips"] if c["file"] == file and c["role"] in ("take", "baseline")), None
    )
    if not clip:
        raise ValueError("Select an audition take.")
    if not install:
        pref = dict(file=file, name=clip["name"], saved=time.time())
        dump(f / "preference.json", pref)
        return pref
    if audio_only():
        raise ValueError("Installing presets is disabled in this audio-only instance.")
    if clip.get("verified") is not True or not re.fullmatch(
        r"ToneLab-\d+\.at5p", clip.get("preset", "")
    ):
        raise ValueError("Only a verified AT5 preset can be copied.")
    if not re.fullmatch(r"Take-\d+\.wav", file):
        raise ValueError("Invalid take identifier")
    with preset_access():
        if not PRESETS.is_dir() or vst_version() != "5.10.8":
            raise ValueError("Check your AmpliTube version and preset folder.")
        preset = (f / clip["preset"]).resolve()
        if preset.parent != f.resolve():
            raise ValueError("Preset is outside this session.")
        payload = preset.read_bytes()
        if not clip.get("digest") or hashlib.sha256(payload).hexdigest() != clip["digest"]:
            raise ValueError("Preset changed after verification.")
        path = PRESETS / (
            "ToneLab - " + safe(d["title"], 34) + " - " + sid[-8:] + " " + file[5:7] + ".at5p"
        )
        # Exclusive copy. Never replace an existing file.
        target = path.open("xb")
        try:
            with target:
                if target.write(payload) != len(payload):
                    raise OSError("Incomplete preset copy")
        except OSError:
            path.unlink(missing_ok=True)
            raise
    return dict(installed=str(path))


@contextmanager
def preset_access():
    """Full vendor check before a preset is copied. An idle warm host may stay loaded."""
    if host_record():
        from renderhost import exclusive

        with exclusive() as owner:
            if owner:
                still_safe(own=owner)
            else:
                ik_idle()
            yield
        return
    with render_lock():
        ik_idle()
        yield


def doctor():
    import importlib.util

    available = lambda k: importlib.util.find_spec(k) is not None
    status = {k: available(k) for k in ("numpy", "scipy", "soundfile", "pyloudnorm", "pedalboard")}
    status.update(
        version=VERSION,
        python=sys.version.split()[0],
        data=str(DATA),
        audio_only=audio_only(),
        catalog=not audio_only() and LIBRARY.is_file(),
        templates=all((TEMPLATES / (k + ".at5p")).is_file() for k in ("native", "space")),
        demucs=WEIGHTS.is_file()
        and DEMUCS.is_file()
        and (DEMUCS != Path(sys.executable) or available("demucs")),
        at_version=vst_version(),
        ffmpeg=bool(shutil.which("ffmpeg")),
    )
    if CONFIG_WARNING:
        status["warning"] = CONFIG_WARNING
    return status


def query(q="", category="", amps=False, limit=120, offset=0):
    if not 1 <= limit <= 10000 or offset < 0:
        raise ValueError("Invalid catalog page.")
    idx = prints()
    data = catalog(q, category, amps)
    for row in data:
        row["print"] = idx.get(row["id"])
    return dict(count=len(data), items=data[offset : offset + limit], indexed=len(idx))


def worker(folder):
    req = None

    def progress(msg, n):
        if (folder / "cancel").exists():
            raise InterruptedError("Cancelled between processing steps.")
        dump(folder / "state.json", dict(status="working", message=msg, progress=n))

    try:
        from engine import Session

        req = read(folder / "job.json")
        Session(req, folder, progress, persistent=True).run()
        dump(folder / "state.json", dict(status="done", progress=1, message="Ready"))
        return 0
    except Exception as e:
        traceback.print_exc()
        dump(
            folder / "state.json",
            dict(
                status="failed",
                message=str(e) or type(e).__name__,
                progress=0,
                resumable=any(folder.glob("Trials-*.json")) and req.get("mode", "audio") == "audio"
                if isinstance(req, dict)
                else False,
            ),
        )
        return 1


def dispatch(req):
    from engine import folder_new, limits, ready

    limits(req)
    if req.get("mode", "audio") != "audio" and req.get("allow_plugin") is not True:
        raise ValueError("Plugin jobs require allow_plugin=true. This may open the vendor library.")
    ready(req)
    f = folder_new()
    dump(f / "job.json", req)
    dump(f / "state.json", dict(status="working", message="Starting a local worker", progress=0))
    with (f / "run.log").open("wb") as log:
        proc = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "app.py"), "_worker", f.name],
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return f, proc


def state(folder, proc):
    exited = proc.poll() is not None
    try:
        d = read(folder / "state.json")
    except PermissionError:
        # A busy status file must not detach the CLI from a live renderer.
        # After exit, always require the actual final status.
        if exited:
            raise
        if proc.poll() is not None:
            return state(folder, proc)
        return dict(status="working", message="Waiting for worker progress", progress=0)
    if exited and d["status"] == "working":
        d = dict(
            status="failed",
            message="Worker stopped unexpectedly. Review the local run.log.",
            progress=0,
        )
        dump(folder / "state.json", d)
    return d


def run_cli(req):
    if not isinstance(req, dict):
        raise ValueError("A job must be a JSON object.")
    if req.get("mode", "audio") != "audio" and req.get("allow_plugin") is not True:
        raise ValueError("Plugin jobs require allow_plugin=true. This may open the vendor library.")
    f, proc = dispatch(req)
    print("Session " + f.name, file=sys.stderr, flush=True)
    prev = ""
    try:
        while proc.poll() is None:
            v = state(f, proc)
            if v["message"] != prev:
                print(v["message"], file=sys.stderr, flush=True)
                prev = v["message"]
            time.sleep(0.35)
    except KeyboardInterrupt:
        (f / "cancel").touch()
        raise
    d = state(f, proc)
    if d["status"] != "done":
        raise ValueError(d["message"] + " See " + str(f / "run.log"))
    res = read(f / "result.json")
    return dict(
        session=str(f),
        report=str(f / "result.json"),
        version=VERSION,
        summary={
            k: res[k]
            for k in (
                "blind_review",
                "recordings",
                "review",
                "calibration",
                "preparation",
                "song",
                "preferences",
                "direction",
                "retouch",
                "validation",
                "effects",
                "parent",
                "verified_presets",
                "strings",
                "reference_shift",
                "pitch",
                "mono",
                "render_host",
            )
            if k in res
        }
        | ({"chain": chain_summary(res["chain"])} if "chain" in res else {}),
        time=res["time"],
        warnings=res["warnings"],
        excluded=res["excluded"],
        clips=[
            {
                k: ({j: w for j, w in v.items() if j != "rows"} if k == "alignment" else v)
                for k, v in c.items()
                if k not in ("wave", "curve")
            }
            for c in res["clips"]
        ],
    )


def devices():
    """Pedals and amps found in the user's own presets. Reads files only."""
    if audio_only():
        raise ValueError("Plugin features are disabled in this audio-only instance.")
    from chain import Palette

    p = Palette(PRESETS)
    return dict(
        support=p.support(),
        pedals={
            k: dict(kind=d["kind"], id=d["id"], seen=d["seen"], ranges=d["ranges"])
            for k, d in p.devices.items()
            if d["kind"] in ("acoustic", "compressor", "eq", "drive")
        },
        amps={
            k: dict(
                controls=sorted(d["controls"]),
                styles=d["styles"],
                seen=d["seen"],
                parameters=d["attrib"],
            )
            for k, d in p.amps.items()
        },
        note="Use amp names in 'amps'. TONEX models come from the catalog command.",
    )


def chain_summary(d):
    """Keep CLI output short. Every stage with its settings stays in result.json."""
    counts = {}
    for row in d["stages"]:
        key = row["stage"] + " · " + row["status"]
        counts[key] = counts.get(key, 0) + 1
    return dict({k: v for k, v in d.items() if k not in ("stages", "support")}, stages=counts)


def _present(path):
    try:
        return Path(path).is_file()
    except (OSError, ValueError):
        return False


def check_job(req):
    """Validate a job without opening audio or plugins. The fields are always the same."""
    import options
    from engine import limits

    d = dict(
        valid=False,
        problems=[],
        missing_options=[],
        missing_files=[],
        warnings=[],
        opens_plugin=False,
        needs_consent=False,
    )
    try:
        limits(req)
    except (ValueError, TypeError) as exc:
        return dict(d, problems=[str(exc)], problem=str(exc), help="capabilities")
    lack = options.missing(req)
    d["missing_options"] = [v["option"] for v in lack]
    d["missing_files"] = [
        str(p)
        for k in ("reference", "di", "wet", "presets", "impulses", "base_preset", "cabinet_ir")
        for p in (req.get(k) if isinstance(req.get(k), list) else [req.get(k)])
        if p and str(p).strip() and not _present(p)
    ]
    problems = [v["message"] for v in lack] + ["File not found: " + p for p in d["missing_files"]]
    for k in ("resume", "parent", "calibrate"):
        if req.get(k):
            try:
                session(req[k])
            except ValueError as exc:
                problems.append(f"{k}: {exc}")
    d["opens_plugin"] = req.get("mode", "audio") != "audio"
    d["needs_consent"] = d["opens_plugin"] and req.get("allow_plugin") is not True
    if d["needs_consent"]:
        problems.append("Plugin jobs require allow_plugin=true. This may open the vendor library.")
    d.update(valid=not problems, problems=problems, warnings=options.warnings(req))
    return dict(d, problem=" ".join(problems), help="capabilities") if problems else d


def main():
    init()
    parser = argparse.ArgumentParser(description="ToneLab · local guitar tone analysis")
    sub = parser.add_subparsers(dest="cmd")
    parser.add_argument("--version", action="version", version=VERSION)
    for key in ("doctor", "history", "index", "templates", "preferences"):
        sub.add_parser(key)
    a = sub.add_parser("capabilities", help="Every job option, limit and example as JSON")
    a.add_argument("--devices", action="store_true", help="List pedals and amps in your presets")
    a = sub.add_parser(
        "revision", help="Draft a follow-up job from blind feedback without rendering."
    )
    a.add_argument("session")
    a.add_argument("choice")
    a.add_argument("direction")
    a.add_argument("--notes", default="")
    sub.add_parser("controls", help="Inspect editable AT5 preset fields").add_argument("preset")
    sub.add_parser("check", help="Validate a job file without running it").add_argument("job")
    for key in ("song", "tune", "benchmark", "demo"):
        sub.add_parser(key).add_argument("value")
    a = sub.add_parser(
        "library", help="All measured settings by model, pickup profile and intensity"
    )
    a.add_argument("--reference")
    a.add_argument("--profile")
    a.add_argument("--query", default="")
    a.add_argument("--touch", choices=["all", "soft", "medium", "hard"], default="all")
    a.add_argument("--exact", action="store_true")
    a.add_argument("--focus", default="balanced")
    a.add_argument("--limit", type=int, default=20)
    a = sub.add_parser("replay", help="Apply a local DSP recipe to another amp export")
    a.add_argument("recipe")
    a.add_argument("audio")
    a.add_argument("output")
    a.add_argument("--ir", action="append", default=[])
    a.add_argument("--start", type=float, default=0)
    a.add_argument("--seconds", type=float, default=20)
    serve = sub.add_parser("serve")
    serve.add_argument("--no-browser", action="store_true")
    serve.add_argument(
        "--audio-only",
        action="store_true",
        help="Disable vendor catalog, plugin and preset installation in this instance.",
    )
    serve.add_argument("--port", type=int, default=0)
    c = sub.add_parser("catalog")
    c.add_argument("query", nargs="?", default="")
    c.add_argument("--category", default="")
    c.add_argument("--amps", action="store_true")
    c.add_argument("--limit", type=int, default=50)
    a = sub.add_parser("_host")
    a.add_argument("minutes", nargs="?", type=float, default=20)
    a = sub.add_parser("host", help="Status of the warm offline AmpliTube process")
    a.add_argument("action", nargs="?", choices=("status", "start", "stop"), default="status")
    a.add_argument("--allow-plugin", action="store_true")
    a.add_argument("--minutes", type=float, default=20, help="Close after this idle time")
    for key in ("_worker", "show", "prefer", "install"):
        a = sub.add_parser(key)
        a.add_argument("id")
        if key in ("prefer", "install"):
            a.add_argument("file")
        if key == "install":
            a.add_argument("--confirm-new-preset", action="store_true", required=True)
    a = sub.add_parser("run")
    a.add_argument("job", help="Local JSON file or - for stdin")
    a = sub.add_parser("survey", help="Audition stereo channels and locate exposed phrases")
    a.add_argument("source")
    a.add_argument("--out", required=True)
    a.add_argument("--start", default="0")
    a.add_argument("--seconds", type=float, default=20)
    a.add_argument("--low", type=float, default=69)
    a = sub.add_parser("shortlist", help="Rank previously measured sounds against a reference")
    a.add_argument("id")
    a.add_argument("--profile")
    a.add_argument("--focus", choices=["sustain", "punch", "balanced"], default="balanced")
    a.add_argument("--query", default="")
    a.add_argument("--limit", type=int, default=8)
    a = sub.add_parser("reel", help="Make a matched audition file and cue sheet")
    a.add_argument("id")
    a.add_argument("--seconds", type=float, default=4)
    args = parser.parse_args()
    if args.cmd == "_worker":
        return worker(session(args.id))
    if args.cmd == "_host":
        from renderhost import main as host_main

        return host_main(args.minutes)
    if args.cmd == "host":
        import renderhost

        if args.action == "start":
            if not args.allow_plugin:
                raise ValueError("Add --allow-plugin. This opens the vendor plugin and library.")
            if not 0 < args.minutes <= 120:
                raise ValueError("Choose 1 to 120 idle minutes.")
            shown = set()

            def note(message, *_):
                text = message.split(" · ")[0]
                if text not in shown:
                    shown.add(text)
                    print(message, file=sys.stderr, flush=True)

            renderhost.Client(note, idle_minutes=args.minutes).close()
        d = renderhost.stop() if args.action == "stop" else renderhost.status()
    if args.cmd in (None, "serve"):
        if getattr(args, "audio_only", False):
            os.environ["TONELAB_AUDIO_ONLY"] = "1"
        from desktop import serve_local

        return serve_local(getattr(args, "port", 0), not getattr(args, "no_browser", False))
    if args.cmd == "doctor":
        import renderhost

        d = dict(doctor(), render_host=renderhost.status())
    if args.cmd == "capabilities":
        import options

        d = options.capabilities()
        if args.devices:
            d = devices()
    if args.cmd == "revision":
        from listening import revision

        d = revision(args.session, args.choice, args.direction, args.notes)
    if args.cmd == "controls":
        from refinement import controls, read_preset

        d = controls(read_preset(args.preset))
    if args.cmd == "check":
        try:
            job = (
                json.loads(sys.stdin.read().lstrip("\ufeff"))
                if args.job == "-"
                else read(Path(args.job))
            )
        except (OSError, ValueError) as exc:
            # A script that reads JSON should get JSON for an unreadable job as well.
            text = f"The job is not a readable JSON file. {exc}"
            d = dict(valid=False, problems=[text], problem=text, help="capabilities")
        else:
            d = check_job(job)
    if args.cmd in ("demo", "benchmark"):
        from benchmark_real import demo, evaluate

        d = (
            evaluate(args.value)
            if args.cmd == "benchmark"
            else run_cli(demo(Path(args.value).resolve()))
        )
    if args.cmd == "song":
        from preparation import metadata

        d = metadata(args.value)
    if args.cmd in ("preferences", "library", "tune"):
        from musician import interpret, library, listening_profile

        if args.cmd == "tune":
            d = interpret(args.value)
        if args.cmd == "preferences":
            d = listening_profile()
        if args.cmd == "library":
            d = library(
                args.reference,
                args.profile,
                args.query,
                args.focus,
                args.touch,
                args.limit,
                args.exact,
            )
    if args.cmd == "replay":
        import soundfile as sf

        from audioio import SR, load
        from optimizer import render
        from studio import read_irs

        settings = read(Path(args.recipe))
        if settings.get("rate") != SR:
            raise ValueError("Choose a 48 kHz ToneLab recipe.")
        if Path(args.output).suffix.lower() != ".wav":
            raise ValueError("Use a new WAV output.")
        y = render(
            load(args.audio, args.start, args.seconds), settings["recipe"], read_irs(args.ir)
        )
        with Path(args.output).open("xb") as file:
            sf.write(file, y, SR, format="WAV", subtype="FLOAT")
        d = dict(
            file=args.output,
            peak=float(abs(y).max()),
            note="Raw render. Check headroom before playback.",
        )
    if args.cmd == "templates":
        from rig import template

        d = {name: template(name).tag == "Preset" for name in ("native", "space")}
        d["note"] = (
            "Template structure checked offline. Plugin access and recall require a separate opt-in test."
        )
    if args.cmd == "history":
        d = history()
    if args.cmd == "index":
        d = prints()
    if args.cmd == "catalog":
        d = query(args.query, args.category, args.amps, args.limit)
    if args.cmd == "show":
        d = report(session(args.id))
    if args.cmd in ("survey", "shortlist", "reel"):
        import assist

        if args.cmd == "survey":
            d = assist.survey(args.source, args.start, args.seconds, args.low, args.out)
        if args.cmd == "shortlist":
            d = assist.shortlist(
                session(args.id),
                args.focus,
                args.limit,
                args.query,
                session(args.profile) if args.profile else None,
            )
        if args.cmd == "reel":
            d = assist.reel(session(args.id), args.seconds)
    if args.cmd in ("install", "prefer"):
        d = choose(args.id, args.file, args.cmd == "install")
    if args.cmd == "run":
        d = run_cli(
            json.loads(sys.stdin.read().lstrip("\ufeff"))
            if args.job == "-"
            else read(Path(args.job))
        )
    print(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False))
    if args.cmd == "check" and not d["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        sys.exit(main())
    except Exception as ex:
        print(f"ToneLab · {ex}", file=sys.stderr)
        sys.exit(1)
