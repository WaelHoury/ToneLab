"""Every job option in one place: validation, spelling help and a machine-readable guide."""

import difflib
from pathlib import Path

ALL = ("analyze", "profile", "scan", "reamp", "match", "ir", "effects", "compare", "pitch", "mono")
FIT = ("match", "ir")
SCORED = ("match", "ir", "compare")


def _n(lo, hi, note, tasks=ALL, whole=False, **more):
    kind = "integer" if whole else "number"
    return dict(type=kind, range=[lo, hi], note=note, tasks=list(tasks), **more)


def _b(note, tasks=ALL, **more):
    return dict(type="boolean", note=note, tasks=list(tasks), **more)


def _t(note, tasks=ALL, **more):
    return dict(type="text", note=note, tasks=list(tasks), **more)


def _c(choices, note, tasks=ALL, **more):
    return dict(type="choice", choices=list(choices), note=note, tasks=list(tasks), **more)


def _l(note, tasks=ALL, **more):
    return dict(type="list", note=note, tasks=list(tasks), **more)


OPTIONS = {
    "harmonic_ir": _b("Refine a broad fit using shared stable note partials.", FIT),
    "ir_bands": _l("Fine IR bells with hz, db and octaves (standard deviation).", FIT),
    "base_preset": _t(
        "Trusted Chain11 or Chain12 .at5p to refine as a new copy.", ("match",), modes=["at5"]
    ),
    "controls": dict(
        type="object",
        tasks=["match"],
        note="Fixed device controls by Node/Slot.Key in a base preset.",
    ),
    "vary": dict(
        type="object",
        tasks=["match"],
        note="Try lists of values for named controls on a base preset. All others stay fixed.",
    ),
    "cabinet_ir": _t(
        "Fixed custom cabinet A impulse for native chain or imported preset.",
        ("match",),
        modes=["at5"],
    ),
    "fixed_pedals": _l(
        "Ordered mandatory pedals with device id and optional settings.", ("match",)
    ),
    "amp_controls": dict(
        type="object",
        tasks=["match"],
        note="Lock native amp settings by exact amp name and saved parameter name.",
    ),
    "delay_mode": _c(
        ("LR", "Mono", "Stereo", "PingPong"), "Delay routing.", ("match",), modes=["at5"]
    ),
    "delay_filter": _n(20, 20000, "Delay filter in Hz.", ("match",)),
    "reverb_color": _n(20, 20000, "Reverb color in Hz.", ("match",)),
    "reverb_density": _n(0, 100, "Reverb density.", ("match",)),
    "cleanup": _c(
        ("inspect", "repair"),
        "Inspect recordings or smooth repeated buffer edges.",
        ("profile", "scan", "match", "ir", "compare", "reamp"),
    ),
    "block_sizes": _l("Repeated buffer sizes in frames at the recording’s original sample rate."),
    "blind_review": _b(
        "Prepare anonymous local listening files and a review form.", ("match", "compare", "ir")
    ),
    "review": dict(
        type="object",
        tasks=["match", "ir"],
        note="Apply an approved blind review by session, choice and direction.",
    ),
    "task": _c(ALL, "What to do."),
    "mode": _c(
        ("audio", "at5", "tonex", "amplitube"),
        "audio needs no plugin. at5 searches AmpliTube 5.10.8 offline.",
        default="audio",
    ),
    "allow_plugin": _b("Required true for every mode except audio.", ("scan", "reamp", "match")),
    "title": _t("Session title."),
    "reference": _t("Local recording to match.", ("analyze", "effects", *SCORED, "pitch")),
    "start": _n(0, 86400, "Reference start in seconds.", default=0),
    "seconds": _n(0.5, 180, "Length used from every file.", default=20),
    "channel": _c(
        ("mix", "left", "right", "center", "side", "guitar"),
        "Reference channel. guitar needs local Demucs.",
        default="mix",
    ),
    "low": _n(45, 350, "Lowest expected pitch in Hz.", default=69),
    "di": _t("Unprocessed guitar recording.", ("profile", "scan", "reamp", "match")),
    "di_start": _n(0, 86400, "DI start in seconds.", default=0),
    "di_channel": _c(("mix", "left", "right"), "DI channel.", default="mix"),
    "wet": _l("Processed recordings.", ("scan", *SCORED, "pitch", "mono")),
    "wet_start": _n(0, 86400, "Take start in seconds.", default=0),
    "take_labels": _l("One label per take."),
    "labels": dict(type="object", note="Labels by file path.", tasks=list(ALL)),
    "models": _l("TONEX model IDs from the catalog command.", ("scan", "match")),
    "presets": _l("Trusted .vstpreset files.", ("scan", "reamp", "match")),
    "focus": _c(("balanced", "punch", "sustain"), "Scoring emphasis.", SCORED, default="balanced"),
    "attack_bias": _n(-4, 4, "Extra pick attack in the target, dB.", FIT),
    "trim": _n(-18, 12, "Input level into the plugin, dB.", ("scan", "reamp", "match")),
    "gain": _n(0, 10, "Starting amp gain.", ("scan", "match"), default=4.5),
    "pickup": _c(("Neck", "Bridge", "Middle"), "Pickup stored with the result.", default="Neck"),
    "budget": _n(
        0, 120, "Search trials. With chain, the number of plugin renders.", ("match",), True
    ),
    "strength": _n(0, 1.25, "Cabinet or EQ correction strength.", FIT, default=0.85),
    "tilt": _n(-2, 2, "Extra correction slope, dB per octave.", FIT, default=0),
    "custom_ir": _b("Allow a fitted cabinet in at5 mode.", ("match",), default=True),
    "amp_only": _b("Takes have no cabinet. Fit one.", FIT),
    "ambience": _b("Search chorus, delay and reverb.", ("match",)),
    "ms": _n(50, 900, "Fixed delay time.", ("match",)),
    "delay": _n(0, 35, "Fixed delay mix.", ("match",)),
    "feedback": _n(0, 65, "Fixed delay feedback.", ("match",)),
    "room": _n(0, 35, "Fixed reverb mix.", ("match",)),
    "decay": _n(0.3, 6, "Fixed reverb decay in seconds.", ("match",)),
    "chorus": _n(0, 6, "Fixed chorus level.", ("match",)),
    "guitar": _t("Guitar name.", ("profile",)),
    "volume": _n(0, 10, "Guitar volume setting.", ("profile",), default=10),
    "tone": _n(0, 10, "Guitar tone setting.", ("profile",), default=10),
    "align": _b("Pair individual notes and write Notes.csv.", SCORED),
    "search": _b("Search drive, dynamics, EQ, space and supplied IRs together.", ("match",)),
    "use_preferences": _b("Apply a small bias from saved picks.", FIT),
    "sweep": _b("Measure two more gain settings per model.", ("scan",)),
    "retouch": _b("Apply the tone request directly to a take.", ("match",)),
    "preparation": _c(
        ("off", "survey", "focus", "combined", "harmonic"), "Reference cleanup.", default="off"
    ),
    "pan": _n(-1, 1, "Guitar position for reference cleanup."),
    "song_url": _t("Bookmark only. Nothing is downloaded."),
    "direction": _t("Tone request, such as 'less fizz, snappier attack'.", FIT),
    "passages": _l("Named phrases with role fit or held, start, take_start, seconds.", SCORED),
    "impulses": _l("Cabinet IR files for joint search on amp-only takes.", ("match",)),
    "resume": _t("Session ID of an interrupted audio search.", ("match",)),
    "parent": _t("Earlier version of this session."),
    "calibrate": _t("DI profile session to compare with.", ("profile",)),
    "setting": _t("Setting label for indexed exports.", ("scan",)),
    # 2.1
    "chain": _c(
        ("single", "dual", "auto"),
        "Search a complete AmpliTube chain: amps, pedals, cabinets, one or two amp paths and "
        "effects. auto keeps the second amp only when it clearly helps.",
        ("match",),
        modes=["at5"],
    ),
    "amps": _l(
        "AmpliTube amps by name from 'capabilities --devices', or ['auto'].",
        ("match",),
        modes=["at5"],
        needs="chain",
    ),
    "pedals": _l(
        "Pedal kinds the chain may use: acoustic, compressor, eq, drive. [] allows none.",
        ("match",),
        modes=["at5"],
        needs="chain",
    ),
    "stereo_ir": _b(
        "Fit left and right cabinet responses separately. With chain, on by default when the "
        "reference is stereo.",
        FIT,
    ),
    "width": _n(0, 1.5, "Reference stereo width to reproduce.", FIT, default=1.0, needs="stereo"),
    "mono_safe": _b(
        "Correct phase cancellation. Used by chain and by the mono task.",
        ("match", "mono"),
        default=True,
    ),
    "strings": _b(
        "Match every pick: attack, tone and ring per string. Automatic when enough picks pair. "
        "false turns it off.",
        SCORED,
    ),
    "reference_shift": _n(
        -12, 12, "Move the reference to the tuning of your take, in semitones. 0 is off.", SCORED
    ),
    "semitones": _n(
        -12,
        12,
        "Pitch change at the original tempo, 0.01 or more up or down. Omit it with a "
        "reference to detect it.",
        ("pitch",),
    ),
    "host_idle_minutes": _n(
        0, 120, "Keep AmpliTube loaded for later jobs. 0 closes it.", ("scan", "match"), default=20
    ),
}
# Inputs each kind of job cannot start without, with the message for a missing one.
_REFERENCE = ("reference", 1, "Add reference, the path of the recording to match.")
_SOURCE = ("reference", 1, "Add reference, the path of the recording to measure.")
_DI = ("di", 1, "Add di, the path of the unprocessed guitar recording.")
_WET = ("wet", 1, "Add at least one processed guitar recording in wet.")
_MODELS = ("models", 1, "Select TONEX amp models from the library. List their IDs in models.")
_AMPS = ("models or amps", 1, "Add at least one TONEX ID in models or AmpliTube amp in amps.")
_PRESETS = ("presets", 1, "Provide trusted .vstpreset files from your DAW in presets.")


def required(task, mode="audio", chain=False):
    """(option, least number of entries, message) for one kind of job."""
    if task in ("analyze", "effects"):
        return [_SOURCE]
    if task == "profile":
        return [_DI]
    if task == "compare":
        return [("wet", 2, "Select two or more takes for blind comparison in wet.")]
    if task in ("pitch", "mono"):
        return [("wet", 1, "Add at least one recording in wet.")]
    if task == "ir":
        return [_REFERENCE, _WET]
    target = [_REFERENCE] if task == "match" else []
    if mode == "audio":
        return [*target, _WET]
    if mode == "at5":
        return [*target, _DI, _AMPS if chain else _MODELS]
    return [*target, _DI, _PRESETS]


def missing(req):
    """Inputs this job still needs. Call it after check()."""

    def count(key):
        v = req.get(key)
        return len(v) if isinstance(v, list) else int(v is not None and bool(str(v).strip()))

    need = required(req["task"], req.get("mode", "audio"), bool(req.get("chain")))
    if req.get("base_preset"):
        need = [_REFERENCE, _DI]
    return [
        dict(option=key, message=text)
        for key, least, text in need
        if sum(count(k) for k in key.split(" or ")) < least
    ]


# Harmless form fields and notes. Callers may add their own data under x_ keys.
FORM = {"consent", "resume_id", "note", "notes", "comment", "id"}
CHAIN_ONLY = ("amps", "pedals")

EXAMPLES = {
    "refine a preset": dict(
        task="match",
        mode="at5",
        base_preset="C:/music/starting.at5p",
        reference="C:/music/target.wav",
        di="C:/music/di.wav",
        allow_plugin=True,
        controls={"RackMaster/Slot1.DelayTime": 320},
        vary={"RackMaster/Slot1.Mix": [8, 12, 16]},
        harmonic_ir=True,
        blind_review=True,
        cleanup="inspect",
    ),
    "precision correction": dict(
        task="ir",
        reference="C:/music/target.wav",
        wet=["C:/music/amp.wav"],
        harmonic_ir=True,
        ir_bands=[dict(hz=2100, db=-1, octaves=0.12)],
    ),
    "complete chain": dict(
        task="match",
        mode="at5",
        allow_plugin=True,
        chain="auto",
        reference="C:/music/reference.wav",
        di="C:/music/dry-guitar.wav",
        models=["<TONEX model id>", "<second id>"],
        pedals=["acoustic", "compressor", "eq"],
        ambience=True,
        budget=60,
        seconds=20,
    ),
    "left and right cabinet": dict(
        task="ir",
        reference="C:/music/reference.wav",
        wet=["C:/music/cabless-amp.wav"],
        amp_only=True,
        stereo_ir=True,
        width=1.0,
    ),
    "hear a take in another tuning": dict(
        task="pitch", wet=["C:/music/take.wav"], semitones=1, seconds=20
    ),
    "detect the tuning difference": dict(
        task="pitch", wet=["C:/music/take.wav"], reference="C:/music/reference.wav"
    ),
    "check and repair mono playback": dict(task="mono", wet=["C:/music/stereo-take.wav"]),
    "compare every pick": dict(
        task="compare",
        reference="C:/music/reference.wav",
        wet=["C:/music/a.wav", "C:/music/b.wav"],
        strings=True,
        align=True,
    ),
    "fit in the tuning of the take": dict(
        task="match",
        reference="C:/music/reference.wav",
        wet=["C:/music/take.wav"],
        reference_shift=-1,
        direction="snappier attack but smooth",
    ),
}


def unknown(req):
    """Split unrecognized keys into likely typos and unexplained extras."""
    typos, extras = {}, []
    for key in req:
        if key in OPTIONS or key in FORM or str(key).startswith(("x_", "x-", "_")):
            continue
        near = difflib.get_close_matches(str(key), OPTIONS, 1, 0.76)
        if near:
            typos[key] = near[0]
        else:
            extras.append(str(key)[:60])
    return typos, extras


def check(req):
    """Reject misspelled or misplaced options before any audio or plugin work."""
    typos, _ = unknown(req)
    if typos:
        raise ValueError(
            " ".join(f"Unknown option {k}. Did you mean {v}?" for k, v in typos.items())
            + " Run 'capabilities' for the full list."
        )
    for key, value in req.items():
        o = OPTIONS.get(key)
        if not o:
            continue
        if o["type"] in ("number", "integer"):
            lo, hi = o["range"]
            # The comparison also rejects NaN, infinity and integers too large for a float.
            if type(value) not in (int, float) or not lo <= value <= hi:
                raise ValueError(f"{key} must be a number between {lo:g} and {hi:g}.")
            if o["type"] == "integer" and int(value) != value:
                raise ValueError("Trial count must be a whole number.")
        if o["type"] == "text" and not isinstance(value, (str, Path, type(None))):
            # Labels were always turned into text. Paths, requests and IDs were not.
            if key not in LABELS or isinstance(value, (list, dict)):
                raise ValueError(f"{key} must be text in quotes, not {_kind(value)}.")
        if key in NEW:
            _new(key, value, o, req)


LABELS = ("title", "guitar", "setting")


def _kind(value):
    names = {bool: "true or false", int: "a number", float: "a number", list: "a list"}
    return names.get(type(value), "an object")


NEW = (
    "base_preset",
    "cleanup",
    "blind_review",
    "cabinet_ir",
    "harmonic_ir",
    "delay_mode",
    "chain",
    "amps",
    "pedals",
    "stereo_ir",
    "width",
    "mono_safe",
    "strings",
    "reference_shift",
    "semitones",
    "host_idle_minutes",
)


def _new(key, value, o, req):
    if o["type"] == "boolean" and type(value) is not bool:
        raise ValueError(key + " expects true or false.")
    if o["type"] == "choice" and value not in o["choices"]:
        raise ValueError(f"{key} accepts " + ", ".join(o["choices"]) + ".")
    if o["type"] == "list" and (
        not isinstance(value, list)
        or len(value) > 32
        or any(not isinstance(v, str) or not v.strip() for v in value)
    ):
        raise ValueError(f"{key} must be a list of names.")
    if value is False or key == "mono_safe":
        return
    if req["task"] not in o["tasks"]:
        raise ValueError(f"{key} works with " + ", ".join(o["tasks"]) + f", not {req['task']}.")
    if "modes" in o and req.get("mode", "audio") not in o["modes"]:
        raise ValueError(f"{key} needs mode " + " or ".join(o["modes"]) + ".")


def warnings(req):
    _, extras = unknown(req)
    return (
        ["Ignored unknown options: " + ", ".join(extras) + ". Run 'capabilities' for the list."]
        if extras
        else []
    )


def capabilities():
    """Everything another program or AI model needs to write a valid job."""
    from config import VERSION

    return dict(
        version=VERSION,
        usage=dict(
            run="app.py run job.json (or - for stdin). Prints a JSON summary.",
            check="app.py check job.json. Validates without opening audio or plugins.",
            controls="app.py controls PRESET.at5p. Read editable keys and values.",
            revision="app.py revision SESSION Sample-01 'less fizz'. Draft only, no rendering.",
            devices="app.py capabilities --devices. Pedals and amps found in your own presets.",
            catalog="app.py catalog 'query' --amps. TONEX model IDs.",
            host="app.py host status|start --allow-plugin|stop. The warm AmpliTube process.",
        ),
        options=OPTIONS,
        required={
            f"{task} · {mode}{' · chain' if chain else ''}": {
                key: least for key, least, _ in required(task, mode, chain)
            }
            for task in ALL
            for mode in ("audio", "at5", "tonex", "amplitube")
            for chain in (False, True)
            if (task != "reamp" if mode == "audio" else task in ("scan", "reamp", "match"))
            and (not chain or (task, mode) == ("match", "at5"))
        }
        | {"match · at5 · refinement": {"reference": 1, "di": 1, "base_preset": 1}},
        examples=EXAMPLES,
        results=dict(
            file="result.json in the session folder",
            clips="Rendered takes. fit is the search passage, held the reserved passage. Lower is "
            "closer. verified means AmpliTube recalled the saved preset exactly.",
            chain="Stages with settings, error, status (accepted, rejected, failed, unsupported, "
            "skipped), reason, renders used, comparison with the starting rig and confidence.",
            strings="Per-pick agreement for each take. Strings.csv lists every pick.",
            mono="Mono compatibility per take: verdict, loss_db, cancelled bands.",
            pitch="Onset drift, tuning error and transient change after a pitch shift.",
            excluded="Everything rejected, with the reason.",
            warnings="Limits of this result. Read them before trusting a score.",
        ),
        rules=[
            "Plugin modes need allow_plugin=true and closed AmpliTube and TONEX applications.",
            "Unknown options that resemble a real one stop the job. Others are listed in warnings.",
            "Keys that start with x_ are yours. ToneLab ignores them.",
            "Judge a match by held, then by listening. fit was used for the search.",
        ],
    )
