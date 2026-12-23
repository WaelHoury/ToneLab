"""Refine a user-supplied AT5 preset without replacing its source or unrelated devices."""

import hashlib
import re
import uuid
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

import rig
from audioio import wav
from config import SR, dump
from precision import refine
from stereo import plugin_ir

NODE = re.compile(
    r"(?:Amp[AB]/Amp|Cab[AB]/Cab|(?:Stomp(?:A[12]|B[123]|Stereo)|Rack(?:A|B|Master)|LoopFx[AB])/Slot[0-9]+|Input|Output|Studio)"
)
PROTECTED = (
    "guid",
    "buffer",
    "model",
    "file",
    "path",
    "name",
    "fullscreen",
    "preset",
    "loadcomplete",
)


def read_preset(path):
    p = Path(path)
    if p.suffix.lower() != ".at5p" or not p.is_file() or p.stat().st_size > 200000:
        raise ValueError("Choose a local .at5p preset under 200 KB.")
    data = p.read_bytes()
    if b"<!" in data or b"\x00" in data:
        raise ValueError("Use a plain UTF-8 AT5 preset.")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError("Unreadable AT5 preset.") from exc
    if (
        root.tag != "Preset"
        or root.get("Format") != "at5p"
        or root.find("Chain") is None
        or root.find("Chain").get("Preset") not in ("Chain11", "Chain12")
    ):
        raise ValueError("Choose a Chain11 or Chain12 AT5 preset.")
    required = ["Input", "Output", "AmpA/Amp", "CabA/Cab", "RackMaster"]
    if root.find("Chain").get("Preset") == "Chain12":
        required += ["AmpB/Amp", "CabB/Cab", "Studio"]
    if any(root.find(k) is None for k in required):
        raise ValueError("Incomplete preset routing.")
    return root


def numeric(value):
    return type(value) in (float, int) and -192 <= value <= 192000


def editable(k, v):
    return (
        k != "ID"
        and not k.endswith("ID")
        and not any(k.lower().endswith(w) for w in PROTECTED)
        and (
            v in ("LR", "Mono", "Stereo", "PingPong", "On", "Off")
            or re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", v) is not None
        )
    )


def controls(root):
    result = {}
    for bank in root:
        for node in [bank, *bank]:
            path = bank.tag if node is bank else bank.tag + "/" + node.tag
            if NODE.fullmatch(path):
                dual = root.find("Chain").get("Preset") == "Chain12"
                if not dual and bank.tag in {"AmpB", "CabB", "RackB", "LoopFxB"}:
                    continue
                for k, v in node.attrib.items():
                    if path == "Studio" and (
                        k.startswith("Cab3_") or not dual and k.startswith("Cab2_")
                    ):
                        continue
                    if editable(k, v):
                        result[path + "." + k] = v
    return result


def apply(root, fields):
    available = controls(root)
    for field, v in fields.items():
        if field not in available:
            raise ValueError(f"{field} is not an editable control in this preset.")
        old = available[field]
        if old in ("On", "Off"):
            ok = v in ("On", "Off")
        elif old in ("LR", "Mono", "Stereo", "PingPong"):
            ok = v in ("LR", "Mono", "Stereo", "PingPong")
        else:
            ok = numeric(v)
        if not ok:
            raise ValueError(f"Invalid value for {field}.")
        path, key = field.rsplit(".", 1)
        root.find(path).set(key, str(v))


def replace_ir(root, side, h):
    bank = root.find("Cab" + side)
    if bank is None or (side == "B" and root.find("Chain").get("Preset") != "Chain12"):
        raise ValueError("The chosen cabinet path is unavailable.")
    node = bank.find("Cab")
    if "CustomIRBufferL" not in node.attrib:
        template = rig.template("space").find("CabA")
        bank.attrib.update(template.attrib)
        bank.remove(node)
        node = deepcopy(template.find("Cab"))
        bank.append(node)
    if "CustomIRCabID" in node.attrib:
        node.set("CustomIRCabID", str("AB".index(side)))
    bank.set("Bypass", "0")
    rig.set_ir(node, plugin_ir(h), float(node.get("Volume", "0")))


def embedded(root, side):
    bank = root.find("Cab" + side)
    if bank is None or bank.get("Bypass") == "1":
        return None
    node = bank.find("Cab")
    if node is None or not node.get("CustomIRBufferL"):
        return None
    cols = []
    for ch in "LR":
        raw = rig.decode(node.get("CustomIRBuffer" + ch) or node.get("CustomIRBufferL"))
        col = np.frombuffer(raw, "<f4")
        if len(col) != 2050 or tuple(col[:2]) != (SR, 2048) or not np.isfinite(col).all():
            raise ValueError("Invalid embedded cabinet response.")
        cols.append(col[2:])
    return np.stack(cols, axis=1)


def load_ir(path):
    from studio import read_irs

    h = read_irs([path])[0][1]
    if len(h) > 2048:
        h = h[:2048].copy()
        h[-128:] *= np.cos(np.linspace(0, np.pi / 2, 128))[:, None] ** 2
    if not abs(h[:2046]).max():
        raise ValueError("No audio in the first 2046 cabinet samples.")
    return plugin_ir(np.pad(h, ((0, 2048 - len(h)), (0, 0))))


def run(s):
    req = s.r
    original = read_preset(req["base_preset"])
    # AT5 zeroes the final two samples even on the first recall. Normalize a private copy.
    for side in "AB" if original.find("Chain").get("Preset") == "Chain12" else "A":
        h = embedded(original, side)
        if h is not None and h[-2:].any():
            node = original.find("Cab" + side + "/Cab")
            for ch in "LR":
                key = "CustomIRBuffer" + ch
                if node.get(key):
                    node.set(key, rig.encode(rig.decode(node.get(key))[:-8] + bytes(8)))
    root = deepcopy(original)
    if req.get("cabinet_ir"):
        replace_ir(root, "A", load_ir(req["cabinet_ir"]))
    apply(root, req.get("controls", {}))
    trials = req.get("vary", {})
    for k, values in trials.items():
        for v in values:
            apply(deepcopy(root), {k: v})
    sides = "AB" if root.find("Chain").get("Preset") == "Chain12" else "A"
    from dsp import CENTERS

    # Translate a direction into a small, editable correction on the existing cab.
    bands = list(req.get("ir_bands", []))
    if req.get("direction"):
        direction = s.result["direction"]
        if not np.any(direction["spectrum_db"]) and not trials:
            raise ValueError("A dynamics-only direction needs a vary list or an audio retouch.")
        bands.extend(
            dict(hz=float(f), db=float(v) * 0.72, octaves=0.18)
            for f, v in zip(CENTERS, direction["spectrum_db"])
            if abs(v) > 0.001
        )
    improve = bands or req.get("harmonic_ir")
    if improve and any(embedded(root, k) is None for k in sides):
        raise ValueError("IR edits require an active custom cabinet on each active path.")
    s.target()
    x = s.split(s.di)[0]
    host = s.open_host()
    details = s.result["refinement"] = dict(
        locked=req.get("controls", {}), searched=list(trials), changes={}
    )
    s.note("Checking the original preset", 0.14)
    baseline = host.stable(s.di, original)
    if np.max(abs(baseline)) > 0.999:
        s.warnings.append(
            "Original preset exceeds the output ceiling. Check Output.Output on the edited copy."
        )
    if rig.gain_only(s.di, baseline):
        raise rig.Rejected("Original preset only changed DI gain.")
    clip = s.add("Original preset", baseline, "baseline")
    clip.update(s.evaluate(baseline))
    best = host.render(x, root)
    error = s.objective(best)["error"]
    count = sum(map(len, trials.values()))
    for field, values in trials.items():
        winner = root
        for value in values:
            s.check_cancel()
            s.note("Testing " + field, 0.2 + 0.48 * len(s.trials) / max(count, 1))
            test = deepcopy(root)
            apply(test, {field: value})
            try:
                y = host.render(x, test)
                if rig.gain_only(x, y):
                    raise rig.Rejected("Bypassed candidate.")
                score = s.objective(y)["error"]
            except (rig.Rejected, ValueError) as exc:
                s.excluded.append(dict(name=f"{field} = {value}", reason=str(exc)))
                continue
            s.trials.append(dict(name=field, value=value, error=score))
            if score < error:
                best, error, winner = y, score, test
                details["changes"][field] = value
        root = winner
    if improve:
        info = details["cabinet"] = {}
        initial = [embedded(root, k) for k in sides]
        evaluated = [(initial, root, best)]

        def render(filters):
            for seen, _, audio in evaluated:
                if filters is seen:
                    return audio
            test = deepcopy(root)
            for k, h in zip(sides, filters, strict=True):
                replace_ir(test, k, h)
            audio = host.render(x, test)
            evaluated.append((filters, test, audio))
            return audio

        def judge(filters):
            # The requested direction is applied later as explicit bells.
            return s.objective(render(filters), raw=True)["error"]

        irs = refine(
            dict(req, ir_bands=bands),
            s.fit_ref,
            best,
            initial,
            info,
            s.opt("strength", 0.85),
            judge=judge,
        )
        value = s.objective(render(irs))["error"]
        info.update(before=error, after=value, accepted=irs is not initial)
        if info["accepted"]:
            root = next(test for seen, test, _ in evaluated if seen is irs)
        if info.get("harmonics", {}).get("reason"):
            s.warnings.append(info["harmonics"]["reason"])
    root.set("GUID", str(uuid.uuid4()))
    s.note("Checking serialized preset recall", 0.82)
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    try:
        y = host.stable(s.di, ET.fromstring(data), ceiling=0.999)
    except rig.Headroom as exc:
        output = float(root.find("Output").get("Output", 1))
        raise rig.Rejected(
            f"Insufficient output headroom. Set Output.Output in controls to about {output * 0.94 / exc.peak:.5g} or less."
        ) from exc
    if rig.gain_only(s.di, y):
        raise rig.Rejected("Refined preset only changed DI gain.")
    c = s.add("Refined preset", y, preset="ToneLab-01.at5p")
    c.update(s.evaluate(y), verified=True, digest=hashlib.sha256(data).hexdigest())
    if clip.get("held") and c.get("held") and c["held"]["error"] > clip["held"]["error"]:
        s.warnings.append("Refinement scored worse on the reserved passage. Compare the original.")
    (s.folder / c["preset"]).write_bytes(data)
    for k in sides:
        h = embedded(root, k)
        if h is not None:
            fname = f"Cabinet-01{k}.wav"
            wav(s.folder / fname, h, True)
            c["ir" if k == "A" else "ir_b"] = fname
    details.update(settings=controls(root), source_guid=original.get("GUID"))
    dump(s.folder / "Chain-01.json", details)
    s.result.update(verified_presets=1, plugin_passes=host.n)


def validate_precision(r):
    task = r["task"]
    mode = r.get("mode", "audio")
    base = r.get("base_preset")
    if "base_preset" in r and not base:
        raise ValueError("Choose a base preset.")
    if base:
        if r.get("chain") or r.get("models") or r.get("amps") or r.get("ambience"):
            raise ValueError(
                "Use base_preset without chain, models or ambience. Edit the existing rack via controls."
            )
        ignored = {
            "gain",
            "trim",
            "delay",
            "room",
            "ms",
            "feedback",
            "chorus",
            "decay",
        }.intersection(r)
        if ignored:
            raise ValueError(
                "Edit imported preset fields via controls instead of "
                + ", ".join(sorted(ignored))
                + "."
            )
        if r.get("budget", 48) < 9:
            raise ValueError("Preset recall needs a budget of at least 9.")
    for key in ("controls", "vary"):
        if key in r:
            values = r[key]
            if not base or not isinstance(values, dict) or len(values) > 128:
                raise ValueError(key + " needs a base preset and a control map.")
            for k, v in values.items():
                if (
                    not isinstance(k, str)
                    or not NODE.fullmatch(k.rsplit(".", 1)[0])
                    or "." not in k
                ):
                    raise ValueError("Expected Node/Slot.Key in " + key)
                vs = v if key == "vary" else [v]
                if (
                    not isinstance(vs, list)
                    or not vs
                    or not all(
                        numeric(n)
                        or isinstance(n, str)
                        and n in ("On", "Off", "LR", "Mono", "Stereo", "PingPong")
                        for n in vs
                    )
                ):
                    raise ValueError("Invalid trial or control value for " + k)
    if set(r.get("controls", {})) & set(r.get("vary", {})):
        raise ValueError("A fixed control cannot also vary.")
    extra = int(bool(r.get("harmonic_ir"))) + int(
        bool(r.get("ir_bands") or r.get("review") or r.get("direction"))
    )
    if base and sum(map(len, r.get("vary", {}).values())) + 9 + extra > r.get("budget", 48):
        raise ValueError("Raise budget for the requested trials and recall.")
    if "ir_bands" in r:
        bands = r["ir_bands"]
        if not isinstance(bands, list) or not 1 <= len(bands) <= 32:
            raise ValueError("Provide 1 to 32 IR bands.")
        for b in bands:
            if (
                not isinstance(b, dict)
                or set(b) != {"hz", "db", "octaves"}
                or not all(numeric(v) for v in b.values())
                or not (
                    30 <= b["hz"] <= 18000 and -12 <= b["db"] <= 12 and 0.01 <= b["octaves"] <= 3
                )
            ):
                raise ValueError("IR bands need hz 30–18000, db ±12 and octaves 0.01–3.")
    if r.get("harmonic_ir") or r.get("ir_bands"):
        if (
            task not in ("match", "ir")
            or r.get("retouch")
            or (mode != "at5" and r.get("search"))
            or r.get("custom_ir") is False
        ):
            raise ValueError("Precision IR needs a cabinet fit or filter-only match.")
    if "cabinet_ir" in r and (not r["cabinet_ir"] or not (base or r.get("chain") == "single")):
        raise ValueError("cabinet_ir needs a base preset or single chain.")
    if "block_sizes" in r:
        sizes = r["block_sizes"]
        if (
            not r.get("cleanup")
            or not isinstance(sizes, list)
            or not 1 <= len(sizes) <= 32
            or not all(type(v) is int and 16 <= v <= 4096 for v in sizes)
        ):
            raise ValueError("Use cleanup with 1–32 block sizes of 16–4096 samples.")
    if any(k in r for k in ("delay_mode", "delay_filter", "reverb_color", "reverb_density")):
        if mode != "at5" or task != "match" or not r.get("ambience"):
            raise ValueError("Rack controls need AT5 Match with ambience enabled.")
    if "amp_controls" in r or "fixed_pedals" in r:
        if not r.get("chain"):
            raise ValueError("amp_controls and fixed_pedals require a chain.")
        amps = r.get("amp_controls", {})
        if not isinstance(amps, dict) or any(
            k not in r.get("amps", []) or not isinstance(v, dict) for k, v in amps.items()
        ):
            raise ValueError("Use amp_controls with explicitly selected amp names.")
        pedals = r.get("fixed_pedals", [])
        if (
            not isinstance(pedals, list)
            or len(pedals) > 6
            or any(
                not isinstance(d, dict)
                or set(d) - {"device", "settings"}
                or not isinstance(d.get("device"), str)
                or not isinstance(d.get("settings", {}), dict)
                for d in pedals
            )
        ):
            raise ValueError("fixed_pedals expects device and settings per slot.")
    if "review" in r:
        v = r["review"]
        if (
            task not in ("match", "ir")
            or not isinstance(v, dict)
            or set(v) - {"session", "choice", "direction", "notes"}
            or not all(
                isinstance(v.get(k), str) and v[k].strip()
                for k in ("session", "choice", "direction")
            )
            or "direction" in r
        ):
            raise ValueError(
                "Use review with session, choice and direction instead of a separate direction."
            )
