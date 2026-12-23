"""Build and verify complete AmpliTube 5 chains from devices the user already owns.

Nothing about a vendor device is shipped here. Pedals, amps and rack units are copied
from the user's own templates and presets and recognized by the controls they expose.
A device that cannot be found is reported as unsupported, never guessed.
"""

import collections
import math
import statistics
from copy import deepcopy
from xml.etree import ElementTree as ET

import numpy as np

import config
import rig

EQ_HZ = (100, 200, 400, 800, 1600, 3200, 6400)
_SIGNATURES = (
    ("acoustic", {"Mix", "Body", "Top", "BodyType", "ABC"}),
    ("eq", {f"Band{hz}" for hz in EQ_HZ} | {"Level"}),
    ("gate", {"Threshold", "Release", "Depth"}),
    ("chorus", {"ChorusLevel", "Rate"}),
    ("delay", {"DelayTime", "Feedback", "Mix"}),
    ("reverb", {"DecayTime", "Mix"}),
    ("compressor", {"Comp", "Level"}),
    ("drive", {"Drive", "Tone", "Level"}),
    ("drive", {"Drive", "Tone", "Volume"}),
)
# Fixed scales of a control type. Everything else stays inside values seen in the
# user's own presets, so ToneLab never writes a setting AmpliTube has not saved itself.
_SCALES = dict(
    acoustic=dict(Mix=(0, 1), Body=(0, 10), Top=(0, 10), Bass=(0, 10), Treble=(0, 10)),
    eq={f"Band{hz}": (0.25, 4.0) for hz in EQ_HZ},
)
_CHOICES = dict(acoustic=dict(BodyType=("1", "2", "3"), ABC=("A", "B", "C")))
_HIDDEN = {"Bypass", "FullScreen"}
_IGNORED = {"FullScreen", "GUILoadComplete", "CustomIRName"}
# Rounding AmpliTube applies itself, per part of the chain. Pedals get no extra room.
_LOOSE = {
    "RackMaster": dict(
        DelayTime=0.5, Feedback=0.02, Mix=0.02, Rate=0.005, ChorusLevel=0.02, DecayTime=0.01,
        Density=0.1, Filter=0.1, Color=0.1
    ),
    "Cab": dict(Volume=0.02),
    "Amp": dict.fromkeys(
        ("Gain", "Presence", "Bass", "Mid", "Treble", "Mix"), 0.015
    )
    | dict.fromkeys(("CompThreshold", "CompMakeUp", "CompAttack"), 0.02),
}
BANKS = ("StompA1", "StompA2", "StompStereo", "StompB1", "StompB2", "StompB3")
PEDALS = ("acoustic", "compressor", "eq", "drive")
_KNOBS = {
    "Gain": "gain",
    "PreAmp": "gain",
    "Volume": "volume",
    "Master": "master",
    "Bass": "bass",
    "Mid": "mid",
    "Middle": "mid",
    "Treble": "treble",
    "Presence": "presence",
}


def _kind(attrib):
    names = set(attrib)
    return next((k for k, needed in _SIGNATURES if needed <= names), None)


def _number(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _slots(bank):
    for i, slot in enumerate(s for s in bank if s.tag.startswith("Slot")):
        if slot.tag[4:].isdigit():
            i = int(slot.tag[4:])
        yield i, slot, bank.get(f"Stomp{i}")


def _roots(folder, limit):
    paths = [config.TEMPLATES / (k + ".at5p") for k in ("space", "native")]
    if folder is not None and folder.is_dir():
        paths += sorted(folder.rglob("*.at5p"))[:limit]
    for path in paths:
        try:
            if path.stat().st_size > 200000:
                continue
            root = ET.parse(path).getroot()
        except (OSError, ET.ParseError):
            continue
        if root.tag == "Preset" and root.get("Format") == "at5p":
            yield path, root


class Palette:
    """Usable devices, with controls limited to safe and previously saved values."""

    def __init__(self, folder=None, limit=3000):
        self.empty = None
        self.scanned = 0
        found = collections.defaultdict(list)
        amps = collections.defaultdict(list)
        empties = collections.Counter()
        for _, root in _roots(folder, limit):
            self.scanned += 1
            for bank in root:
                for _, slot, ident in _slots(bank):
                    if not ident:
                        continue
                    kind = _kind(slot.attrib)
                    if not slot.attrib:
                        empties[ident] += 1
                    elif kind:
                        found[kind, ident].append(dict(slot.attrib))
            style = root.find("MetaInfo")
            style = style.get("SoundCharacter", "") if style is not None else ""
            node = root.find("AmpA")
            amp = root.find("AmpA/Amp")
            if amp is not None and node.get("Model") and "ToneModelGUID" not in amp.attrib:
                if any(_knob(k) for k in amp.attrib):
                    amps[node.get("Model")].append((dict(node.attrib), dict(amp.attrib), style))
        if empties:
            self.empty = empties.most_common(1)[0][0]
        self.devices = {}
        for (kind, ident), rows in sorted(found.items(), key=lambda v: (v[0][0], -len(v[1]))):
            n = 1 + sum(d["kind"] == kind for d in self.devices.values())
            self.devices[f"{kind}-{n}"] = dict(
                kind=kind,
                id=ident,
                attrib=self._typical(rows),
                ranges=self._ranges(kind, rows),
                seen=len(rows),
            )
        self.amps = {}
        for ident, rows in sorted(amps.items(), key=lambda v: (-len(v[1]), v[0])):
            styles = collections.Counter(s for *_, s in rows if s)
            attrib = self._typical([a for _, a, _ in rows])
            tag = next((k.split("_", 1)[1] for k in attrib if "_" in k), ident[:8])
            self.amps[tag if tag not in self.amps else f"{tag}-{ident[:6]}"] = dict(
                model=ident,
                name=tag,
                node=dict(rows[0][0], Bypass="0", Mute="0"),
                attrib=attrib,
                controls={v: k for k in attrib if (v := _knob(k))},
                styles=dict(styles),
                seen=len(rows),
            )

    @staticmethod
    def _typical(rows):
        """The saved instance closest to the middle of the user's own settings."""
        keys = [k for k in rows[0] if all(_number(r.get(k)) is not None for r in rows)]
        middle = {k: statistics.median(float(r[k]) for r in rows) for k in keys}
        spread = {k: (max(float(r[k]) for r in rows) - min(float(r[k]) for r in rows)) or 1
                  for k in keys}
        best = min(
            rows, key=lambda r: sum(abs(float(r[k]) - middle[k]) / spread[k] for k in keys)
        )
        return dict(best)

    @staticmethod
    def _ranges(kind, rows):
        out = {}
        for k in rows[0]:
            if k in _HIDDEN or k in _CHOICES.get(kind, {}):
                continue
            if k in _SCALES.get(kind, {}):
                out[k] = _SCALES[kind][k]
                continue
            v = [_number(r.get(k)) for r in rows]
            if None not in v and max(v) > min(v):
                out[k] = (min(v), max(v))
        return {k: (float(a), float(b)) for k, (a, b) in out.items()}

    def kind(self, kind):
        """The most used device of a kind, or None."""
        rows = [k for k, d in self.devices.items() if d["kind"] == kind]
        return rows[0] if rows else None

    def pedal(self, key, **settings):
        """A validated pedal entry for a chain description."""
        d = self.devices.get(key)
        if d is None:
            raise ValueError(f"Unknown device {key}.")
        clean = {}
        for k, v in settings.items():
            if k in _CHOICES.get(d["kind"], {}):
                if str(v) not in _CHOICES[d["kind"]][k]:
                    raise ValueError(f"{k} accepts {', '.join(_CHOICES[d['kind']][k])}.")
                clean[k] = str(v)
            elif k in d["ranges"]:
                lo, hi = d["ranges"][k]
                if _number(v) is None or not lo - 1e-9 <= float(v) <= hi + 1e-9:
                    raise ValueError(f"{k} must be between {lo:g} and {hi:g}.")
                clean[k] = round(float(v), 5)
            elif k in d["attrib"]:
                raise ValueError(f"{k} has only one saved value in your presets. It stays fixed.")
            else:
                raise ValueError(f"{key} has no control named {k}.")
        return dict(device=key, kind=d["kind"], settings=clean)

    def support(self):
        """What can be automated here, and the reason for everything that cannot."""
        r = rig.template("space")
        out = {}
        for kind in PEDALS:
            key = self.kind(kind)
            out[kind] = dict(available=bool(key and self.empty), device=key)
            if not key:
                out[kind]["reason"] = (
                    f"No {kind} was found in your templates or presets. Save one AmpliTube "
                    "preset that contains it."
                )
            elif not self.empty:
                out[kind].update(reason="Your templates have no empty pedal slot to learn from.")
        missing = [
            n for n in ("StompB1", "StompB2", "AmpB", "CabB", "Studio") if r.find(n) is None
        ]
        dual = not missing and self.empty and "CustomIRCabID" in r.find("CabA/Cab").attrib
        out["dual"] = dict(available=bool(dual))
        if not dual:
            out["dual"]["reason"] = (
                "The space template has no " + ", ".join(missing) + "."
                if missing
                else "The space template needs an AmpliTube 5 custom cabinet and an empty pedal "
                "slot."
            )
        out["amps"] = dict(available=bool(self.amps), count=len(self.amps))
        if not self.amps:
            out["amps"]["reason"] = "No AmpliTube amp models were found in your saved presets."
        out["presets_scanned"] = self.scanned
        return out


def _knob(key):
    base = key.split("_", 1)[0]
    return _KNOBS.get(base) if "_" in key else None


def tonex(model, **controls):
    base = dict(gain=4.5, bass=5.0, mid=5.0, treble=5.0, presence=5.0, comp=False)
    return dict(
        type="tonex",
        id=model["id"],
        name=model["name"],
        target=model.get("target"),
        controls=dict(base, **controls),
    )


def native(palette, key, **controls):
    d = palette.amps.get(key)
    if d is None:
        raise ValueError(f"Unknown amp {key}.")
    start = {k: float(d["attrib"][attr]) for k, attr in d["controls"].items()}
    for k, v in controls.items():
        if k not in start:
            raise ValueError(f"{key} has no {k} control.")
        start[k] = v
    return dict(type="at5", id=key, name=d["name"], controls=start)


def path(amp, pedals=()):
    return dict(amp=deepcopy(amp), pedals=deepcopy(list(pedals)))


def _fill(bank, pedals, palette):
    slots = list(_slots(bank))
    if len(pedals) > len(slots):
        raise ValueError(f"{bank.tag} holds {len(slots)} pedals.")
    bank.set("Bypass", "0")
    if "Mute" in bank.attrib:
        bank.set("Mute", "0")
    for i, slot, _ in slots:
        slot.attrib.clear()
        if i < len(pedals):
            p = pedals[i]
            d = palette.devices[p["device"]]
            slot.attrib.update(d["attrib"], Bypass="0")
            for k, v in p["settings"].items():
                slot.set(k, v if isinstance(v, str) else rig.num(v))
            bank.set(f"Stomp{i}", d["id"])
        elif palette.empty:
            bank.set(f"Stomp{i}", palette.empty)


def _amp(node, amp, palette):
    """Write a non-TONEX amp, keeping every control the user's preset had."""
    d = palette.amps[amp["id"]]
    node.attrib.clear()
    node.attrib.update(d["node"])
    head = node.find("Amp")
    head.attrib.clear()
    head.attrib.update(d["attrib"])
    for k, attr in d["controls"].items():
        head.set(attr, rig.num(np.clip(amp["controls"][k], 0, 10)))


def _single(item, spec, palette, ir, volume, fx, title, pickup):
    amp = item["amp"]
    c = amp["controls"]
    p = dict(
        gain=c.get("gain", 5) if amp["type"] == "tonex" else 5,
        trim=spec.get("input_db", 0),
        output=spec.get("output_db", 0),
        ir_db=volume,
        raw=ir is None,
    )
    if amp["type"] == "tonex":
        p.update({k: c[k] for k in ("bass", "mid", "treble", "presence", "comp")})
        p["raw"] = ir is None and not spec.get("model_cab")
    r = rig.build(dict(id=amp["id"], name=amp["name"]), p, ir, fx, title, pickup)
    if amp["type"] == "at5":
        _amp(r.find("AmpA"), amp, palette)
    r.find("MetaInfo").set("KeyWords", "ToneLab, chain")
    return r


def build(spec, palette, irs=(), title="Audition", pickup="Neck", solo=None):
    """Assemble a preset. solo=0 or 1 renders one amp path alone without its cabinet."""
    paths = spec["paths"]
    if len(paths) not in (1, 2):
        raise ValueError("Use one or two amp paths.")
    dual = len(paths) == 2 and solo is None
    volume = spec.get("cab_db", [-11.5, -11.5])
    if solo is not None:
        r = _single(paths[solo], dict(spec, output_db=0), palette, None, 0, {}, title, pickup)
        _fill(r.find("StompA1"), paths[solo]["pedals"], palette)
        return r
    ir = irs[0] if irs else None
    r = _single(paths[0], spec, palette, ir, volume[0], spec.get("fx"), title, pickup)
    if not dual:
        if paths[0]["pedals"] or palette.empty:
            _fill(r.find("StompA1"), paths[0]["pedals"], palette)
        return r
    if len(irs) != 2:
        raise ValueError("A dual-amp chain needs a cabinet for each path.")
    r.find("Chain").set("Preset", "Chain12")
    _fill(r.find("StompA1"), (), palette)
    _fill(r.find("StompB1"), paths[0]["pedals"], palette)
    _fill(r.find("StompB2"), paths[1]["pedals"], palette)
    b = _single(paths[1], spec, palette, irs[1], volume[1], None, title, pickup)
    for name in ("Amp", "Cab"):
        old = r.find(name + "B")
        new = deepcopy(b.find(name + "A"))
        new.tag = name + "B"
        i = list(r).index(old)
        r.remove(old)
        r.insert(i, new)
    # Each cabinet needs its own identity, or both paths load the same response.
    r.find("CabA/Cab").set("CustomIRCabID", "0")
    r.find("CabB/Cab").set("CustomIRCabID", "1")
    studio = r.find("Studio")
    studio.set("Bypass", "0")
    for n in (1, 2):
        for k, v in dict(
            Bus_Level="0", Bus_Pan="0.5", Bus_Mute="0", Bus_Solo="0", Bus_Phase="0", Room_Mute="1"
        ).items():
            studio.set(f"Cab{n}_{k}", v)
    if "DI_Mute" in studio.attrib:
        studio.set("DI_Mute", "1")
    for name in ("LoopFxB", "RackB"):
        bank = r.find(name)
        if bank is not None and any(s.attrib for s in bank):
            bank.set("Bypass", "1")
    return r


def _active(bank):
    return bank is not None and bank.get("Bypass", "0") != "1" and any(
        s.attrib and s.get("Bypass", "0") != "1" for s in bank if s.tag.startswith("Slot")
    )


def has_modulation(root):
    """Use wet recall tolerances for time effects, keeping plain drive and EQ strict."""
    timing = {"Rate", "ChorusLevel", "DelayTime", "DecayTime", "ModRate", "LfoRate"}
    for bank in BANKS + ("RackA", "RackB", "RackMaster", "LoopFxA", "LoopFxB"):
        node = root.find(bank)
        if _active(node) and any(
            slot.get("Bypass", "0") != "1" and timing.intersection(slot.attrib)
            for _, slot, _ in _slots(node)
        ):
            return True
    return False


def _same(node, key, want, got):
    if got is None:
        raise rig.Rejected(f"{node} {key} missing on recall")
    if want == got:
        return
    if key.startswith("CustomIRBuffer"):
        if rig.same_ir(got, want):
            return
        raise rig.Rejected(f"{node} embedded cabinet IR failed recall")
    a, b = _number(want), _number(got)
    if a is not None and b is not None:
        part = next((v for k, v in _LOOSE.items() if node.startswith(k)), {})
        if abs(a - b) <= max(part.get(key, 0.0025), 6e-4 * abs(a)):
            return
    raise rig.Rejected(f"{node} {key} changed on recall")


def _compare(label, want, got):
    if got is None:
        raise rig.Rejected(label + " missing on recall")
    for k, v in want.attrib.items():
        if k not in _IGNORED:
            _same(label, k, v, got.get(k))


def verify(expected, returned):
    """Compare every control of every sounding device with what AmpliTube reports back."""
    dual = expected.find("Chain").get("Preset") == "Chain12"
    _same("Chain", "Preset", expected.find("Chain").get("Preset"),
          (returned.find("Chain").get("Preset") if returned.find("Chain") is not None else None))
    for name in ("Input", "Output"):
        _compare(name, expected.find(name), returned.find(name))
    for name in ("AmpA", "CabA") + (("AmpB", "CabB") if dual else ()):
        want, got = expected.find(name), returned.find(name)
        if got is None:
            raise rig.Rejected(name + " missing on recall")
        if got.get("Mute", "0") != "0" or got.get("Bypass", "0") != want.get("Bypass", "0"):
            raise rig.Rejected(name + " routing changed on recall")
        if want.get("Bypass") == "1":
            continue
        amp = want.find("Amp")
        if amp is not None and amp.get("ToneModelGUID"):
            back = got.find("Amp")
            if back is None or back.get("ToneModelGUID") != amp.get("ToneModelGUID"):
                raise rig.Rejected("Model not recalled by AmpliTube. Check access in TONEX.")
        _compare(name, want, got)
        for child in want:
            _compare(f"{name}/{child.tag}", child, got.find(child.tag))
    banks = BANKS + ("RackA", "RackB", "RackMaster", "LoopFxA", "LoopFxB")
    for name in banks:
        want, got = expected.find(name), returned.find(name)
        if not _active(want):
            if _active(got):
                raise rig.Rejected(name + " became active on recall")
            continue
        if got is None or got.get("Bypass", "0") == "1" or got.get("Mute", "0") != "0":
            raise rig.Rejected(name + " is not active on recall")
        for key in ("OutputVolume", "OutputPan"):
            if key in want.attrib:
                _same(name, key, want.get(key), got.get(key))
        for _, slot, _ in _slots(got):
            if want.find(slot.tag) is None and slot.attrib and slot.get("Bypass", "0") != "1":
                raise rig.Rejected(name + " gained an active slot on recall")
        for i, slot, ident in _slots(want):
            back = got.find(slot.tag)
            on = bool(slot.attrib) and slot.get("Bypass", "0") != "1"
            alive = back is not None and bool(back.attrib) and back.get("Bypass", "0") != "1"
            if on != alive:
                raise rig.Rejected(f"{name} slot {i + 1} changed on recall")
            if on:
                if ident is not None:
                    _same(name, f"slot {i + 1} device", ident, got.get(f"Stomp{i}"))
                _compare(f"{name}/{slot.tag}", slot, back)
    verify_studio(expected, returned)


def verify_studio(expected, returned):
    """Check the mixer and the channels routed by this preset."""
    dual = expected.find("Chain").get("Preset") == "Chain12"
    want, got = expected.find("Studio"), returned.find("Studio")
    if want is None and not dual:
        return
    if want is None or got is None:
        raise rig.Rejected("Studio mixer missing on recall")
    for flag in ("Mute", "Bypass"):
        _same("Studio", flag, want.get(flag, "0"), got.get(flag, "0"))
    for k, v in want.attrib.items():
        if k in ("Mute", "Bypass"):
            continue
        if k.startswith("Cab3_") or (not dual and k.startswith("Cab2_")):
            continue
        _same("Studio", k, v, got.get(k))


def outline(spec):
    """Readable, machine-usable settings for reports."""
    rows = []
    for label, p in zip("AB", spec["paths"], strict=False):
        amp = p["amp"]
        rows.append(
            dict(
                path=label,
                amp=amp["name"],
                amp_type="TONEX" if amp["type"] == "tonex" else "AmpliTube",
                amp_id=amp["id"],
                locked_parameters=amp.get("parameters", {}),
                controls={
                    k: v if isinstance(v, bool) else round(float(v), 3)
                    for k, v in amp["controls"].items()
                },
                pedals=[
                    dict(
                        kind=d["kind"],
                        device=d["device"],
                        settings=d["settings"],
                        fixed=d.get("fixed", False),
                        model_id=d.get("model_id"),
                    )
                    for d in p["pedals"]
                ],
            )
        )
    return dict(
        layout="dual" if len(rows) == 2 else "single",
        input_db=round(spec.get("input_db", 0), 3),
        output_db=round(spec.get("output_db", 0), 3),
        paths=rows,
        effects=dict(spec.get("fx") or {}),
    )
