"""Experimental AmpliTube 5.10.8 VST3 adapter for two user-supplied AT5 presets.
Accept only the known program envelope. Keep IK's content and entitlement checks in IK's plugin.
"""

import hashlib
import io
import math
import struct
import uuid
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from config import SR, TEMPLATES, VST, safe

ALPHABET = b".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
MAP = np.full(256, 255, dtype=np.uint8)
MAP[np.frombuffer(ALPHABET, dtype=np.uint8)] = np.arange(64)


def decode(z):
    n, body = z.split(".", 1)
    digits = MAP[np.frombuffer(body.encode("ascii"), np.uint8)]
    if (digits > 63).any() or len(digits) != (int(n) * 8 + 5) // 6:
        raise ValueError("Invalid component encoding")
    return np.packbits(
        np.unpackbits(digits[:, None], axis=-1, bitorder="little")[:, :6].ravel(), bitorder="little"
    ).tobytes()[: int(n)]


def encode(data):
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    i = np.packbits(
        np.pad(bits, (0, -len(bits) % 6)).reshape(-1, 6), axis=1, bitorder="little"
    ).ravel()
    return str(len(data)) + "." + np.frombuffer(ALPHABET, np.uint8)[i].tobytes().decode("ascii")


def component(st):
    if st[:4] != b"VC2!":
        raise ValueError("Unknown VST3 envelope. Use AmpliTube 5.10.8.")
    doc = ET.fromstring(st[8 : 8 + int.from_bytes(st[4:8], "little")])
    return decode(doc.findtext("IComponent"))


def split(st):
    d = component(st)
    a = d.index(b"<?xml")
    b = d.index(b"</Program>") + 10
    return d, a, b, ET.fromstring(d[a:b])


def patch(st, preset, name):
    d, a, b, old = split(st)
    if a != 199 or d[a - 3 : a - 1] != struct.pack("<H", b - a + 2) or d[b] != 0:
        raise ValueError("Unsupported AmpliTube state layout. No modifications made.")
    x = deepcopy(preset)
    x.tag = "Program"
    x.set("PresetName", name)
    x.set("PresetPath", str(Path(old.get("PresetPath", "")).parent / (name + ".at5p")))
    for el in ["MetaInfo", "Preferences", "Automation"]:
        if x.find(el) is not None:
            x.remove(x.find(el))
        if old.find(el) is not None:
            x.append(old.find(el))
    ET.indent(x, space="")
    new = d[a : d.index(b"<Program ")] + ET.tostring(x, encoding="utf-8").replace(b"\n", b"")
    if len(new) > 65530:
        raise ValueError("Preset too large for this version of AmpliTube")
    v = bytearray(d[:a] + new + d[b:])
    struct.pack_into("<H", v, a - 3, len(new) + 2)
    for i in [20, 172]:
        struct.pack_into(">I", v, i, struct.unpack_from(">I", d, i)[0] + len(new) - (b - a))
    xml = (
        b'<?xml version="1.0" encoding="UTF-8"?> <VST3PluginState><IComponent>'
        + encode(v).encode()
        + b"</IComponent></VST3PluginState>"
    )
    return b"VC2!" + struct.pack("<I", len(xml)) + xml + b"\x00"


def same_ir(actual, wanted):
    if not actual or not wanted:
        return False
    try:
        a, b = [np.frombuffer(decode(v), dtype="<f4") for v in (actual, wanted)]
    except ValueError:
        return False
    # AT5 may flush near-zero tails. Require both the header and the full waveform.
    return (
        len(a) == len(b) == 2050
        and np.array_equal(a[:2], b[:2])
        and np.allclose(a[2:], b[2:], rtol=0, atol=1.0e-8)
    )


def template(key):
    path = TEMPLATES / (key + ".at5p")
    if not path.exists():
        raise FileNotFoundError("Missing your ToneLab " + key + " template.")
    if path.stat().st_size > 100000:
        raise ValueError("Unexpected template size")
    root = ET.parse(path).getroot()
    amp = root.find("AmpA/Amp")
    if (
        root.tag != "Preset"
        or root.get("Format") != "at5p"
        or amp is None
        or "ToneModelGUID" not in amp.attrib
    ):
        raise ValueError("Use a template containing a TONEX amp on path A.")
    if root.find("Chain") is None or root.find("Chain").get("Preset") != "Chain11":
        raise ValueError("A single path Chain11 template is required.")
    if root.find("CabA") is None:
        raise ValueError("A template with cabinet path A is required.")
    if key == "space":
        for node in (
            "MetaInfo",
            "Input",
            "Output",
            "StompA1",
            "StompA2",
            "RackA",
            "CabA/Cab",
            "RackMaster",
        ):
            if root.find(node) is None:
                raise ValueError("Space template is missing " + node + ".")
        for node, keys in (
            ("CabA/Cab", ("CustomIRBufferL",)),
            ("RackMaster/Slot0", ("ChorusLevel", "Rate")),
            ("RackMaster/Slot1", ("DelayTime", "Feedback", "Mix")),
            ("RackMaster/Slot2", ("DecayTime", "Mix")),
        ):
            slot = root.find(node)
            if slot is not None and all(k in slot.attrib for k in keys):
                continue
            raise ValueError(
                "Space template needs custom IR and chorus, delay, reverb in master slots 1–3."
            )
    return root


def num(x):
    return f"{float(x):.7g}"


def set_ir(cab, ir, volume=-11.5):
    """Embed one response, or separate left and right responses, in a custom cabinet."""
    ir = np.asarray(ir)
    if (
        len(ir) != 2048
        or ir.ndim > 2
        or (ir.ndim == 2 and ir.shape[1] not in (1, 2))
        or not np.isfinite(ir).all()
        or np.max(abs(ir)) < 1e-8
    ):
        raise ValueError("Invalid IR")
    sides = [ir, ir] if ir.ndim == 1 else [ir[:, 0], ir[:, -1]]
    left, right = (
        encode(struct.pack("<ff", SR, len(v)) + np.asarray(v, dtype="<f4").tobytes())
        for v in sides
    )
    cab.attrib.update(
        CustomIRName="ToneLab IR.wav",
        CustomIRBufferL=left,
        CustomIRBufferR=right,
        Volume=num(volume),
    )


def build(m, p, ir=None, fx=None, title="Audition", pickup="Neck"):
    r = template("space")
    r.set("GUID", str(uuid.uuid4()))
    r.find("MetaInfo").attrib.update(
        Artist="",
        Band="",
        Album="",
        Song=safe(title),
        PickUpPosition=pickup,
        KeyWords="ToneLab, TONEX",
        Description=f"ToneLab | {safe(title)} | {m['name']} | {pickup} | "
        + ("Custom IR" if ir is not None else "TONEX cab"),
    )
    r.find("Input").set("Input", num(10 ** (p.get("trim", 0) / 20)))
    r.find("Output").set("Output", num(10 ** (p.get("output", 0) / 20)))
    for k in ("StompA1", "StompA2", "RackA"):
        bank = r.find(k)
        # AT5 normalizes completely empty banks to Bypass=0. Only bypass actual modules.
        bank.set("Bypass", "1" if any(slot.attrib for slot in bank) else "0")
    if "Bypass" in r.find("AmpA").attrib:
        r.find("AmpA").set("Bypass", "0")
    amp = r.find("AmpA/Amp")
    amp.attrib.update(
        ModelEnable="On",
        Mix="100",
        ReverbEnable="Off",
        NoiseGateEnable="Off",
        ToneModelGUID=m["id"],
        ToneModelName=m["name"],
        CabVIREnable="Off" if ir is not None or p.get("raw") else "On",
        Gain=num(p["gain"]),
        Bass=num(p.get("bass", 5)),
        Mid=num(p.get("mid", 5)),
        Treble=num(p.get("treble", 5)),
        Presence=num(p.get("presence", 5)),
        CompEnable="On" if p.get("comp") else "Off",
        CompPosition="Post",
    )
    if p.get("comp"):
        amp.attrib.update(CompThreshold="-20", CompMakeUp="1", CompAttack="5")
    if ir is None:
        orig = template("native").find("CabA")
        i = list(r).index(r.find("CabA"))
        r.remove(r[i])
        r.insert(i, orig)
        orig.set("Bypass", "1")
    else:
        r.find("CabA").set("Bypass", "0")
        set_ir(r.find("CabA/Cab"), ir, p.get("ir_db", -11.5))
    rack = r.find("RackMaster")
    fx = fx or {}
    rack.set("Bypass", "0" if any(fx.get(k) for k in ("chorus", "delay", "room")) else "1")
    # Do not silently include additional effects inherited from a user's template.
    for slot in rack:
        if slot.tag.startswith("Slot") and "Bypass" in slot.attrib:
            slot.set("Bypass", "1")
    rack.find("Slot0").attrib.update(
        Bypass="0" if fx.get("chorus") else "1",
        Rate=num(fx.get("rate", 0.65)),
        ChorusLevel=num(fx.get("chorus", 0)),
    )
    rack.find("Slot1").attrib.update(
        Bypass="0" if fx.get("delay") else "1",
        DelayTime=num(fx.get("ms", 325)),
        Feedback=num(fx.get("feedback", 15)),
        Mix=num(fx.get("delay", 0)),
    )
    rack.find("Slot2").attrib.update(
        Bypass="0" if fx.get("room") else "1",
        DecayTime=num(fx.get("decay", 1.9)),
        Mix=num(fx.get("room", 0)),
    )
    for index, key, option in (
        (1, "Mode", "delay_mode"),
        (1, "Filter", "delay_filter"),
        (2, "Color", "reverb_color"),
        (2, "Density", "reverb_density"),
    ):
        if option in fx:
            slot = rack.find("Slot" + str(index))
            if key not in slot.attrib:
                raise ValueError(f"{key} is unavailable on the template rack.")
            slot.set(key, str(fx[option]))
    return r


def save_preset(r, path):
    if r.tag != "Preset":
        raise ValueError("Expected an AmpliTube preset")
    x = deepcopy(r)
    ET.indent(x, space="    ")
    ET.ElementTree(x).write(path, encoding="utf-8", xml_declaration=True)


class Rejected(ValueError):
    pass


def verify_recall(expected, returned):
    """Check the parameters ToneLab sets, as read back from AT5 after processing."""
    from chain import is_chain, verify

    if is_chain(expected):
        return verify(expected, returned)

    def check(path, flags=(), numbers=()):
        want, got = expected.find(path), returned.find(path)
        if want is None or got is None:
            raise Rejected(path + " missing on recall")
        for key in flags:
            if want.get(key) is None or got.get(key) != want.get(key):
                raise Rejected(path + " " + key + " changed on recall")
        for key, tol in numbers:
            try:
                a, b = float(want.get(key)), float(got.get(key))
            except (TypeError, ValueError):
                raise Rejected(path + " " + key + " missing or invalid on recall") from None
            if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol):
                raise Rejected(path + " " + key + " changed on recall")

    check("Chain", ("Preset",))
    for key in ("Bypass", "Mute"):
        if returned.find("AmpA") is not None and returned.find("AmpA").get(key, "0") != "0":
            raise Rejected("AmpA " + key + " is active on recall")
    amp = "AmpA/Amp"
    exp, got = expected.find(amp), returned.find(amp)
    if (
        got is None
        or not exp.get("ToneModelGUID")
        or got.get("ToneModelGUID") != exp.get("ToneModelGUID")
    ):
        raise Rejected("Model not recalled by AmpliTube. Check access in TONEX.")
    check(
        amp,
        ("CabVIREnable", "ModelEnable", "CompEnable", "NoiseGateEnable", "ReverbEnable"),
        [(k, 0.015) for k in ("Gain", "Presence", "Bass", "Mid", "Treble", "Mix")],
    )
    if exp.get("CompEnable") == "On":
        check(
            amp,
            ("CompPosition",),
            [("CompThreshold", 0.02), ("CompMakeUp", 0.02), ("CompAttack", 0.02)],
        )
    for path in ("Input", "Output"):
        check(path, numbers=[(path, 0.002)])
    for path in ("StompA1", "StompA2", "RackA", "CabA", "RackMaster"):
        check(path, ("Bypass",))
    if "Bypass" in expected.find("AmpA").attrib:
        check("AmpA", ("Bypass",))
    for slot in expected.find("RackMaster"):
        if slot.tag.startswith("Slot") and "Bypass" in slot.attrib:
            check("RackMaster/" + slot.tag, ("Bypass",))
    if expected.find("RackMaster").get("Bypass") == "0":
        for i, settings in enumerate(
            (
                [("Rate", 0.005), ("ChorusLevel", 0.02)],
                [("DelayTime", 0.5), ("Feedback", 0.02), ("Mix", 0.02)],
                [("DecayTime", 0.01), ("Mix", 0.02)],
            )
        ):
            path = "RackMaster/Slot" + str(i)
            if expected.find(path).get("Bypass") == "0":
                check(path, numbers=settings)
                extra = ((), ("Mode", "Filter"), ("Density", "Color"))[i]
                for key in extra:
                    if key in expected.find(path).attrib:
                        if key == "Mode":
                            check(path, flags=(key,))
                        else:
                            check(path, numbers=[(key, 0.1)])
    if expected.find("CabA").get("Bypass") == "0":
        check("CabA/Cab", numbers=[("Volume", 0.02)])
        for key in ("CustomIRBufferL", "CustomIRBufferR"):
            if not same_ir(returned.find("CabA/Cab").get(key), expected.find("CabA/Cab").get(key)):
                raise Rejected("Embedded cabinet IR failed recall")


def check_audio(di, y):
    if (
        y.ndim != 2
        or len(y) != len(di)
        or y.shape[1] not in (1, 2)
        or not np.isfinite(y).all()
        or np.max(np.std(y, axis=0)) < 1e-6
        or np.max(abs(y)) > 100
    ):
        raise Rejected("Silent or invalid plugin render")
    if all(
        np.allclose(out, 0, atol=1e-7)
        or np.allclose(out, di, atol=1e-5)
        or np.allclose(out, -di, atol=1e-5)
        for out in y.T
    ):
        raise Rejected("Unprocessed plugin output")


def gain_only(di, y):
    """Is each output channel a scalar multiple of the unprocessed DI?"""
    scale = np.sum(di * di, dtype="float64")
    if scale < 1e-12:
        return True
    for channel in y.T:
        ratio = np.sum(channel * di, dtype="float64") / scale
        if not np.allclose(channel, di * ratio, atol=1.0e-6, rtol=1.0e-5):
            return False
    return True


def repeatable(a, b, wet=False):
    """Compare two recalls of the same DI without requiring phase-identical modulation."""
    from audioio import db
    from dsp import balance

    # Dry rigs should recall tightly. Chorus and reverb can move partials and tails,
    # so allow wider dB margins and score the envelope only in active 50 ms blocks.
    level_limit, band_limit, env_limit = (0.9, 1.5, 3.0) if wet else (0.45, 0.5, 1.0)
    if a.shape != b.shape or abs(db(np.std(a)) - db(np.std(b))) > level_limit:
        return False
    # A channel can disappear or drift while average stereo energy stays close.
    for ch in range(a.shape[1]):
        if abs(db(a[:, ch].std()) - db(b[:, ch].std())) > level_limit:
            return False
        # A polarity reversal leaves magnitudes and envelopes unchanged.
        left, right = a[:, ch], b[:, ch]
        if np.mean(left * right) < -0.85 * math.sqrt(
            float(np.mean(left * left)) * float(np.mean(right * right))
        ):
            return False
    if np.mean(abs(balance(a) - balance(b))) > band_limit:
        return False

    def envelope(y):
        n = SR // 20
        blocks = y[: len(y) // n * n].reshape(-1, n, y.shape[1])
        return db(np.sqrt(np.mean(blocks**2, axis=(1, 2))))

    x, y = envelope(a), envelope(b)
    active = np.maximum(x, y) >= max(x.max(), y.max()) - 28
    return bool(active.any() and np.percentile(abs(x[active] - y[active]), 90) <= env_limit)


class Host:
    check_cancel = staticmethod(lambda: None)

    def __init__(self):
        from config import gate

        gate()
        template("native")
        template("space")
        from pedalboard import load_plugin

        if not VST.exists():
            raise FileNotFoundError("Install your authorized AmpliTube 5 VST3 first.")
        self.v = load_plugin(str(VST))
        self.base = self.v.raw_state
        self.n = 0

    def render(self, di, r):
        self.check_cancel()
        self.n += 1
        self.v.raw_state = patch(self.base, r, "TL" + str(self.n))
        x = np.pad(np.asarray(di, dtype=np.float32), (12000, 0))
        y = self.v.process(np.stack((x, x)), SR, buffer_size=512, reset=True).T[12000:].copy()
        verify_recall(r, split(self.v.raw_state)[3])
        check_audio(di, y)
        return y

    def stable(self, di, r, ceiling=None):
        """Require two adjacent, repeatable recalls. Never export the cold pass."""
        wet = r.find("RackMaster").get("Bypass") == "0"
        prev = None
        for _ in range(4):
            y = self.render(di, r)
            if ceiling is not None and np.max(abs(y)) > ceiling:
                raise Rejected("Insufficient output headroom. Reduce input trim.")
            if prev is not None and repeatable(y, prev, wet):
                return y
            prev = y
        raise Rejected("Gain, spectrum or envelope unstable after four recalls. Excluded.")


def preset_class(stream):
    """Validate the public VST3 container before asking a host to recall anything."""
    header = stream.read(48)
    if len(header) != 48 or header[:4] != b"VST3" or int.from_bytes(header[4:8], "little") != 1:
        raise Rejected("Invalid VST3 preset header. Export a fresh preset from your host.")
    uid = header[8:40].upper()
    if any(v not in b"0123456789ABCDEF" for v in uid):
        raise Rejected("Invalid plugin class in VST3 preset.")
    start = int.from_bytes(header[40:48], "little")
    size = stream.seek(0, 2)
    if not 48 <= start <= size - 8:
        raise Rejected("Incomplete VST3 preset directory.")
    stream.seek(start)
    tag, count = struct.unpack("<4sI", stream.read(8))
    if tag != b"List" or not 1 <= count <= min(1024, (size - start - 8) // 20):
        raise Rejected("Invalid VST3 preset directory.")
    found = False
    spans = []
    for _ in range(count):
        key, offset, length = struct.unpack("<4sQQ", stream.read(20))
        if offset > start or (length and (offset < 48 or offset + length > start)):
            raise Rejected("Incomplete VST3 preset data.")
        if length:
            spans.append((offset, offset + length))
        if key == b"Comp":
            if not length or found:
                raise Rejected("Ambiguous VST3 component.")
            found = True
    if not found:
        raise Rejected("Missing VST3 component.")
    spans.sort()
    if any(b > c for (_, b), (c, _) in zip(spans, spans[1:], strict=False)):
        raise Rejected("Overlapping VST3 chunks.")
    return uid


def standard_batch(plugin, files, di, progress, on_reject=None):
    from config import ik_idle, vst_location

    paths = [Path(f).resolve() for f in files]
    for path in paths:
        if path.suffix.lower() != ".vstpreset" or not path.is_file():
            raise ValueError("Select a local VST3 .vstpreset file exported by a host.")
    if not paths:
        raise ValueError("Provide at least one trusted .vstpreset file.")
    progress("Checking the offline host", 0.0)
    classes = []
    for path in paths:
        try:
            with path.open("rb") as stream:
                classes.append(preset_class(stream))
        except (OSError, Rejected, struct.error) as error:
            classes.append(str(error) or "Unreadable VST3 preset.")
    if not any(isinstance(v, bytes) for v in classes):
        raise ValueError(f"No valid VST3 presets. {classes[0]}")
    ik_idle()
    from pedalboard import load_plugin

    location = vst_location(plugin)
    progress("Opening the local plugin", 0.0)
    v = load_plugin(str(location))
    yield from _recall_batch(v, paths, classes, di, progress, on_reject)


def _recall_batch(v, paths, classes, di, progress, on_reject=None):
    """Return each rendered take and the fingerprint of the exact host export used."""
    progress("Checking the plugin preset format", 0.0)
    plugin_class = preset_class(io.BytesIO(v.preset_data))
    inp = np.pad(di, (12000, 0))
    data = np.stack([inp, inp]).astype("float32")
    for i, path in enumerate(paths):
        progress(f"Rendering {path.name}", i / len(paths))
        digest = None
        try:
            if isinstance(classes[i], str):
                raise Rejected(classes[i])
            if classes[i] != plugin_class:
                raise Rejected(
                    "Preset belongs to another VST3 plugin. Match the plugin and export."
                )
            try:
                # Bind validation, identity and recall to one immutable snapshot. The
                # source may have changed during a long plugin initialization.
                data_bytes = path.read_bytes()
                if preset_class(io.BytesIO(data_bytes)) != plugin_class:
                    raise Rejected("VST3 plugin class changed during loading.")
                digest = hashlib.sha256(data_bytes).hexdigest()
                v.preset_data = data_bytes
            except (InterruptedError, Rejected):
                raise
            except (RuntimeError, ValueError, OSError, struct.error) as exc:
                raise Rejected("Preset load failed. " + str(exc)) from exc
            previous = None
            for attempt in range(4):
                progress(
                    f"Checking {path.name} · pass {attempt + 1}", (i + attempt * 0.2) / len(paths)
                )
                y = v.process(data.copy(), SR, buffer_size=512, reset=True).T[12000:].copy()
                check_audio(di, y)
                if previous is not None and repeatable(y, previous, wet=True):
                    break
                previous = y
            else:
                raise Rejected("Unstable preset output after four passes")
        except Rejected as exc:
            if on_reject is None:
                raise Rejected(f"{path.name} · {exc}") from exc
            on_reject(i, str(exc))
            y = None
        yield path.stem, y, digest
