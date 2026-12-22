"""Generated guitar phrases and a small stand-in for AmpliTube. No recordings or vendor data."""

from copy import deepcopy

import numpy as np
from scipy import ndimage, signal

import rig
from config import SR

PATTERN = [
    (4, 45), (2, 57), (1, 60), (0, 64), (1, 60), (2, 57), (4, 45), (2, 57), (1, 59), (0, 64),
    (3, 50), (2, 57), (1, 62), (0, 65), (1, 62), (2, 57), (5, 40), (3, 52), (2, 56), (1, 59),
    (0, 64), (1, 59), (2, 56), (3, 52),
]  # fmt: skip


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def string(f, n, rng, bright=0.5, pick=0.13):
    """One plucked string with inharmonic partials, a pick position and a short click."""
    t = np.arange(n) / SR
    y = np.zeros(n)
    for k in range(1, 40):
        fk = f * k * np.sqrt(1 + 4e-5 * k * k)
        if fk > 11000:
            break
        a = abs(np.sin(np.pi * k * pick)) / k ** (1.0 + 0.5 * (1 - bright))
        y += a * np.exp(-t * (0.67 + 0.18 * k**1.2)) * np.sin(
            2 * np.pi * fk * t + rng.uniform(0, 6.28)
        )
    click = rng.standard_normal(n) * np.exp(-t * 420) * 0.18 * bright
    return (y + click) * np.minimum(1, t / 0.0012)


def arpeggio(count=24, step=0.28, seed=1, shift=0, ring=True, bright=0.5, lead=0.35, tail=1.0):
    """Overlapping picks on six strings. Returns audio and the true pick times."""
    rng = np.random.default_rng(seed)
    notes = [(s, hz(m + shift)) for s, m in (PATTERN * 4)[:count]]
    times = lead + np.arange(count) * step + rng.uniform(-0.012, 0.012, count)
    n = round((times[-1] + tail) * SR)
    y = np.zeros(n)
    for i, (s, f) in enumerate(notes):
        a = round(times[i] * SR)
        later = (j for j in range(i + 1, count) if notes[j][0] == s or not ring)
        end = next((round(times[j] * SR) for j in later), n)
        v = string(f, end - a, rng, bright) * rng.uniform(0.55, 1)
        m = min(len(v), 360)
        v[-m:] *= np.linspace(1, 0, m)
        y[a:end] += v
    return (0.3 * y / abs(y).max()).astype("float32"), times


EMPTY = "empty-slot"
ACOUSTIC = dict(
    Bypass="0", FullScreen="0", Mix="0.4", Body="5", Top="5", Bass="5", Treble="5",
    BodyType="1", ABC="A", Pickup="S",
)  # fmt: skip
EQ = dict(Bypass="0", FullScreen="0", Level="1", **{
    f"Band{hz}": "1" for hz in (100, 200, 400, 800, 1600, 3200, 6400)
})  # fmt: skip


def _bank(tag, slots, devices=()):
    ids = " ".join(
        f'Stomp{i}="{devices[i][0] if i < len(devices) else EMPTY}"' for i in range(slots)
    )
    body = "".join(
        f"<Slot{i} "
        + (" ".join(f'{k}="{v}"' for k, v in devices[i][1].items()) if i < len(devices) else "")
        + "/>"
        for i in range(slots)
    )
    return f'<{tag} Bypass="0" Mute="0" OutputVolume="1" {ids}>{body}</{tag}>'


def template(pedals=(), amp='Model="tonex"', head='ToneModelGUID="x" ToneModelName="x"'):
    """A preset with the same structure AmpliTube 5 saves, using invented device names."""
    cab = (
        '<Cab{0} Bypass="0" Mute="0" CabModel="custom" IRDecimation="1"><Cab Volume="0" '
        'CustomIRName="" CustomIRCabID="0" CustomIRBufferL="" CustomIRBufferR="" Phase="0"/></Cab{0}>'
    )
    studio = " ".join(
        f'Cab{n}_{k}="{v}"'
        for n in (1, 2)
        for k, v in dict(Bus_Level=-6 * (n - 1), Bus_Pan=1 if n > 1 else 0.5, Bus_Mute=0,
                         Bus_Solo=0, Bus_Phase=0, Room_Mute=0).items()
    )  # fmt: skip
    amps = "".join(
        f'<Amp{p} Bypass="0" Mute="0" OutputVolume="1" {amp}><Amp {head}/></Amp{p}>'
        + cab.format(p)
        for p in "AB"
    )
    return (
        '<Preset Format="at5p"><Chain Preset="Chain11"/><MetaInfo SoundCharacter="Clean"/>'
        '<Input Input="1"/><Output Output="1"/>'
        + _bank("StompA1", 6, pedals)
        + "".join(_bank(k, 6) for k in ("StompA2", "StompB1", "StompB2", "StompB3"))
        + _bank("StompStereo", 3)
        + '<RackA Bypass="0"/><RackB Bypass="0"/>'
        + amps
        + f'<Studio Bypass="0" Mute="0" {studio}/>'
        '<RackMaster Bypass="1"><Slot0 Bypass="1" ChorusLevel="0" Rate="1"/>'
        '<Slot1 Bypass="1" DelayTime="300" Feedback="0" Mix="0"/>'
        '<Slot2 Bypass="1" DecayTime="1" Mix="0"/></RackMaster></Preset>'
    )


def install(templates, presets):
    """Write templates and a few presets that contain every supported device."""
    for key in ("native", "space"):
        (templates / (key + ".at5p")).write_text(template(), encoding="utf-8")
    presets.mkdir(parents=True, exist_ok=True)
    for i, (comp, drive) in enumerate(((10, 0.5), (45, 4), (80, 9))):
        pedals = [
            ("dev-comp", dict(Bypass="0", FullScreen="0", Comp=comp, Level=0.6 + 0.4 * i)),
            ("dev-acoustic", ACOUSTIC),
            ("dev-eq", EQ),
            ("dev-drive", dict(Bypass="0", FullScreen="0", Drive=drive, Tone=3 + i, Level=4 + i)),
        ]
        text = template(
            pedals,
            'Model="native-clean"',
            f'Volume_TestClean="{4 + i}" Bass_TestClean="5" Treble_TestClean="{4 + i}"',
        )
        (presets / f"Bank {i}.at5p").write_text(text, encoding="utf-8")


def _shape(x, points):
    """Linear-phase-free magnitude shaping with a minimum-phase filter."""
    from dsp import CENTERS, convolve, minimum_ir

    f, g = zip(*points, strict=True)
    h = minimum_ir(np.interp(np.log2(CENTERS), np.log2(f), g))
    return convolve(x, h)


def _pedal(x, a):
    v = lambda k: float(a[k])
    if "BodyType" in a:
        top = {"A": 1.0, "B": 1.5, "C": 0.6}[a["ABC"]] * (v("Top") - 2) * 1.4
        body = 120 * v("BodyType")
        wet = _shape(
            x,
            [(80, v("Bass") - 5), (body, 1.6 * v("Body")), (700, -5), (2500, 0),
             (5000, top), (9000, top + v("Treble") - 5)],
        )  # fmt: skip
        # The body also restores the pick, which no linear cabinet can do.
        fast = np.sqrt(ndimage.uniform_filter1d(x * x, 96) + 1e-9)
        slow = np.sqrt(ndimage.uniform_filter1d(x * x, 4800) + 1e-9)
        wet = wet * np.clip(fast / slow, 0.5, 2.5) ** 0.8
        return (1 - v("Mix")) * x + v("Mix") * wet
    if "Comp" in a:
        env = np.sqrt(ndimage.uniform_filter1d(x * x, 960) + 1e-8)
        return x * (env / 0.1) ** (-v("Comp") / 130) * v("Level")
    if "Band100" in a:
        bands = [(hz, 20 * np.log10(v(f"Band{hz}"))) for hz in (100, 200, 400, 800, 1600, 3200, 6400)]
        return _shape(x, bands) * v("Level")
    return np.tanh(x * 10 ** (v("Drive") / 6)) * v("Level") / 10


VOICES = {
    "clean": (-1.0, [(80, -2), (400, 0), (2000, 2), (8000, 1)]),
    "warm": (0.2, [(80, 3), (300, 4), (1500, -2), (6000, -9)]),
    "lead": (1.4, [(80, -6), (700, 5), (2500, 3), (7000, -4)]),
}


def _amp(x, node):
    head = node.find("Amp").attrib
    if "ToneModelGUID" in head:
        drive, voice = VOICES[head["ToneModelGUID"]]
        gain = float(head["Gain"])
        post = [("Bass", 120), ("Mid", 700), ("Treble", 3000), ("Presence", 6000)]
        tone = [(hz, 0.8 * (float(head[k]) - 5)) for k, hz in post]
    else:
        drive, voice, gain = -0.6, [(80, 0), (900, -3), (4000, 4)], float(head["Volume_TestClean"])
        tone = [(120, float(head["Bass_TestClean"]) - 5), (3000, float(head["Treble_TestClean"]) - 5)]
    y = _shape(x, voice) * 10 ** ((gain * 5 + drive * 10) / 20)
    return _shape(np.tanh(y) * 0.4, tone)


def _cab(x, node):
    from dsp import convolve

    if node.get("Bypass") == "1":
        return np.column_stack((x, x))
    c = node.find("Cab")
    irs = [np.frombuffer(rig.decode(c.get(k)), "<f4")[2:] for k in ("CustomIRBufferL", "CustomIRBufferR")]
    return np.column_stack([convolve(x, h) for h in irs]) * 10 ** (float(c.get("Volume")) / 20)


def simulate(x, r):
    """Follow the signal exactly as the preset routes it."""

    def bank(y, name):
        node = r.find(name)
        if node is None or node.get("Bypass") == "1":
            return y
        for slot in node:
            if slot.tag.startswith("Slot") and slot.attrib and slot.get("Bypass") != "1":
                y = _pedal(y, slot.attrib)
        return y

    x = np.asarray(x, dtype=np.float64) * float(r.find("Input").get("Input"))
    x = bank(x, "StompA1")
    if r.find("Chain").get("Preset") == "Chain12":
        a = _cab(_amp(bank(x, "StompB1"), r.find("AmpA")), r.find("CabA"))
        b = _cab(_amp(bank(x, "StompB2"), r.find("AmpB")), r.find("CabB"))
        s = r.find("Studio")
        assert r.find("CabB/Cab").get("CustomIRCabID") == "1"
        assert s.get("Cab2_Bus_Pan") == "0.5" and s.get("Cab2_Room_Mute") == "1"
        y = a + b * 10 ** (float(s.get("Cab2_Bus_Level")) / 20)
    else:
        y = _cab(_amp(bank(x, "StompA2"), r.find("AmpA")), r.find("CabA"))
    rack = r.find("RackMaster")
    if rack.get("Bypass") != "1":
        d = rack.find("Slot1")
        if d.get("Bypass") != "1":
            n = round(float(d.get("DelayTime")) * SR / 1000)
            for k in range(1, 4):
                g = float(d.get("Mix")) / 50 * (float(d.get("Feedback")) / 100) ** (k - 1)
                if n * k < len(y):
                    y[n * k :] += g * y[: len(y) - n * k] if k == 1 else 0
    return (y * float(r.find("Output").get("Output"))).astype("float32")


def responses(r):
    """Every active custom cabinet in a preset: {path: samples x channels}."""
    out = {}
    for path in "AB"[: 2 if r.find("Chain").get("Preset") == "Chain12" else 1]:
        node = r.find(f"Cab{path}")
        if node.get("Bypass") != "1":
            sides = [node.find("Cab").get("CustomIRBuffer" + k) for k in "LR"]
            out[path] = np.column_stack([np.frombuffer(rig.decode(v), "<f4")[2:] for v in sides])
    return out


def flush(r, count=2):
    """AmpliTube 5.10.8 returns custom cabinets with the last two samples cleared."""
    for node in (r.find("CabA/Cab"), r.find("CabB/Cab")):
        for k in ("CustomIRBufferL", "CustomIRBufferR"):
            if node is not None and node.get(k):
                raw = np.frombuffer(rig.decode(node.get(k)), "<f4").copy()
                raw[-count:] = 0
                node.set(k, rig.encode(raw.tobytes()))


class Plugin:
    """The same interface as rig.Host, including recall verification."""

    stable = rig.Host.stable

    def __init__(self):
        self.n = 0
        self.alter = None
        self.check_cancel = lambda: None

    def render(self, x, r):
        self.check_cancel()
        self.n += 1
        y = simulate(x, r)
        back = deepcopy(r)
        flush(back)
        if self.alter:
            self.alter(back)
        rig.verify_recall(r, back)
        rig.check_audio(np.asarray(x, "float32"), y)
        return y


def noise_wide(y, seed=5):
    """Decorrelate two channels like a double-tracked guitar."""
    d = signal.lfilter([0.6, 0, 0, 1], [1, 0, 0, 0.6], y[:, 1])
    return np.column_stack((y[:, 0], np.r_[np.zeros(430), d[:-430]])).astype("float32")
