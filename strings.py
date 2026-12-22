"""Pick-by-pick analysis for ringing arpeggios, where earlier strings are still sounding.

Every measurement is tied to one detected pick. A new note is separated from the
strings already ringing by the energy that *appears* at its attack. String and fret
numbers are playable suggestions. Audio alone cannot prove which string was used.
"""

import math
from copy import copy

import numpy as np
from scipy import fft, ndimage, signal

from audioio import mono
from config import SR
from dsp import CENTERS, rnd

HOP = 240  # 5 ms detection grid
OPEN = (64, 59, 55, 50, 45, 40)  # E standard, string 1 to 6, MIDI
PHASES = ((-0.002, 0.026), (0.040, 0.110), (0.130, 0.240))  # attack, body, ring
WEIGHTS = dict(tone_db=0.4, attack_db=0.26, ring_db=0.2, level_db=0.14)
FOCUS = dict(
    balanced=WEIGHTS,
    punch=dict(tone_db=0.28, attack_db=0.48, ring_db=0.1, level_db=0.14),
    sustain=dict(tone_db=0.32, attack_db=0.14, ring_db=0.42, level_db=0.12),
)


def _bank(n, lo=70, hi=11000, per=5):
    f = np.arange(n // 2 + 1) * SR / n
    c = lo * 2 ** (np.arange(int(np.log2(hi / lo) * per) + 1) / per)
    e = np.r_[c[0] / 2 ** (1 / per), c, c[-1] * 2 ** (1 / per)]
    up = (f - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None]
    down = (e[2:, None] - f) / (e[2:] - e[1:-1])[:, None]
    w = np.maximum(0, np.minimum(up, down))
    return w[w.sum(1) > 0].astype(np.float32)


def _frames(m, n, hop):
    x = np.pad(m, (n // 2, n // 2))
    return np.lib.stride_tricks.sliding_window_view(x, n)[::hop]


def _spectra(m, n, hop):
    window = signal.windows.hann(n).astype(np.float32)
    view = _frames(m, n, hop)
    # Long takes stay within a bounded amount of temporary memory.
    return np.concatenate(
        [abs(fft.rfft(view[i : i + 2048] * window, axis=1)) for i in range(0, len(view), 2048)]
    )


def _rise(m, n, lag):
    mag = np.concatenate(
        [
            abs(fft.rfft(v * signal.windows.hann(n).astype(np.float32), axis=1)) @ _bank(n).T
            for v in np.array_split(_frames(m, n, HOP), max(1, len(m) // (HOP * 2048)))
        ]
    )
    # Each band is judged against its own recent peak, so a quiet pick edge above
    # a loud ringing bass string still counts.
    peak = np.maximum(ndimage.maximum_filter1d(mag, 401, axis=0), mag.max() * 3e-3)
    z = np.log1p(20 * mag / peak) / math.log(21)
    before = ndimage.maximum_filter1d(z, 3, axis=1)
    d = np.zeros_like(z)
    d[lag:] = np.maximum(0, z[lag:] - before[:-lag])
    return d.mean(1)


def _fine(m):
    """Broadband rise on a 1 ms grid. Places a pick that was already detected."""
    mag = _spectra(m, 384, 48)[:, 2:88]
    peak = np.maximum(ndimage.maximum_filter1d(mag.max(1), 301)[:, None], 1e-6)
    z = np.log1p(200 * mag / peak)
    d = np.zeros(len(z))
    d[6:] = np.maximum(0, z[6:] - z[:-6]).mean(1)
    return ndimage.gaussian_filter1d(d, 1.5)


def picks(x):
    """Detected pick times in seconds, with strength relative to the local threshold."""
    m = mono(x)
    top = float(np.max(abs(m)))
    if len(m) < SR * 0.3 or top < 1e-7:
        return []
    m = (m / top).astype(np.float32)
    short, long = _rise(m, 1024, 3), _rise(m, 2048, 5)
    # The floors reject steady tones and broadband noise, which have no real rises.
    d = short / max(np.percentile(short, 98), 0.045) + 0.7 * long / max(
        np.percentile(long, 98), 0.045
    )
    d = ndimage.gaussian_filter1d(d, 1.2)
    local = ndimage.maximum_filter1d(ndimage.gaussian_filter1d(d, 2), 161)
    middle = ndimage.median_filter(d, 81)
    spread = ndimage.percentile_filter(d, 75, 81) - middle
    floor = np.maximum(1.6 * ndimage.median_filter(d, 41) + 2 * spread, 0.22 * local) + 0.05
    peaks = signal.find_peaks(d, distance=14)[0]
    strong = [int(p) for p in peaks if d[p] > floor[p]]
    weak = [int(p) for p in peaks if 0.5 * floor[p] < d[p] <= floor[p]]
    found = {p: False for p in strong}
    # A soft pick can hide under loud strings. Accept a weaker rise only where the
    # surrounding figure has an obvious gap on its own pulse.
    for i in range(len(strong) - 1):
        near = np.diff(strong[max(0, i - 4) : i + 6])
        gap, step = strong[i + 1] - strong[i], float(np.median(near))
        count = round(gap / step)
        if not 1.6 < gap / step < 4.4 or abs(gap / step - count) >= 0.3:
            continue
        for j in range(1, count):
            wanted = strong[i] + j * gap / count
            hits = [p for p in weak if abs(p - wanted) < 0.2 * step]
            if hits:
                found[max(hits, key=lambda p: d[p])] = True
    fine = _fine(m)
    rows = []
    for p in sorted(found):
        a, b = max(0, p * 5 - 38), min(len(fine), p * 5 + 14)
        w = fine[a:b]
        if not len(w):
            continue
        j = top_i = int(np.argmax(w))
        while j > 0 and w[j - 1] > 0.35 * w[top_i]:
            j -= 1
        t = (a + j) * 0.001 + 0.001
        if rows and t - rows[-1]["time"] <= 0.045:
            continue
        rows.append(
            dict(
                time=round(t, 4),
                strength=rnd(min(9, d[p] / floor[p])),
                recovered=found[p],
            )
        )
    return rows


def _segment(m, start, stop):
    a, b = round(start * SR), round(stop * SR)
    y = m[max(0, a) : max(0, min(len(m), b))]
    return y if len(y) >= 480 else np.zeros(480, np.float32)


def _spectrum(m, start, stop, n=16384):
    y = _segment(m, start, stop)
    y = y * signal.windows.hann(len(y))
    return abs(fft.rfft(y, n=n)) * 2 / (len(y) * 0.5)


GRID = 2 ** (np.arange(0, 12 * 5.4, 0.1) / 12)


def _pitch(new, low):
    """Harmonic salience of the energy that appeared at a pick."""
    f0 = low * GRID
    f0 = f0[f0 < 1300]
    if new.max() < 1e-7:
        return None, 0.0
    level = np.sqrt(new / new.max())
    ks = np.arange(1, 13)
    bins = f0[:, None] * ks * (16384 / SR)
    lo = np.floor(bins).astype(int)
    # Wire stiffness and tuning move upper partials a little. Search nearby bins.
    reach = np.arange(-2, 4)
    value = level[np.minimum(lo[:, :, None] + reach, len(level) - 1)].max(2)
    weight = 0.84 ** (ks - 1.0)
    comb = value @ weight / weight.sum()
    # A subharmonic has empty odd teeth. An octave error misses the fundamental.
    odd = (value[:, ::2] * weight[::2]).sum(1) / weight[::2].sum()
    even = (value[:, 1::2] * weight[1::2]).sum(1) / weight[1::2].sum()
    salience = comb - 0.55 * np.maximum(0, even - odd) + 0.12 * value[:, 0]
    i = int(np.argmax(salience))
    rest = salience.copy()
    rest[abs(12 * np.log2(f0 / f0[i])) < 0.8] = 0
    margin = float((salience[i] - rest.max()) / (salience[i] + 1e-9))
    f = f0[i]
    # Refine from the strongest resolved partials.
    votes = []
    for k in ks[:6]:
        c = round(f * k * 16384 / SR)
        w = max(3, round(c * 0.018))
        a = new[max(1, c - w) : c + w + 1]
        if len(a) < 3 or a.max() < 0.05 * new.max():
            continue
        j = int(np.argmax(a)) + max(1, c - w)
        if not 1 <= j < len(new) - 1:
            continue
        y0, y1, y2 = np.log(new[j - 1 : j + 2] + 1e-12)
        delta = np.clip(0.5 * (y0 - y2) / min(y0 - 2 * y1 + y2, -1e-9), -0.5, 0.5)
        votes.append(((j + delta) * SR / 16384 / k, a.max()))
    if votes:
        hz, w = np.array(votes).T
        order = np.argsort(hz)
        f = hz[order][np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]
    return float(f), float(np.clip(margin * 4 + salience[i] - 0.25, 0, 1))


def _ring(m, notes, i):
    """Decay of this note's own partials while later strings are picked over it."""
    f = notes[i]["hz"]
    t = notes[i]["time"]
    if f is None:
        return None, None
    end = min(len(m) / SR, t + 1.6)
    for later in notes[i + 1 :]:
        if later["time"] >= end:
            break
        if later["hz"] and abs(12 * math.log2(later["hz"] / f)) < 0.6:
            end = later["time"] - 0.01
            break
    if end - t < 0.24:
        return None, None
    others = [n["hz"] for n in notes[max(0, i - 6) : i + 8] if n["hz"] and n is not notes[i]]
    partials = []
    for k in range(1, 9):
        p = f * k
        if p > 5200:
            break
        clear = all(
            abs(o * max(1, round(p / o)) - p) > max(9, 0.012 * p)
            for o in others
            if abs(12 * math.log2(o / f)) >= 0.6
        )
        if clear:
            partials.append(p)
    if not partials:
        return None, None
    starts = np.arange(t + 0.05, end - 0.085, 0.03)
    if len(starts) < 5:
        return None, None
    n = 4096
    index = np.round(starts * SR).astype(int)[:, None] + np.arange(n)
    y = np.take(np.pad(m, (0, n)), np.minimum(index, len(m) + n - 1))
    phase = np.exp(-2j * np.pi * np.array(partials)[:, None] * np.arange(n) / SR)
    window = signal.windows.hann(n)
    power = (abs((y * window) @ phase.T) ** 2).sum(1)
    level = 10 * np.log10(power + 1e-16)
    level = np.minimum.accumulate(ndimage.median_filter(level, 3) + 1.5) - 1.5
    use = level > level[0] - 34
    if use.sum() < 5:
        return None, None
    s, y = starts[use] - starts[0], level[use]
    slopes = [
        (y[b] - y[a]) / (s[b] - s[a]) for a in range(len(s)) for b in range(a + 3, len(s))
    ]
    return rnd(np.median(slopes)), rnd(end - t)


def _carries(m, a, b):
    """Is the pitch of one pick still sounding after the next pick? None when unclear."""
    f, g, t = a["hz"], b["hz"], b["time"]
    n = 4096
    first, last = round((t - 0.006) * SR) - n, round((t + 0.035) * SR)
    if not f or not g or abs(12 * math.log2(g / f)) < 0.6 or first < 0 or last + n > len(m):
        return None
    # Partials that the new note also contains say nothing about the old one.
    own = [f * k for k in range(1, 9) if f * k < 4000]
    own = [p for p in own if abs(g * max(1, round(p / g)) - p) > 32]
    if not own:
        return None
    phase = np.exp(-2j * np.pi * np.array(own)[:, None] * np.arange(n) / SR)
    phase = phase * signal.windows.hann(n)
    before, after = (abs(phase @ m[i : i + n]) ** 2 for i in (first, last))
    strong = before > max(0.01 * before.max(), 1e-12)
    if not strong.any():
        return None
    drop = 10 * np.log10((before[strong] + 1e-14) / (after[strong] + 1e-14))
    return bool(np.median(drop) < 9)


def _strings(notes, offset=0.0):
    """A playable route. Neighbouring notes that ring together need different strings."""
    states = []
    for n in notes:
        options = []
        if n["hz"]:
            midi = 69 + 12 * math.log2(n["hz"] / 440) - offset
            for s, base in enumerate(OPEN, 1):
                fret = round(midi - base)
                if 0 <= fret <= 21 and abs(midi - base - fret) < 0.45:
                    options.append((s, fret))
        states.append(options or [None])
    cost = [[0.0 if o is None else 0.05 * o[1] for o in states[0]]] if states else []
    back = []
    for i in range(1, len(states)):
        row, links = [], []
        for o in states[i]:
            best = (math.inf, 0)
            for j, p in enumerate(states[i - 1]):
                c = cost[-1][j]
                if o and p:
                    if o[1] and p[1]:
                        c += 0.16 * abs(o[1] - p[1])
                    if o[0] == p[0] and o[1] != p[1]:
                        c += 0.9
                best = min(best, (c, j))
            row.append(best[0] + (0.05 * o[1] if o else 0.5))
            links.append(best[1])
        cost.append(row)
        back.append(links)
    if not states:
        return
    k = int(np.argmin(cost[-1]))
    for i in range(len(states) - 1, -1, -1):
        o = states[i][k]
        notes[i].update(string=o[0] if o else None, fret=o[1] if o else None)
        if i:
            k = back[i - 1][k]


def name(hz):
    if not hz:
        return None
    midi = round(69 + 12 * math.log2(hz / 440))
    return "C C# D D# E F F# G G# A A# B".split()[midi % 12] + str(midi // 12 - 1)


def analyze(x, low=69, tuning=0.0):
    """Per-pick pitch, attack, brightness and ring, with a string suggestion."""
    m = mono(x).astype(np.float64)
    found = picks(x)
    notes = []
    for i, p in enumerate(found):
        t = p["time"]
        stop = found[i + 1]["time"] if i + 1 < len(found) else len(m) / SR
        tail = min(stop - 0.004, t + 0.24)
        gone = _spectrum(m, t - 0.105, t - 0.006)
        here = _spectrum(m, t + 0.012, max(tail, t + 0.075))
        new = np.maximum(0, here - 1.05 * gone)
        new[: int(0.92 * low * 16384 / SR)] = 0
        new[int(6000 * 16384 / SR) :] = 0
        hz, sure = _pitch(new, low)
        attack, body = _segment(m, t - 0.002, t + 0.026), _segment(m, t + 0.04, t + 0.11)
        before = np.mean(_segment(m, t - 0.03, t - 0.004) ** 2)
        a, b = np.mean(attack**2), np.mean(body**2)
        edge = np.mean(np.diff(attack) ** 2) / (np.mean(np.diff(body) ** 2) + 1e-14)
        notes.append(
            dict(
                time=t,
                hz=hz,
                note=name(hz),
                pitch_confidence=rnd(sure),
                attack_db=rnd(10 * math.log10((a + 1e-14) / (b + 1e-14))),
                new_energy_db=rnd(10 * math.log10((max(a, b) + 1e-14) / (before + 1e-14))),
                edge_db=rnd(10 * math.log10(edge + 1e-14)),
                level_db=rnd(10 * math.log10(b + 1e-14)),
                strength=p["strength"],
                recovered=p["recovered"],
            )
        )
    for i, n in enumerate(notes):
        n["decay_db_s"], n["ring_s"] = _ring(m, notes, i)
    _strings(notes, tuning)
    held = [_carries(m, a, b) for a, b in zip(notes, notes[1:])]
    held = [v for v in held if v is not None]
    clear = [n["pitch_confidence"] for n in notes if n["hz"]]
    return dict(
        picks=len(notes),
        pulse_s=rnd(np.median(np.diff([n["time"] for n in notes]))) if len(notes) > 2 else None,
        ringing_fraction=rnd(np.mean(held)) if len(held) > 2 else 0.0,
        attack_db=rnd(np.median([n["attack_db"] for n in notes])) if notes else None,
        decay_db_s=rnd(np.median([n["decay_db_s"] for n in notes if n["decay_db_s"] is not None]))
        if any(n["decay_db_s"] is not None for n in notes)
        else None,
        confidence=rnd(np.mean(clear) * len(clear) / len(notes)) if clear else 0.0,
        notes=notes,
        note="Pitch, string and fret are estimates. Ring is measured on partials no other nearby "
        "note shares.",
    )


def _semitones(notes):
    return np.array([69 + 12 * math.log2(n["hz"] / 440) if n["hz"] else np.nan for n in notes])


def pair(ref, take):
    """Match picks in order. Tolerates an offset, tempo drift, skips and another tuning."""
    from alignment import _path, _predicted, _trend

    fail = dict(usable=False, pairs=[], confidence=0.0, transpose_st=None, coverage=0.0)
    if min(len(ref), len(take)) < 5:
        return dict(fail, reason="Fewer than five clear picks on one side.")
    a, b = (np.array([n["time"] for n in v]) for v in (ref, take))
    pa, pb = _semitones(ref), _semitones(take)
    diff = pb[None, :] - pa[:, None]
    pulse = min(np.median(np.diff(a)), np.median(np.diff(b)))
    tolerance = float(np.clip(0.3 * pulse, 0.03, 0.12))
    best = None

    def reward(expected, shift):
        r = 1 - ((expected[:, None] - b) / tolerance) ** 2
        off = np.abs(diff - shift)
        # An octave label can be wrong. A clearly different note is unlikely.
        wrap = np.minimum(off, np.abs(off - 12) + 0.35)
        return r - np.nan_to_num(np.minimum(0.55 * wrap, 0.62), nan=0.25)

    # Test a small set of tempo ratios and starting offsets by actual agreement.
    ratio = np.median(np.diff(b)) / np.median(np.diff(a))
    span = min(len(a), len(b))
    for scale in sorted({1.0, float(ratio) if 0.6 < ratio < 1.6 else 1.0}):
        base = scale * a
        for i in range(min(8, span)):
            for j in range(min(8, span)):
                if min(i, j) > 1:
                    continue
                e = base + b[j] - base[i]
                near = np.abs(e[:, None] - b)
                hit = near.min(1) < tolerance
                k = near.argmin(1)
                d = diff[np.arange(len(a)), k][hit]
                d = d[np.isfinite(d)]
                if hit.sum() < 4 or not len(d):
                    continue
                center = d[np.argmax([(abs(d - v) < 0.4).sum() for v in d])]
                shift = float(np.median(d[abs(d - center) < 0.4]))
                agree = (abs(d - shift) < 0.5).sum()
                rank = hit.sum() + 1.2 * agree - 0.12 * abs(shift) - 0.02 * (i + j)
                if best is None or rank > best[0]:
                    best = rank, scale, b[j] - base[i], shift
    if best is None:
        return dict(fail, reason="No consistent timing between the two performances.")
    _, scale, offset, shift = best
    pairs = _path(reward(scale * a + offset, shift))
    if len(pairs) >= 4:
        scale, offset = _trend(pairs, a, b)
        expected = _predicted(pairs, a, b, scale, offset)
        pairs = _path(reward(expected, shift))
    coverage = 2 * len(pairs) / (len(a) + len(b))
    if len(pairs) < 5 or coverage < 0.5:
        return dict(fail, coverage=rnd(coverage), reason="Too few matching picks to compare.")
    i, j = np.array(pairs).T
    scale, offset = _trend(pairs, a, b)
    residual = np.abs(b[j] - _predicted(pairs, a, b, scale, offset)[i])
    d = diff[i, j] - shift
    d = d[np.isfinite(d)]
    same = np.mean(np.minimum(abs(d), abs(abs(d) - 12)) < 0.5) if len(d) else 0.0
    confidence = math.sqrt(coverage) * (0.35 + 0.65 * same) * math.exp(-np.median(residual) / 0.05)
    out = dict(
        usable=bool(confidence >= 0.42),
        pairs=[(int(p), int(q)) for p, q in pairs],
        confidence=rnd(confidence),
        coverage=rnd(coverage),
        transpose_st=rnd(shift) if len(d) else None,
        pitch_agreement=rnd(same),
        lag_ms=rnd(1000 * offset),
        drift_ms_per_s=rnd(1000 * (scale - 1)),
        reason=None,
    )
    if not out["usable"]:
        out["reason"] = "The picks do not agree well enough in time and pitch."
    return out


def cells(x, times):
    """Power per pick, phase (attack, body, ring) and third-octave band."""
    m = np.asarray(x, dtype=np.float32)
    m = m[:, None] if m.ndim == 1 else m
    n = 2048
    edges = np.r_[CENTERS / 2 ** (1 / 6), CENTERS[-1] * 2 ** (1 / 6)]
    f = fft.rfftfreq(n, 1 / SR)
    # Fractional bin overlap keeps narrow low bands from switching on single bins.
    width = SR / n
    lo, hi = np.maximum(edges[:-1, None], f - width / 2), np.minimum(edges[1:, None], f + width / 2)
    bands = np.maximum(0, hi - lo) / width
    out = np.zeros((len(times), len(PHASES), len(CENTERS)))
    window = signal.windows.hann(n).astype(np.float32)
    pad = np.pad(m, ((n, n + SR // 2), (0, 0)))
    following = np.r_[times[1:], np.inf]
    for p, (a, b) in enumerate(PHASES):
        # Centre each window inside its phase. The attack uses a shorter taper.
        size = min(n, round((b - a) * SR) + (0 if p else 384))
        taper = window if size == n else np.pad(signal.windows.hann(size), (0, n - size))
        taper = (taper / math.sqrt(np.sum(taper**2))).astype(np.float32)
        centers = [(a + b) / 2] if size < n else np.linspace(a + n / 2 / SR, b - n / 2 / SR, 3)
        used = 0
        for c in centers:
            limit = np.minimum(np.asarray(times) + c, following - size / 2 / SR - 0.002)
            start = np.round(limit * SR).astype(int) - size // 2 + n
            start = np.clip(start, 0, len(pad) - n)
            y = pad[start[:, None] + np.arange(n)]
            power = (abs(fft.rfft(y * taper[None, :, None], axis=1)) ** 2).mean(2)
            out[:, p] += power @ bands.T
            used += 1
        out[:, p] /= used
    return out


COARSE = ((0, 5), (5, 9), (9, 12), (12, 15), (15, 18), (18, 22))


class PickMatch:
    """Compare processed versions of one performance with a reference, pick by pick.

    Timing is learned once from the untouched source. Each candidate then costs one
    short measurement, so a search can use every string of an arpeggio.
    """

    def __init__(self, reference, source, low=69, tuning=0.0, known=None, focus="balanced"):
        self.reference = known or analyze(reference, low, tuning)
        self.weights = FOCUS[focus]
        self.source = analyze(source, low, tuning)
        self.match = pair(self.reference["notes"], self.source["notes"])
        self.usable = self.match["usable"]
        if not self.usable:
            return
        i, j = np.array(self.match["pairs"]).T
        self.i, self.j = i, j
        self.ref_times = np.array([self.reference["notes"][k]["time"] for k in i])
        self.times = np.array([self.source["notes"][k]["time"] for k in j])
        self.target = cells(reference, self.ref_times)
        # Later picks bound the ring window. A skipped pick still ends the previous note.
        self.weight = np.clip(
            [
                min(self.reference["notes"][p]["strength"], self.source["notes"][q]["strength"])
                for p, q in self.match["pairs"]
            ],
            0.5,
            1.5,
        )

    def adjust(self, spectrum_db=None, attack_db=0.0, tail_db=0.0):
        """Apply a requested tone change to every pick of the target."""
        if not self.usable:
            return
        if spectrum_db is not None:
            self.target = self.target * 10 ** (np.asarray(spectrum_db) / 10)
        self.target[:, 0] *= 10 ** (attack_db / 10)
        self.target[:, 2] *= 10 ** (tail_db / 10)

    def part(self, start, stop):
        """The picks inside one section, in seconds from the start of that section."""
        end = stop - PHASES[-1][1] - 0.02
        keep = np.minimum(self.times, self.ref_times) >= start
        keep &= np.maximum(self.times, self.ref_times) < end
        m = copy(self)
        m.i, m.j, m.weight = self.i[keep], self.j[keep], self.weight[keep]
        m.times, m.ref_times = self.times[keep] - start, self.ref_times[keep] - start
        m.target = self.target[keep]
        pairs = [p for p, k in zip(self.match["pairs"], keep, strict=True) if k]
        m.match = dict(self.match, pairs=pairs)
        m.usable = len(pairs) >= 4
        return m

    @staticmethod
    def _levels(power):
        coarse = np.stack([power[:, :, a:b].sum(2) for a, b in COARSE], axis=2)
        total = power.sum(2)
        floor = total.max() * 10**-5
        return 10 * np.log10(coarse + floor * 0.2), 10 * np.log10(total + floor)

    def compare(self, y):
        """Signed per-pick differences. Overall output level never affects the result."""
        a, at = self._levels(self.target)
        b, bt = self._levels(cells(y, self.times))
        gain = np.median(bt[:, 1] - at[:, 1])
        tone = (b[:, 1] - bt[:, 1:2]) - (a[:, 1] - at[:, 1:2])
        return dict(
            tone=np.clip(tone, -18, 18),
            level=bt[:, 1] - at[:, 1] - gain,
            attack=(bt[:, 0] - bt[:, 1]) - (at[:, 0] - at[:, 1]),
            ring=(bt[:, 2] - bt[:, 1]) - (at[:, 2] - at[:, 1]),
            edge=(b[:, 0, 3:].mean(1) - bt[:, 0]) - (a[:, 0, 3:].mean(1) - at[:, 0]),
        )

    def score(self, y):
        d = self.compare(y)
        w = self.weight / self.weight.sum()
        use = np.array([0.6, 1, 1, 1, 0.8, 0.4])
        tone = np.sqrt((d["tone"] ** 2 @ use) / use.sum())
        parts = dict(
            tone_db=float(w @ tone),
            attack_db=float(w @ np.minimum(abs(d["attack"]) + 0.35 * abs(d["edge"]), 16)),
            ring_db=float(w @ np.minimum(abs(d["ring"]), 16)),
            level_db=float(w @ np.minimum(abs(d["level"]), 16)),
        )
        return dict(
            error=rnd(sum(self.weights[k] * v for k, v in parts.items())),
            components={k: rnd(v) for k, v in parts.items()},
            pairs=len(self.i),
            attack_bias_db=rnd(np.median(d["attack"])),
            ring_bias_db=rnd(np.median(d["ring"])),
            edge_bias_db=rnd(np.median(d["edge"])),
        )

    def rows(self, y):
        d = self.compare(y)
        out = []
        for n, (i, j) in enumerate(self.match["pairs"]):
            a, b = self.reference["notes"][i], self.source["notes"][j]
            out.append(
                dict(
                    pick=n + 1,
                    reference_s=a["time"],
                    take_s=b["time"],
                    note=a["note"],
                    take_note=b["note"],
                    string=b["string"],
                    fret=b["fret"],
                    pitch_confidence=min(a["pitch_confidence"], b["pitch_confidence"]),
                    level_delta_db=rnd(d["level"][n]),
                    attack_delta_db=rnd(d["attack"][n]),
                    edge_delta_db=rnd(d["edge"][n]),
                    ring_delta_db=rnd(d["ring"][n]),
                    tone_error_db=rnd(np.sqrt(np.mean(d["tone"][n] ** 2))),
                    reference_decay_db_s=a["decay_db_s"],
                    take_decay_db_s=b["decay_db_s"],
                )
            )
        return out

    def summary(self):
        """Everything except long note lists, for reports."""
        skip = ("pairs",)
        return dict(
            {k: v for k, v in self.match.items() if k not in skip},
            matched=len(self.match["pairs"]),
            reference_picks=self.reference["picks"],
            take_picks=self.source["picks"],
            ringing_fraction=self.reference["ringing_fraction"],
        )
