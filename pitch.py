"""Natural pitch shifting at a fixed tempo, for auditioning a take in another tuning.

The recording is resampled by the exact ratio. Every pick is then placed back at its
original time and copied without any time processing. Only the ringing part between
two picks is lengthened or shortened, by joining waveforms that are already in phase.
Each pick is positioned from the start of the file, never from the previous splice,
so rounding cannot add up to a tempo change.
"""

import math
from fractions import Fraction

import numpy as np
from scipy import ndimage, signal

from audioio import db, mono
from config import SR
from dsp import rnd
from strings import _fine, analyze, picks

LIMIT = 12


def _ratio(semitones):
    if type(semitones) not in (int, float) or not math.isfinite(semitones):
        raise ValueError("Choose a shift in semitones.")
    if not 0.01 <= abs(semitones) <= LIMIT:
        raise ValueError(f"Choose a shift of 0.01 to {LIMIT} semitones up or down.")
    return Fraction(2 ** (semitones / 12)).limit_denominator(2000)


def _resample(x, ratio):
    up, down = ratio.denominator, ratio.numerator
    size = max(up, down)
    taps = signal.firwin(2 * 40 * size + 1, 0.965 / size, window=("kaiser", 9.0))
    return signal.resample_poly(x, up, down, axis=0, window=taps).astype(np.float64)


def _similarity(x, a, b, lags):
    """Normalized agreement of x[a:b] with the same span displaced by each lag."""
    pattern = x[a:b]
    low, high = int(lags[0]), int(lags[-1])
    area = x[a + low : b + high]
    value = np.zeros(high - low + 1)
    for weight, p, q in (
        (0.76, pattern, area),
        (0.24, np.diff(pattern, axis=0), np.diff(area, axis=0)),
    ):
        k = len(p)
        cross = sum(
            signal.correlate(q[:, c], p[:, c], mode="valid", method="fft")
            for c in range(x.shape[1])
        )
        total = np.cumsum(np.r_[0, np.sum(q * q, axis=1)])
        energy = total[k:] - total[:-k]
        value += weight * 2 * cross / (np.sum(p * p) + energy + 1e-12)
    return value


def _joint(out, x, m, half, old, new, score):
    """Crossfade from source offset `old` to `new` around output sample m."""
    s, e = m - half, m + half
    q = np.sin(np.linspace(0, np.pi / 2, e - s))[:, None] ** 2
    c = float(np.clip(score, -0.2, 1))
    # Hold the level through a partly correlated join.
    gain = np.sqrt(np.maximum(0.5, 1 - 2 * q * (1 - q) * (1 - c)))
    out[s:e] = ((1 - q) * x[s + old : e + old] + q * x[s + new : e + new]) / gain


def _outlook(x, s, e, rest, ahead):
    """Will the final join also be in phase after choosing each of these lags?"""
    slack = round(0.0012 * SR)
    low, high = int(rest.min()) - slack, int(rest.max()) + slack
    s, e = s + ahead, e + ahead
    if s + low < 0 or e + high + 1 >= len(x):
        return 0
    later = _similarity(x, s, e, np.arange(low, high + 1))
    return ndimage.maximum_filter1d(later, 2 * slack + 1)[rest - low]


def _between(out, x, start, stop, old, wanted, novelty):
    """Fill out[start:stop]. Begin at source offset `old`, finish at `wanted`."""
    change = wanted - old
    length = stop - start
    guard = round(0.012 * SR)
    attack = min(round(0.062 * SR), length // 3)
    a, b = start + attack, stop - guard
    room = b - a
    if abs(change) < 2 or room < round(0.012 * SR):
        # Dense strumming leaves no steady region. Change position just before the pick.
        half = max(8, min(round(0.004 * SR), length // 6))
        m = max(start + half, stop - guard // 2 - half)
        end = min(len(out), stop)
        out[start:end] = x[start + old : end + old]
        _joint(out, x, m, half, old, wanted, 0.4)
        out[m + half : end] = x[m + half + wanted : end + wanted]
        return dict(joins=1, worst=0.4)
    # Two joins can share the distance so that both are in phase.
    count = max(2, math.ceil(abs(change) / (0.026 * SR)))
    count = min(count, max(1, room // round(0.018 * SR)))
    half = int(np.clip(room / count / 2.6, 0.005 * SR, 0.021 * SR))
    out[start:stop] = x[start + old : stop + old]
    position, scores, last = old, [], a
    span = round(0.0125 * SR)
    for k in range(count):
        left = count - k
        aim = (wanted - position) / left
        lo, hi = a + half + room * k // count, a + room * (k + 1) // count - half
        lo, hi = max(lo, last + 1), max(hi, max(lo, last + 1))
        spots = np.unique(np.linspace(lo, hi, 4 if left > 1 else 7).astype(int))
        best = None
        # The final join must land on the pick. Allow 1.2 ms so it can stay in phase.
        reach = span if left > 1 else round(0.0012 * SR)
        for m in spots:
            s, e = m - half + position, m + half + position
            low = max(round(aim) - reach, -s)
            high = min(round(aim) + reach, len(x) - e - 1)
            if low > high or s < 0 or e >= len(x):
                continue
            lags = np.arange(low, high + 1)
            value = _similarity(x, s, e, lags)
            if left > 1:
                value = value - 0.1 * ((lags - aim) / reach) ** 2
                if left == 2:
                    value = value + _outlook(x, s, e, wanted - position - lags, room // count)
            else:
                value = value - 0.05 * ((lags - aim) / reach) ** 2
            i, j = (m - half + position) // 48, (m + half + position) // 48
            skip = sorted((0, round(aim / 48)))
            busy = novelty[max(0, i + skip[0]) : j + skip[1] + 1]
            value = value - 0.5 * (float(busy.max()) if len(busy) else 0)
            i = int(np.argmax(value))
            if best is None or value[i] > best[0]:
                best = float(value[i]), int(m), int(lags[i])
        if best is None:
            continue
        _, m, delta = best
        score = float(_similarity(x, m - half + position, m + half + position, [delta])[0])
        _joint(out, x, m, half, position, position + delta, score)
        position += delta
        out[m + half : stop] = x[m + half + position : stop + position]
        last = m + half
        scores.append(score)
    return dict(joins=len(scores), worst=min(scores, default=1.0), end=position)


def shift(x, semitones, low=69):
    """Return a take of identical length, moved by an exact interval at the same tempo."""
    ratio = _ratio(semitones)
    y = np.asarray(x, dtype=np.float32)
    flat = y.ndim == 1
    y = y[:, None] if flat else y
    r = float(ratio)
    n = len(y)
    if n < SR // 2:
        raise ValueError("Use at least half a second of audio.")
    margin = SR // 2
    # Silence on both sides lets the first and last joins reach past the file edges.
    source = _resample(np.pad(y, ((margin, margin), (0, 0))), ratio)
    origin = margin / r
    found = [p["time"] for p in picks(y)]
    lead = round(0.004 * SR)
    anchors = [0]
    for t in found:
        a = round(t * SR) - lead
        if a - anchors[-1] >= round(0.045 * SR) and a < n - round(0.02 * SR):
            anchors.append(a)
    if len(anchors) > 1 and anchors[1] < round(0.06 * SR):
        anchors.pop(1)
    # Long notes and rests keep exact time as well.
    filled = []
    for a, b in zip(anchors, anchors[1:] + [n], strict=True):
        parts = max(1, math.ceil((b - a) / (0.9 * SR)))
        filled += [(round(a + (b - a) * k / parts), k == 0) for k in range(parts)]
    out = np.zeros_like(source, shape=(n, y.shape[1]))
    m = mono(source)
    top = float(np.max(abs(m)))
    novelty = _fine((m / max(top, 1e-9)).astype(np.float32))
    novelty = np.clip(novelty / max(float(np.percentile(novelty, 99.5)), 1e-6), 0, 1)
    offset = round(origin)
    joins, worst = 0, []
    for i, (a, _) in enumerate(filled):
        b = filled[i + 1][0] if i + 1 < len(filled) else n
        # Anchor the pick itself. The join sits just before it.
        pick = b + (lead if i + 1 < len(filled) and filled[i + 1][1] else 0)
        wanted = round(origin + pick / r) - pick
        d = _between(out, source, a, b, offset, wanted, novelty)
        offset = d.get("end", wanted)
        joins += d["joins"]
        worst.append(d["worst"])
    out = out.astype(np.float32)
    report = check(y, out, 12 * math.log2(r), low)
    report.update(
        requested_semitones=rnd(semitones),
        joins=joins,
        join_agreement=rnd(np.median(worst)) if worst else 1.0,
    )
    return (out[:, 0] if flat else out), report


def _peaks(x, t, stop):
    y = x[round(t * SR) : round(stop * SR)]
    if len(y) < 4000:
        return None
    s = np.sqrt(
        np.sum(abs(np.fft.rfft(y * signal.windows.hann(len(y))[:, None], 262144, axis=0)) ** 2, 1)
    )
    return s


def _clock(ta, tb):
    """Where each pick went, even if the whole file runs fast or slow."""
    if len(ta) < 4 or len(tb) < 4:
        return ta, 0.03

    def found(expected):
        return int(np.sum(np.min(abs(expected[:, None] - tb), axis=1) < 0.02))

    best = found(ta), ta
    for scale in np.arange(0.75, 1.34, 0.002):
        for offset in (0.0, tb[0] - scale * ta[0]):
            hits = found(scale * ta + offset)
            # Only a clear majority may replace the assumption of an unchanged tempo.
            if hits > best[0] + 0.12 * len(ta):
                best = hits, scale * ta + offset
    return best[1], 0.03


def check(before, after, semitones, low=69):
    """Measure tempo at the start, middle and end, plus pitch, attacks and sustain."""
    a, b = analyze(before, low)["notes"], picks(after)
    r = 2 ** (semitones / 12)
    ta, tb = np.array([n["time"] for n in a]), np.array([p["time"] for p in b])
    rows, cents, attack, sustain = [], [], [], []
    expected, reach = _clock(ta, tb)
    ma, mb = mono(before), mono(after)

    def level(m, s, e):
        y = m[max(0, round(s * SR)) : round(e * SR)]
        return float(db(np.sqrt(np.mean(y**2)))) if len(y) > 200 else None

    for i, n in enumerate(a):
        t = n["time"]
        if len(tb) and np.min(abs(tb - expected[i])) < reach:
            rows.append((t, float(tb[np.argmin(abs(tb - expected[i]))] - t)))
        stop = min(ta[i + 1] if i + 1 < len(a) else len(before) / SR, t + 0.4) - 0.012
        if stop - t < 0.09:
            continue
        x0, x1 = level(ma, t - 0.002, t + 0.026), level(mb, t - 0.002, t + 0.026)
        y0, y1 = level(ma, t + 0.04, stop), level(mb, t + 0.04, stop)
        if None not in (x0, x1, y0, y1) and y0 > -75:
            attack.append((x1 - y1) - (x0 - y0))
            sustain.append(y1 - y0)
        p, q = _peaks(np.atleast_2d(before.T).T, t + 0.035, stop), None
        if p is not None and n["hz"]:
            q = _peaks(np.atleast_2d(after.T).T, t + 0.035, stop)
            f = np.arange(len(p)) * SR / 262144
            zone = (f > 60) & (f < 1800)
            k = int(np.argmax(p * zone))
            near = (f > f[k] * r * 0.975) & (f < f[k] * r * 1.025)
            j = int(np.argmax(q * near))
            if q[j] > 0.2 * p[k]:
                cents.append(1200 * math.log2(f[j] / f[k]))
    ends = lambda v: rnd(1000 * np.median(v)) if len(v) else None
    third = max(1, len(rows) // 3)
    times = np.array(rows) if rows else np.zeros((0, 2))
    slope = None
    if len(rows) >= 4:
        # Median slope. One misplaced detection cannot look like a tempo change.
        p, q = np.triu_indices(len(rows), 1)
        far = times[q, 0] - times[p, 0] > 0.3 * np.ptp(times[:, 0])
        gap = (times[q, 1] - times[p, 1])[far] / (times[q, 0] - times[p, 0])[far]
        slope = 1000 * float(np.median(gap))
    kept = len(rows) / len(a) if a else None
    d = dict(
        semitones=rnd(semitones),
        same_length=len(before) == len(after),
        picks=len(a),
        picks_kept=len(rows),
        pick_offset_ms=dict(
            first=ends(times[:third, 1]),
            middle=ends(times[third : 2 * third, 1]) if len(rows) >= 3 else None,
            last=ends(times[-third:, 1]),
            worst=rnd(1000 * np.max(abs(times[:, 1]))) if len(rows) else None,
        ),
        tempo_drift_ms_per_s=rnd(slope) if slope is not None else None,
        cents=rnd(np.median(cents)) if cents else None,
        cents_error=rnd(np.median(cents) - 100 * semitones) if cents else None,
        attack_change_db=rnd(np.median(attack)) if attack else None,
        attack_mae_db=rnd(np.mean(np.abs(attack))) if attack else None,
        sustain_change_db=rnd(np.median(sustain)) if sustain else None,
        sustain_mae_db=rnd(np.mean(np.abs(sustain))) if sustain else None,
    )
    problems = []
    if not d["same_length"]:
        problems.append("The length changed.")
    if kept is not None and len(a) >= 4 and kept < 0.8:
        problems.append("Some picks could not be located after shifting.")
    if slope is not None and abs(slope) * np.ptp(times[:, 0]) > max(6, 0.35 * np.ptp(times[:, 0])):
        problems.append("The tempo moved.")
    if d["cents_error"] is not None and abs(d["cents_error"]) > 6:
        problems.append("The measured interval differs from the request.")
    if d["attack_mae_db"] is not None and d["attack_mae_db"] > 2.5:
        problems.append("Pick attacks changed audibly.")
    d.update(passed=not problems, problems=problems)
    if len(a) < 4:
        d["problems"].append("Too few picks to verify the tempo.")
        d["passed"] = None if d["passed"] else False
    return d
