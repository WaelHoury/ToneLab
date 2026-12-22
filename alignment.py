"""Local, diagnostic alignment of two monophonic performances at 48 kHz.

The path can skip events in either performance. It never stretches, resamples
or edits the audio for playback or fitting. Times are local to the supplied clips.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage

from audioio import db, mono
from config import SR
from dsp import rms, rnd, track, transients


def regions(spec, frames):
    """Validate independent half-open ranges in *both* source timelines."""
    if not isinstance(spec, list) or not 2 <= len(spec) <= 12:
        raise ValueError("Choose 2–12 passages, including fit and held passages.")

    def samples(x, minimum=0):
        if (
            isinstance(x, bool)
            or not isinstance(x, (float, int))
            or not minimum <= x <= frames / SR
        ):
            raise ValueError("Check passage offsets and duration. Use at least 0.5 s per passage.")
        return round(x * SR)

    result, names = [], set()
    occupied = {"start": [], "take_start": []}
    for i, row in enumerate(spec, 1):
        if not isinstance(row, dict) or row.get("role") not in ("fit", "held"):
            raise ValueError("Each passage needs a role of fit or held.")
        name = row.get("name", f"Passage {i}")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
            raise ValueError("Use a passage name of 1–80 characters.")
        name = name.strip()
        if name.casefold() in names:
            raise ValueError("Use a different name for each passage.")
        names.add(name.casefold())
        n = samples(row.get("seconds"), 0.5)
        item = dict(name=name, role=row["role"], seconds=n / SR)
        for key in occupied:
            a = samples(row.get(key, row.get("start")))
            if a + n > frames:
                raise ValueError(f"{name} extends beyond the shared audio window.")
            if any(a < end and start < a + n for start, end in occupied[key]):
                source = "reference" if key == "start" else "take"
                raise ValueError(f"{name} overlaps another passage in the {source}.")
            occupied[key].append((a, a + n))
            item[key] = a / SR
        result.append(item)
    if len({item["role"] for item in result}) < 2:
        raise ValueError("Use at least one fit passage and one held passage.")
    return result


@dataclass
class _Note:
    time: float
    duration: float
    pitch: float  # onset in fractional MIDI semitones
    bend: float | None  # largest signed excursion from the onset
    quality: float
    profile: np.ndarray
    attack: float | None
    sustain: float | None


def _picks(x):
    # A short RMS window alone can find a "pick" on every cycle of a bass
    # note. Require supporting energy growth over several cycles or a bright edge.
    picks = []
    for event in transients(x)[1]:
        i = round(event["time"] * SR) - round(0.004 * SR)
        before = x[max(0, i - 1248) : i - 96]
        after = x[i : i + 1152]
        if (
            len(before) < 480
            or rms(after) > 1.32 * rms(before)
            or rms(np.diff(after)) > 1.65 * rms(np.diff(before))
        ):
            picks.append(i / SR)
    return np.asarray(picks)


def _profile(x, times, hz):
    """Relative partial levels on sustained frames, following the measured F0."""
    idx = np.linspace(0.23, 0.70, 4) * (len(times) - 1)
    idx = np.rint(idx).astype(int)
    centers = np.rint(times[idx] * SR).astype(int)
    frames = x[centers[:, None] + np.arange(-1344, 1344)]
    power = abs(fft.rfft(frames * np.hanning(2688), n=4096)) ** 2
    bins = hz[idx, None] * np.arange(1, 9) * (4096 / SR)
    k = np.rint(bins).astype(int)[:, :, None] + np.arange(-2, 3)
    partials = np.sqrt(power[np.arange(len(idx))[:, None, None], k].sum(axis=-1))
    levels = db(partials / np.maximum(1e-10, rms(partials)[:, None]))
    return np.maximum(np.median(levels, axis=0), -36)


def _supported(x, times, pitch):
    """Reject the apparent midpoint of two sustained, closely spaced pitches."""
    if len(times) < 11 or np.ptp(pitch) > 0.45:
        return True
    start = round(times[0] * SR)
    stop = min(round(times[-1] * SR), start + 12000)
    f0 = 440 * 2 ** ((np.median(pitch) - 69) / 12)
    spectrum = abs(fft.rfft(x[start:stop] * np.hanning(stop - start), n=16384))
    k = round(f0 * 16384 / SR)
    nearby = spectrum[round(0.75 * k) : round(1.3 * k) + 1]
    return spectrum[k] > 0.44 * nearby.max()


def _legato(times, pitch):
    """Detect rapid steps between plateaus blurred by the 70 ms analysis window."""
    if len(pitch) < 11:
        return []
    w = np.lib.stride_tricks.sliding_window_view(pitch, 11)
    delta = w[:, 9] - w[:, 1]
    valid = (
        (times[10:] - times[:-10] < 0.17)
        & (abs(delta) > 0.76)
        & (np.ptp(w[:, :3], axis=1) < 0.17)
        & (np.ptp(w[:, -3:], axis=1) < 0.17)
        & (abs(w[:, 7] - w[:, 3]) > 0.78 * abs(delta))
    )
    center = abs(w[:, 5] - (w[:, 9] + w[:, 1]) / 2)
    best = ndimage.minimum_filter1d(np.where(valid, center, np.inf), size=7)
    return times[5:-5][valid & (center == best)]


def _extract(x, low):
    x = mono(x)
    if len(x) < SR * 0.3 or not np.isfinite(x).all() or x.std() < 1e-6:
        return []
    x = x / np.max(abs(x))
    frames = np.asarray(track(x, low))
    if not len(frames):
        return []
    # Perfect fifths can exhibit a very strong *subharmonic* periodicity.
    # Require evidence of the claimed fundamental as well as periodicity.
    good = (frames[:, 2] >= 0.74) & (frames[:, 3] < 3.0)
    active = rms(x[: len(x) // 720 * 720].reshape(-1, 720))
    if good.sum() < 0.42 * np.sum(active > active.max() * 0.025):
        return []
    times, hz, confidence, _ = frames[good].T
    pitch = ndimage.median_filter(69 + 12 * np.log2(hz / 440), 3, mode="nearest")
    picks = _picks(x)
    # A pitch discontinuity can be a hammer-on. Keep smooth slides and bends
    # in the same event. Avoid placing a second cut on the far side of a pick.
    changes = (np.diff(times) > 0.075) | (abs(np.diff(pitch)) > 0.86)
    boundaries = [(t, True) for t in picks]
    for i in np.r_[0, 1 + np.flatnonzero(changes)]:
        left = times[i - 1] if i else 0
        right = times[i]
        if not np.any((picks >= left - 0.075) & (picks <= right + 0.065)):
            boundaries.append((max(right - 0.035, (left + right) / 2 if i else 0), False))
    known = np.asarray([t for t, _ in boundaries])
    for t in _legato(times, pitch):
        if not np.any(abs(known - t) < 0.085):
            boundaries.append((t, False))
    boundaries.sort()
    notes = []
    supported = 0
    for j, (onset, picked) in enumerate(boundaries):
        end = boundaries[j + 1][0] if j + 1 < len(boundaries) else len(x) / SR
        # Exclude windows straddling a transition, where pitch is ambiguous.
        start, stop = np.searchsorted(times, (onset + 0.028, end - 0.035))
        if stop - start < 4:
            continue
        curve = pitch[start:stop]
        if not _supported(x, times[start:stop], curve):
            continue
        supported += stop - start
        head = float(np.median(curve[:3]))
        duration = min(times[stop - 1] + 0.015, end) - onset
        bend = None
        if stop - start >= 7:
            bend = max(np.percentile(curve, (10, 90)) - head, key=abs)
        attack = sustain = None
        if picked and duration >= 0.105:
            i = round(onset * SR)
            body = db(rms(x[i + 1920 : i + 5040]))
            edge = db(rms(x[i : i + 1248]))
            if min(edge, body) > -58:
                attack = edge - body
            if duration >= 0.290 and body > -58:
                tail = db(rms(x[i + 9600 : i + 13920]))
                if tail > -58:
                    sustain = tail - body
        notes.append(
            _Note(
                onset,
                duration,
                head,
                bend,
                float(np.median(confidence[start:stop])),
                _profile(x, times[start:stop], hz[start:stop]),
                attack,
                sustain,
            )
        )
    # Do not let a handful of survivors imply strong coverage of a chordal clip.
    return notes if supported >= 0.4 * len(times) else []


def _path(rewards):
    """Maximum-weight monotone one-to-one pairing with skips on either side."""
    m, n = rewards.shape
    score = np.zeros((m + 1, n + 1))
    for i in range(m):
        # Prefix maxima also implement all horizontal skip transitions.
        best = np.maximum(score[i, 1:], score[i, :-1] + rewards[i])
        score[i + 1, 1:] = np.maximum.accumulate(best)
    pairs = []
    while m and n:
        if score[m, n] == score[m - 1, n]:
            m -= 1
        elif score[m, n] == score[m, n - 1]:
            n -= 1
        else:
            m -= 1
            n -= 1
            pairs.append((m, n))
    return pairs[::-1]


def _trend(pairs, a, b):
    """Robust affine timing estimate. Bound the median-slope calculation."""
    i, j = np.asarray(pairs).T
    x, y = a[i], b[j]
    ids = np.linspace(0, len(x) - 1, min(len(x), 64), dtype=int)
    p, q = ids[np.array(np.triu_indices(len(ids), 1))]
    scale = np.median((y[q] - y[p]) / (x[q] - x[p]))
    return scale, np.median(y - scale * x)


def _predicted(pairs, a, b, scale, offset):
    """Follow smooth rubato without letting a single bad anchor move the path."""
    expected = scale * a + offset
    if len(pairs) < 7:
        return expected
    i, j = np.asarray(pairs).T
    lag = b[j] - expected[i]
    local = ndimage.median_filter(lag, size=3, mode="reflect")
    # Keep part of the global prior to resolve adjacent repeated notes.
    return expected + 0.85 * np.interp(a, a[i], local)


def _name(pitch):
    i = round(pitch)
    return "C C# D D# E F F# G G# A A# B".split()[i % 12] + str(i // 12 - 1)


def _delta(a, b, scale=1):
    return None if a is None or b is None else rnd((b - a) * scale)


def aligned(reference_audio, take_audio, low=69):
    """Match notes using pitch, bends and timing only. Confidence is heuristic.

    Positive deltas mean take minus reference. Lag is extrapolated to time
    zero. Timing error removes constant offset and linear tempo drift. Timbre
    is the unsigned RMS distance between normalized harmonic profiles in dB.
    """
    if not 45 <= low <= 350:
        raise ValueError("Choose a pitch floor between 45 and 350 Hz.")
    ref, take = _extract(reference_audio, low), _extract(take_audio, low)
    summary = dict(
        reliable=False,
        confidence=0.0,
        reference_notes=len(ref),
        take_notes=len(take),
        matched=0,
        coverage=0.0,
        lag_ms=None,
        drift_ms_per_s=None,
        timing_mae_ms=None,
        pitch_mae_cents=None,
        bend_mae_cents=None,
        timbre_mae_db=None,
        attack_mae_db=None,
        sustain_mae_db=None,
        rows=[],
    )
    if min(len(ref), len(take)) < 3:
        return dict(summary, reason="Need at least three clear single notes on each side.")

    def features(notes):
        return np.array([(n.time, n.pitch, n.bend or 0, n.duration) for n in notes]).T

    a, pa, ba, da = features(ref)
    b, pb, bb, dbs = features(take)
    if min(np.ptp(pa), np.ptp(pb)) < 0.7:
        return dict(summary, reason="Repeated pitch makes note identity ambiguous.")
    # Only the path rewards need quadratic storage. Keep the timing trend and
    # final measurements in double precision even for long, dense passages.
    reward = np.asarray(1 - 1.15 * abs(pa[:, None] - pb), dtype=np.float32)
    reward -= np.minimum(abs(ba[:, None] - bb) * 0.15, 0.27)
    reward -= np.minimum(abs(np.log(da[:, None] / dbs)) * 0.13, 0.18)
    ra, rb = (a - a[0]) / np.ptp(a), (b - b[0]) / np.ptp(b)
    pairs = _path(reward - np.minimum(1.7 * abs(ra[:, None] - rb), 0.45))
    weak = "Too few consistent pitch and timing matches for a reliable comparison."
    if len(pairs) < 3:
        return dict(summary, reason=weak)
    scale, offset = _trend(pairs, a, b)
    tolerance = float(np.clip(np.median(np.diff(b)) * 0.52, 0.095, 0.32))
    expected = _predicted(pairs, a, b, scale, offset)
    reward -= ((expected[:, None] - b) / tolerance) ** 2
    pairs = _path(reward)
    coverage = 2 * len(pairs) / (len(ref) + len(take))
    if len(pairs) < 3 or coverage < 0.56:
        return dict(summary, reason=weak)
    scale, offset = _trend(pairs, a, b)
    ii, jj = np.asarray(pairs).T
    if not 0.65 <= scale <= 1.55 or min(np.ptp(pa[ii]), np.ptp(pb[jj])) < 0.7:
        return dict(summary, reason=weak)
    rows = []
    for i, j in pairs:
        x, y = ref[i], take[j]
        error = y.time - (scale * x.time + offset)
        local_error = y.time - expected[i]
        bend_error = abs(x.bend - y.bend) if x.bend is not None and y.bend is not None else 0
        quality = min(x.quality, y.quality) * math.exp(
            -abs(x.pitch - y.pitch)
            - (0.55 * abs(local_error) + 0.25 * abs(error)) / tolerance
            - min(0.25, 0.1 * bend_error)
        )
        rows.append(
            dict(
                reference_s=rnd(x.time),
                take_s=rnd(y.time),
                note=_name(x.pitch),
                take_note=_name(y.pitch),
                lag_ms=rnd(1000 * (y.time - x.time)),
                residual_ms=rnd(1000 * error),
                confidence=rnd(quality),
                pitch_delta_cents=_delta(x.pitch, y.pitch, 100),
                bend_delta_cents=_delta(x.bend, y.bend, 100),
                timbre_db=rnd(rms(x.profile - y.profile)),
                attack_delta_db=_delta(x.attack, y.attack),
                sustain_delta_db=_delta(x.sustain, y.sustain),
            )
        )
    confidence = np.mean([r["confidence"] for r in rows]) * math.sqrt(coverage)
    if confidence < 0.52:
        return dict(summary, reason=weak)

    def mae(key):
        v = [abs(r[key]) for r in rows if r[key] is not None]
        return rnd(np.mean(v)) if v else None

    summary.update(
        reliable=True,
        reason=None,
        matched=len(rows),
        coverage=rnd(coverage),
        confidence=rnd(confidence),
        lag_ms=rnd(1000 * offset),
        drift_ms_per_s=rnd(1000 * (scale - 1)),
        timing_mae_ms=mae("residual_ms"),
        pitch_mae_cents=mae("pitch_delta_cents"),
        bend_mae_cents=mae("bend_delta_cents"),
        timbre_mae_db=mae("timbre_db"),
        attack_mae_db=mae("attack_delta_db"),
        sustain_mae_db=mae("sustain_delta_db"),
        rows=rows,
    )
    return summary
