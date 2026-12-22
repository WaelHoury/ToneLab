"""Local reference preparation. The masks use spatial and harmonic cues only.

All audio is at 48 kHz. A panned part may be a vocal, bass or another guitar.
Always audition the source as well as the result before using it as a target.
"""

import re
from urllib.parse import parse_qs, urlsplit

import numpy as np
from scipy import fft, ndimage, signal

from config import SR
from dsp import rnd, track


def _seconds(value):
    if re.fullmatch(r"[0-9]{1,6}(?:\.[0-9]{1,3})?", value):
        seconds = float(value)
    elif re.fullmatch(r"(?:[0-9]{1,4}:){1,2}[0-9]{1,2}", value):
        fields = [int(x) for x in value.split(":")]
        if max(fields[1:]) >= 60:
            raise ValueError("Invalid minutes or seconds in the link.")
        seconds = sum(t * 60**i for i, t in enumerate(reversed(fields)))
    else:
        match = re.fullmatch(
            r"(?:([0-9]{1,3})h)?(?:([0-9]{1,5})m)?(?:([0-9]{1,6}(?:\.[0-9]{1,3})?)s)?",
            value,
        )
        if not value or not match:
            raise ValueError("Invalid YouTube timestamp.")
        h, m, s = match.groups("0")
        seconds = int(h) * 3600 + int(m) * 60 + float(s)
    if seconds > 86400:
        raise ValueError("Choose a start within 24 hours.")
    return seconds


def metadata(url):
    """Keep only an exact video ID and optional timestamp. Never resolve a URL."""
    invalid = "Enter a YouTube video link. Audio must come from a local recording."
    if not isinstance(url, str) or len(url) > 4096:
        raise ValueError(invalid)
    url = url.strip()
    if not url or re.search(r"[\s\x00-\x1f\\]", url):
        raise ValueError(invalid)
    link = urlsplit(url if "://" in url else "https://" + url)
    if link.scheme not in ("https", "http"):
        raise ValueError(invalid)
    host = link.netloc.lower()
    query = parse_qs(link.query, keep_blank_values=True, max_num_fields=100)
    fragment = parse_qs(link.fragment, keep_blank_values=True, max_num_fields=100)
    path = link.path.removesuffix("/")
    if host in ("youtu.be", "www.youtu.be"):
        key = path.removeprefix("/")
    elif host in ("www.youtube-nocookie.com", "youtube-nocookie.com") and path.startswith(
        "/embed/"
    ):
        key = path.removeprefix("/embed/")
    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        if path == "/watch":
            options = query.pop("v", [])
            key = options[0] if len(options) == 1 else ""
        else:
            key = re.sub(r"^/(?:embed|shorts|live)/", "", path)
    else:
        raise ValueError(invalid)
    if "v" in query or not re.fullmatch("[a-zA-Z0-9_-]{11}", key):
        raise ValueError(invalid)
    times = {
        _seconds(t)
        for source in (query, fragment)
        for field in ("t", "start", "time_continue")
        for t in source.get(field, [])
    }
    if len(times) > 1:
        raise ValueError("The link contains conflicting timestamps.")
    start = times.pop() if times else None
    clean = "https://www.youtube.com/watch?v=" + key
    if start is not None:
        clean += "&t=" + f"{start:.3f}".rstrip("0").rstrip(".") + "s"
    return dict(video_id=key, start_s=start, url=clean)


def _gestures(points):
    """Require a continuous, high-confidence trajectory before naming motion."""
    keep = points[(points[:, 2] >= 0.8) & (points[:, 3] > -35)]
    if len(keep) < 10:
        return []
    st = 12 * np.log2(keep[:, 1] / 440)
    cuts = (np.diff(keep[:, 0]) > 0.02) | (abs(np.diff(st)) > 0.5)
    moves = set()
    for section in np.split(st, np.flatnonzero(cuts) + 1):
        if len(section) < 10:
            continue
        curve = ndimage.median_filter(section, size=3, mode="nearest")
        # A smooth excursion over 135 ms could be either a slide or a bend.
        motion = abs(curve[9:] - curve[:-9])
        distance = np.convolve(abs(np.diff(curve)), np.ones(9), "valid")
        if np.any((motion > 0.8) & (motion > 0.85 * distance)):
            moves.add("Bend or slide candidate")
        if len(curve) < 40:
            continue
        wave = signal.detrend(curve)
        freq, power = signal.periodogram(wave, 1 / 0.015, nfft=max(256, len(curve)))
        rate = freq[np.argmax(power)]
        if 3.5 <= rate <= 9 and rate * 0.015 * len(curve) >= 3:
            band = abs(freq - rate) < max(0.7, 45 / len(curve))
            if 0.05 < wave.std() < 0.55 and power[band].sum() > 0.58 * power.sum():
                moves.add(f"Vibrato candidate near {rate:.1f} Hz")
    return sorted(moves)[:3]


def _interference(frames, index, pitch):
    """Check for strong partials inconsistent with the tracked pitch.

    Sample one window every 60 ms. A second resolved peak is more suggestive
    of another pitched part than an increase in the broadband noise floor.
    """
    freq = fft.rfftfreq(4096, 1 / SR)[:430]
    win = np.hanning(frames.shape[1]).astype("float32")
    conflict = []
    for i in range(0, len(index), 512):
        subset = slice(i, i + 512, 4)
        p = pitch[subset, None]
        z = fft.rfft(frames[index[subset]] * win, n=4096)[:, : len(freq)]
        power = abs(z) ** 2
        closest = np.maximum(1, np.rint(freq / p)) * p
        outside = abs(freq - closest) > np.minimum(0.39 * p, 23 + 0.012 * freq)
        peaks = (ndimage.maximum_filter1d(power, 5) == power) & outside
        conflict.extend((power * peaks).max(1) > 0.1 * power.sum(1))
    return rnd(np.mean(conflict)) if len(conflict) >= 5 else None


def _level(x):
    """Channel standard deviation without a passage-length float64 temporary."""
    square = np.einsum("i,i->", x, x, dtype=np.float64) / len(x)
    return np.sqrt(max(0, square - x.mean(dtype=np.float64) ** 2))


def _view(x, channel, low, details=False):
    """Rank evidence for a single pitched line with audible upper partials."""
    # Match the existing 70 ms tracker frames and its 15 ms stride.
    frames = np.lib.stride_tricks.sliding_window_view(x, 3360)[::720]
    env = np.einsum("ij,ij->i", frames, frames)
    active = env > max(1e-14, float(env.max()) * 0.00025)
    points = np.asarray(track(x, low), dtype=float).reshape(-1, 4)
    index = np.rint((points[:, 0] - 0.035) / 0.015).astype(int)
    # Resampling rounds up. The last tracker window can extend one to three
    # samples beyond the full-rate signal, so only inspect complete frames.
    valid = (index < len(active)) & active[index.clip(max=len(active) - 1)]
    points, index = points[valid], index[valid]
    # track() reports upper partial RMS relative to the fundamental in dB.
    # A sine may have stable pitch but provides little guitar timbre evidence.
    rich = (points[:, 2] > 0.73) & (points[:, 3] > -34)
    count = max(1, int(active.sum()))
    pitched = min(1, len(points) / count)
    harmonics = min(1, int(rich.sum()) / count)
    conflicts = _interference(frames, index, points[:, 1])
    # Two notes a fifth apart can fit one lower, absent fundamental. An amp
    # or EQ can weaken the fundamental too, so treat this cue as ambiguous.
    weak = rnd(np.mean(points[:, 3] > 12)) if len(points) >= 10 else None
    ambiguity = max(conflicts or 0, weak or 0)
    score = (0.35 * pitched + 0.65 * harmonics) * (1 - 0.5 * ambiguity)
    row = dict(
        channel=channel,
        score=rnd(score),
        pitched_fraction=rnd(pitched),
        harmonic_fraction=rnd(harmonics),
        conflicting_peak_fraction=conflicts,
        weak_fundamental_fraction=weak,
        level_db=rnd(20 * np.log10(max(1e-8, _level(x)))),
    )
    info = {k: row[k] for k in row if k not in ("channel", "score")}
    if details:
        layers = ambiguity > 0.23
        if count < 10 or pitched < 0.04:
            risk = "unknown"
        elif pitched < 0.4 or (conflicts or 0) > 0.23:
            risk = "likely"
        elif pitched < 0.8 or harmonics < 0.69 or ambiguity > 0.08:
            risk = "possible"
        else:
            risk = "low"
        info.update(
            contamination=risk,
            layering="possible" if layers else "unclear",
            technique=_gestures(points) if harmonics > 0.22 and not layers else [],
            active_s=rnd(count * 0.015),
        )
    return row, info, dict(zip(index[rich], points[rich, 1], strict=True))


def _survey(x, low):
    left, right = x.T
    center = (left + right) * 0.5
    side = (left - right) * 0.5
    levels = [_level(v) for v in (left, right, center, side)]
    louder = max(levels[:2])
    if louder < 1e-6:
        raise ValueError("Silent section. Change the range or channel.")
    # Keep a one-sided or anti-phase recording measurable.
    mix = center
    if levels[2] < 0.22 * louder or min(levels[:2]) < 0.001 * louder:
        mix = left if levels[0] >= levels[1] else right
    base, info, mixed_track = _view(mix, "mix", low, True)
    info["level_db"] = rnd(10 * np.log10(np.mean(np.square(levels[:2]))))
    rows = [base]
    tracks = {}
    if levels[3] > 0.001 * louder:
        for name, view, level in zip(
            ("left", "right", "center", "side"), (left, right, center, side), levels, strict=True
        ):
            if level < 0.001 * louder:
                continue
            if view is mix:
                row, pitch = dict(base, channel=name), mixed_track
            else:
                row, _, pitch = _view(view, name, low)
            rows.append(row)
            tracks[name] = pitch
    a, b = tracks.get("left", {}), tracks.get("right", {})
    overlap = a.keys() & b.keys()
    # Different simultaneous notes provide evidence beyond channel width alone.
    offsets = [abs(12 * np.log2(a[i] / b[i])) for i in overlap]
    distinct = sum(d > 0.8 and abs(d - 12) > 0.6 for d in offsets)
    if min(levels[:2]) > 0.08 * louder and distinct >= max(10, len(overlap) * 0.18):
        info["layering"] = "possible"
        info["contamination"] = "likely"
        info["technique"] = []
    return sorted(rows, key=lambda row: -row["score"]), info


_N = 4096
_HOP = _N // 4
_WINDOW = signal.windows.hann(_N, sym=False).astype("float32")


def _pan_map(x, low):
    """Histogram of aligned, locally prominent stereo peaks in the guitar band."""
    bins = np.linspace(-1, 1, 41)
    hist = np.zeros(len(bins))
    energy = np.zeros(len(bins))
    frames = np.lib.stride_tricks.sliding_window_view(x, _N, axis=0)[:: 3 * _HOP]
    band = slice(round(low * _N / SR), round(4200 * _N / SR))
    for start in range(0, len(frames), 256):
        z = fft.rfft(frames[start : start + 256] * _WINDOW)[:, :, band]
        left, right = z[:, 0], z[:, 1]
        a, b = abs(left), abs(right)
        mag = a + b
        # Correlated partials survive the sum. Suppress diffuse noise and
        # opposite-polarity pairs, including off-center stereo ambience.
        coherent = abs(left + right) > 0.965 * mag
        floor = ndimage.uniform_filter1d(mag, 17)
        peaks = (mag == ndimage.maximum_filter1d(mag, 5)) & (mag > 2.4 * floor) & coherent
        pan = (b - a) / (mag + 1e-12)
        ix = np.rint(20 + 20 * pan).astype(int)
        hist += np.bincount(ix[peaks], mag[peaks], minlength=41)
        energy += np.bincount(ix.ravel(), (a * a + b * b).ravel(), minlength=41)
    hist /= max(hist.sum(), 1e-12)
    energy /= max(energy.sum(), 1e-12)
    smooth = ndimage.gaussian_filter1d(hist, 1)
    candidates = []
    for k in np.flatnonzero(ndimage.maximum_filter1d(smooth, 7) == smooth):
        group = abs(bins - bins[k]) <= 0.12
        weight = hist[group].sum()
        if weight < 0.12 or max(hist[~group].sum(), energy[~group].sum()) < 0.04:
            continue
        position = rnd(np.average(bins[group], weights=hist[group]))
        if all(abs(position - item["pan"]) > 0.17 for item in candidates):
            candidates.append(dict(pan=position, share=rnd(weight)))
    candidates.sort(key=lambda c: -c["share"])
    return bins, hist, energy, candidates


def _mask(spectra, pan, harmonic):
    left, right = spectra[:, 0], spectra[:, 1]
    power = abs(left) ** 2 + abs(right) ** 2
    mask = 1.0
    if pan is not None:
        # Orthogonal projection error for a source with amplitude gains
        # (1-pan, 1+pan). Complex residuals retain phase information.
        rejected = abs((1 + pan) * left - (1 - pan) * right) ** 2 / (2 + 2 * pan**2)
        ratio = rejected / (power + 1e-13)
        mask = 0.025 + 0.975 / (1 + (ratio / 0.035) ** 2)
    if harmonic:
        mag = np.sqrt(power)
        # Horizontal median sees sustained ridges. Estimate the percussive
        # bed from nearby bins excluding the peak's own Hann main lobe.
        sustained = ndimage.median_filter(mag, size=(7, 1))
        bed = (17 * ndimage.uniform_filter1d(mag, 17) - 5 * ndimage.uniform_filter1d(mag, 5)) / 12
        h, p = sustained**2, np.maximum(0, bed) ** 2
        mask = mask * (0.06 + 0.94 * h / (h + 1.6 * p + 1e-13))
    return ndimage.gaussian_filter(mask, (0.55, 0.65))


def _filter(x, pan, harmonic):
    """Bounded-memory overlap-add, with shared context across block boundaries."""
    result = np.zeros(x.shape, dtype=np.float32)
    total = (len(x) - 1) // _HOP + 4
    context = 6  # median radius 3 + temporal Gaussian radius 2, with one spare
    for first in range(0, total, 128):
        count = min(128, total - first)
        lo = (first - context - 3) * _HOP
        hi = (first + count + context) * _HOP
        block = np.pad(x[max(0, lo) : hi], ((max(0, -lo), max(0, hi - len(x))), (0, 0)))
        frames = np.lib.stride_tricks.sliding_window_view(block, _N, axis=0)[::_HOP]
        z = fft.rfft(frames * _WINDOW)
        mask = _mask(z, pan, harmonic)
        core = slice(context, context + count)
        # Four periodic Hann windows overlap with squared sum 3/2.
        out = fft.irfft(z[core] * mask[core, None]) * (_WINDOW * (2 / 3))
        for i, frame in enumerate(out):
            pos = (first + i - 3) * _HOP
            a, b = max(0, pos), min(len(x), pos + _N)
            result[a:b] += frame[:, a - pos : b - pos].T
    return result


def prepare(x, method="survey", pan=0, low=69):
    """Return stereo samples and a serializable comparison.

    Pan ranges from -1 (left) to +1 (right). Zero targets centered material.
    The confidence label refers to pitch evidence, never instrument identity.
    """
    if method not in ("survey", "focus", "harmonic", "combined"):
        raise ValueError("Choose survey, focus, harmonic or combined.")
    pan, low = float(pan), float(low)
    if not -1 <= pan <= 1 or not 45 <= low <= 350:
        raise ValueError("Choose pan between -1 and 1 and pitch floor between 45 and 350 Hz.")
    source = np.asarray(x)
    if source.ndim == 1:
        source = source[:, None]
    if source.ndim != 2 or source.shape[1] not in (1, 2) or source.dtype.kind not in "fiu":
        raise ValueError("Supply mono or stereo samples.")
    if len(source) < 0.48 * SR or len(source) > 180 * SR:
        raise ValueError("Choose 0.5–180 seconds of audio.")
    if not np.isfinite(source).all() or source.max() > 64 or source.min() < -64:
        raise ValueError("Invalid audio samples.")
    if source.shape[1] == 1:
        source = np.repeat(source, 2, axis=1)
    data = np.asarray(source, dtype=np.float32)
    views, original = _survey(data, low)
    bins, hist, energy, positions = _pan_map(data, low)
    if max(row["harmonic_fraction"] for row in views) < 0.05:
        positions = []
    suggestion = positions[0]["pan"] if positions else None
    focus = method in ("focus", "combined")
    harmonic = method in ("harmonic", "combined")
    support = hist[abs(bins - pan) <= 0.16].sum()
    away = abs(bins - pan) >= 0.26
    outside = max(hist[away].sum(), energy[away].sum())
    warnings = []
    if focus and (support < 0.055 or outside < 0.04):
        warnings.append("Too little independent energy at or away from this pan. Pan skipped.")
        focus = False
        if positions and support < 0.055:
            harmonic = False

    result, info, change = source, original.copy(), 0.0
    applied = False
    if focus or harmonic:
        candidate = _filter(data, pan if focus else None, harmonic)
        levels = [_level(v) for v in candidate.T]
        delta = 10 * np.log10(max(1e-16, np.mean(np.square(levels)))) - original["level_db"]
        if delta < -23 or max(levels) < 1e-6:
            warnings.append("The filter left too little audio for a reliable comparison.")
        else:
            _, check = _survey(candidate, low)
            if (
                check["active_s"] < 0.2
                or check["pitched_fraction"] < 0.12
                or check["harmonic_fraction"] < 0.05
            ):
                warnings.append("Too little sustained pitch with overtones after filtering.")
            elif delta > -0.15 or (
                not focus
                and delta > -0.9
                and check["harmonic_fraction"] <= original["harmonic_fraction"] + 0.04
            ):
                warnings.append("The proposed filter barely changes this passage.")
            else:
                result, info, change = candidate, check, rnd(delta)
                applied = True
                if check["harmonic_fraction"] + 0.08 < original["harmonic_fraction"]:
                    warnings.append("Fewer frames have clear overtones. Check for a lost lead.")
                if harmonic:
                    warnings.append("Percussion suppression may also soften pick attacks.")
    abstained = not applied and method != "survey"
    if abstained:
        warnings.append("Kept the original audio.")
    if original["layering"] == "possible":
        warnings.append("Check for overlapping parts, chord tones or a weak fundamental.")
    if info["harmonic_fraction"] < 0.22:
        warnings.append("Weak evidence for a single sustained line with overtones.")
    confidence = "low"
    if not abstained and info["harmonic_fraction"] >= 0.35 and info["active_s"] >= 0.5:
        confidence = "medium"
        if info["harmonic_fraction"] >= 0.75 and info["contamination"] == "low":
            confidence = "high"
    return result, dict(
        method=method,
        pan=pan,
        low=low,
        applied=applied,
        confidence=confidence,
        abstained=abstained,
        warnings=warnings,
        views=views,
        suggested_pan=suggestion,
        pan_candidates=positions,
        original=original,
        prepared=info,
        change_db=change,
        note=(
            "Fractions cover active frames. Harmonic frames have clear pitch and upper partials. "
            "Confidence rates that evidence only. A vocal or bass can rank first. "
            "Check the lead and pick attack against the original at matched loudness."
        ),
    )
