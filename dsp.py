"""Descriptive measurements, not an instrument identifier or a claim of studio accuracy."""

import numpy as np
from scipy import fft, ndimage, signal

from audioio import db, loudness, mono, wave_plot
from config import ANALYSIS_VERSION, SR

CENTERS = np.array(
    [
        80,
        100,
        125,
        160,
        200,
        250,
        315,
        400,
        500,
        630,
        800,
        1000,
        1250,
        1600,
        2000,
        2500,
        3150,
        4000,
        5000,
        6300,
        8000,
        10000,
    ],
    float,
)


def rnd(x):
    return round(float(x), 3)


def clamp(x, a, b):
    return float(np.clip(x, a, b))


def windows(x, sz, hop):
    return np.lib.stride_tricks.sliding_window_view(x, sz)[::hop]


def rms(x, axis=-1):
    return np.sqrt(np.mean(np.square(x), axis=axis) + 1e-16)


def med(x, default=0):
    return rnd(np.median(x)) if len(x) else default


def balance(y):
    # Welch average with 50% overlap, in blocks. One call on three minutes of stereo
    # would allocate hundreds of MB of FFTs.
    n = 4096
    y = np.asarray(y)
    if len(y) < n:
        f, s = signal.welch(y, SR, nperseg=n, noverlap=n // 2, axis=0)
        s = s.astype("float64")
        s = s.mean(1) if s.ndim == 2 else s
    else:
        f = fft.rfftfreq(n, 1 / SR)
        window = signal.windows.hann(n, False).astype("float32")
        columns = [y] if y.ndim == 1 else [y[:, k] for k in range(y.shape[1])]
        if len(columns) == 2 and np.array_equal(columns[0], columns[1]):
            columns = columns[:1]
        s = np.zeros(len(f))
        for column in columns:
            frames = windows(np.ascontiguousarray(column, dtype="float32"), n, n // 2)
            for i in range(0, len(frames), 64):
                block = frames[i : i + 64]
                z = fft.rfft((block - block.mean(1, keepdims=True)) * window, axis=1)
                s += np.sum(z.real**2 + z.imag**2, axis=0, dtype="float64")
        s *= 2 / (len(columns) * len(frames) * SR * float(np.sum(window**2)))
    v = 10 * np.log10(
        np.array([np.sum(s[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))]) for c in CENTERS])
        + max(s.max() * 1e-12, 1.0e-40)
    )
    v = ndimage.gaussian_filter1d(v, 0.77)
    return np.maximum(v - v[5:17].mean(), -55)


def transients(m):
    # 2 ms envelope followed by separate attack (0-26ms), body (40-105ms) and tail windows.
    peak = float(np.max(abs(m)))
    if peak < 1e-8:
        raise ValueError("No active signal in this region.")
    m = m / peak
    level = db(peak)
    n = len(m) // 96
    env = db(rms(m[: 96 * n].reshape(-1, 96)))
    hf = signal.sosfilt(signal.butter(2, 2300, fs=SR, btype="high", output="sos"), m[: 96 * n])
    h = db(rms(hf.reshape(-1, 96)))
    a = ndimage.gaussian_filter1d(env, 1.3)
    b = ndimage.gaussian_filter1d(h, 1.0)
    delta = np.maximum(0, a - np.roll(a, 5)) + 0.46 * np.maximum(0, b - np.roll(b, 5))
    delta[:5] = 0
    peaks = signal.find_peaks(delta, distance=36, prominence=4.5, height=5.5)[0]
    gate = np.percentile(a, 97) - 36
    peaks = [i for i in peaks if i + 54 < n and a[i] > gate]
    events = []
    for i, j in zip(peaks, peaks[1:] + [n] if peaks else [], strict=True):
        if j - i < 54:
            continue
        atk = np.max(env[i : i + 13])
        body = np.median(env[i + 20 : i + 52])
        if body < np.max(a) - 46:
            continue
        tail = np.median(env[i + 100 : i + 145]) - body if j - i >= 145 else None
        events.append(
            dict(
                time=rnd(i * 0.002),
                attack_db=rnd(atk - body),
                body_db=rnd(body + level),
                edge_db=rnd(np.max(h[i : i + 13]) - atk),
                tail_db=rnd(tail) if tail is not None else None,
            )
        )
    active = env[env > np.percentile(env, 95) - 36]
    if not len(active):
        raise ValueError("No active signal in this region.")
    return dict(
        picks=len(events),
        attack_db=med([e["attack_db"] for e in events], None),
        edge_db=med([e["edge_db"] for e in events], None),
        tail_db=med([e["tail_db"] for e in events if e["tail_db"] is not None], None),
        spread_db=rnd(np.ptp(np.percentile(active, [10, 90]))),
    ), events


def track(m, low=69):
    """Normalized autocorrelation for single notes, with sub-frame lag interpolation."""
    if not 45 <= low <= 350:
        raise ValueError("Choose a pitch floor between 45 and 350 Hz.")
    peak = float(np.max(abs(m)))
    if peak < 1e-8:
        return []
    x = signal.resample_poly(m / peak, 1, 4)
    max_lag = int(np.ceil(24000 / low)) + 1
    w = windows(x, 840, 180)
    notes = []
    for j in range(0, len(w), 600):
        v = w[j : j + 600]
        v = v - v.mean(1, keepdims=True)
        # Half-sample lag resolution avoids an octave jump on high bends
        # when the fundamental lands halfway between two sample delays.
        power = abs(fft.rfft(v, n=1728)) ** 2
        power[:, -1] *= 0.5
        a = 2 * fft.irfft(power, n=3456)[:, : max_lag + 1]
        sq = np.pad(np.cumsum(v * v, axis=1), ((0, 0), (1, 0)))
        end = (max_lag + 1) // 2
        energy = sq[:, 840 : 839 - end : -1] + sq[:, -1:] - sq[:, : end + 1]
        denom = np.empty_like(a)
        denom[:, ::2] = energy[:, : max_lag // 2 + 1]
        denom[:, 1::2] = 0.5 * (energy[:, :-1] + energy[:, 1:])
        ac = 2 * a / (denom + 1e-10)
        mask = (ac[:, 1:-1] >= ac[:, :-2]) & (ac[:, 1:-1] > ac[:, 2:])
        mask[:, :11] = False
        # A true high note may sit between lag bins. Compare interpolated
        # peak heights so a better-aligned octave does not win by rounding.
        center = ac[:, 1:-1]
        curve = np.maximum(2 * center - ac[:, :-2] - ac[:, 2:], 1e-9)
        offset = np.clip(0.5 * (ac[:, 2:] - ac[:, :-2]) / curve, -0.5, 0.5)
        valid = np.where(mask, center + 0.5 * curve * offset**2, -1)
        l = 1 + np.argmax(valid >= np.maximum(0.63, valid.max(1) * 0.88)[:, None], axis=1)
        i = np.arange(len(v))
        y0, y1, y2 = [ac[i, l + off] for off in (-1, 0, 1)]
        lag = l + np.clip(0.5 * (y0 - y2) / np.minimum(-1e-8, y0 - 2 * y1 + y2), -0.5, 0.5)
        pitch = 24000 / lag
        ft = abs(fft.rfft(v * np.hanning(v.shape[1]), n=2048))
        # Refine high notes from a resolved partial. Reject unrelated peaks,
        # for instance the louder note of a double stop.
        for harmonic in (1, 2, 3):
            eligible = (l > 1) & (pitch >= 740) & (pitch * harmonic < 5600)
            ids = np.flatnonzero(eligible)
            if not len(ids):
                continue
            predicted = pitch[ids] * harmonic * 2048 / 12000
            k = np.rint(predicted).astype(int)
            band = k[:, None] + np.arange(-6, 7)
            idx = k - 6 + ft[ids[:, None], band].argmax(axis=1)
            v0, v1, v2 = [np.log(ft[ids, idx + off] + 1e-12) for off in (-1, 0, 1)]
            refined = idx + np.clip(
                0.5 * (v0 - v2) / np.minimum(v0 - 2 * v1 + v2, -1e-9), -0.5, 0.5
            )
            strong = (ft[ids, idx] > 0.36 * np.max(ft[ids], axis=1)) & (
                abs(refined - predicted) < 0.023 * predicted
            )
            pitch[ids[strong]] = refined[strong] * 12000 / (2048 * harmonic)
        bins = np.rint(pitch[:, None] * np.arange(1, 9) * 2048 / 12000).astype(int)
        h = np.take_along_axis(ft, np.minimum(bins, 1024), 1) * (bins < 1024)
        hs = db(rms(h[:, 1:])) - db(h[:, 0])
        keep = (l > 1) & (pitch >= low - 0.02) & (pitch <= 1900) & (db(rms(v)) > -43)
        confidence = np.clip(valid[i, l - 1], 0, 1)
        notes.extend(
            np.round(
                np.column_stack(((i + j) * 0.015 + 0.035, pitch, confidence, np.clip(hs, -60, 18)))[
                    keep
                ],
                3,
            ).tolist()
        )
    return notes


def phrases(notes, events):
    # Segment with detected articulations. A pitch movement can also be a slide.
    if not notes:
        return []
    a = np.asarray(notes)
    times = np.array([e["time"] for e in events])
    groups = np.split(
        a,
        np.flatnonzero(
            (np.diff(a[:, 0]) > 0.065)
            | (abs(np.diff(12 * np.log2(a[:, 1]))) > 2.6)
            | (np.diff(np.searchsorted(times, a[:, 0])) > 0)
        )
        + 1,
    )
    result = []
    for g in groups:
        if len(g) < 5:
            continue
        st = 69 + 12 * np.log2(g[:, 1] / 440)
        shift = float(np.percentile(st, 90) - np.percentile(st, 10))
        hz = None
        if len(g) > 31 and shift > 0.14:
            freq, p = signal.periodogram(
                signal.detrend(st), fs=1 / np.median(np.diff(g[:, 0])), nfft=256
            )
            band = (freq >= 3.5) & (freq <= 9)
            if p[band].max() > 0.15 * p.sum():
                hz = rnd(freq[band][p[band].argmax()])
        midi = int(np.rint(np.median(st)))
        result.append(
            dict(
                second=rnd(g[0, 0]),
                length=rnd(g[-1, 0] - g[0, 0] + 0.015),
                note="C C# D D# E F F# G G# A A# B".split()[midi % 12] + str(midi // 12 - 1),
                movement_st=rnd(shift),
                bend_or_slide=bool(0.65 < shift < 5.5),
                vibrato_hz=hz,
            )
        )
    return result


def describe(x, detail=False, low=69):
    m = mono(x)
    if m.std() < 1e-6:
        raise ValueError("Silent section. Change the range or channel.")
    bands = balance(x)
    stats, events = transients(m)
    notes = track(m, low)
    stats.update(
        harmonics_db=med([r[3] for r in notes], None),
        pitched_fraction=rnd(len(notes) * 0.015 * SR / len(x)),
        warmth_db=rnd(np.mean(bands[4:9]) - np.mean(bands[11:15])),
        bite_db=rnd(np.mean(bands[14:18])),
        air_db=rnd(np.mean(bands[18:21])),
        peak_db=rnd(db(abs(x).max())),
        level_db=rnd(db(rms(m))),
        crest_db=rnd(db(abs(m).max()) - db(rms(m))),
        seconds=rnd(len(x) / SR),
    )
    d = dict(metrics=stats, spectrum=np.round(bands, 2).tolist(), analysis_version=ANALYSIS_VERSION)
    if detail:
        d.update(
            pitch=notes,
            events=events,
            notes=phrases(notes, events),
            wave=wave_plot(x),
            centers=CENTERS.tolist(),
            lufs=rnd(loudness(x)),
        )
    return d


def score(ref, test, focus="balanced"):
    # All parts are deviations in dB. Missing measurements are marked and penalized if only the test lacks them.
    diff = np.array(test["spectrum"]) - ref["spectrum"]
    diff -= np.median(diff[5:17])
    spectral = rnd(
        np.sqrt(
            np.average(
                np.minimum(abs(diff), 15) ** 2,
                weights=[0.1, 0.2, 0.3, 0.5, 0.75] + [1] * 14 + [0.68, 0.4, 0.15],
            )
        )
    )
    weights = _weights(focus)
    parts = {"spectrum": spectral}
    for key in list(weights)[1:]:
        if key == "harmonics_db" and ref.get("analysis_version", 1) != test.get(
            "analysis_version", 1
        ):
            continue
        a, b = ref["metrics"][key], test["metrics"][key]
        if a is not None:
            parts[key] = rnd(abs(a - b)) if b is not None else None
    return dict(error=combine(parts, focus), components=parts)


def combine(parts, focus="balanced", missing=10):
    """Weighted deviation in dB. missing=None leaves unmeasured parts out entirely."""
    weights = _weights(focus)
    use = {k: v for k, v in parts.items() if k in weights and (v is not None or missing)}
    cost = sum((min(v, 16) if v is not None else missing) * weights[k] for k, v in use.items())
    return rnd(cost / sum(weights[k] for k in use))


def _weights(focus):
    weights = {
        "spectrum": 0.5,
        "attack_db": 0.13,
        "tail_db": 0.09,
        "edge_db": 0.07,
        "spread_db": 0.08,
        "harmonics_db": 0.13,
    }
    if focus == "punch":
        weights.update(attack_db=0.38, edge_db=0.17, spread_db=0.14)
    if focus == "sustain":
        weights.update(tail_db=0.36, harmonics_db=0.23)
    return weights


def _echo_bands(spectra, lag):
    """Project the log-power comb onto a fixed lag in five separate frequency bands."""
    cache = {}
    rows = []
    for n, log_power in spectra:
        if n not in cache:
            # A real repeat contributes a cosine at the same lag across much of
            # the guitar spectrum. A sustained note may dominate just one octave.
            bounds = np.rint(np.linspace(300, 3600, 6) * n / 8000).astype(int)
            kernels = []
            for a, b in zip(bounds[:-1], bounds[1:], strict=True):
                taper = signal.windows.tukey(b - a, 0.35)
                wave = np.cos(2 * np.pi * lag * np.arange(a, b) / n)
                kernel = wave * taper / taper.sum()
                kernels.append((a, b, kernel - kernel.mean()))
            cache[n] = kernels
        rows.append([np.sum(log_power[a:b] * kernel) for a, b, kernel in cache[n]])
    return np.asarray(rows)


def echo_estimate(z):
    """Vote on log-spectral cepstrum peaks in independent windows.
    Require broadband, repeated, sharp positive peaks. Sustained notes alone are weak evidence.
    """
    count = min(16, len(z) // 16000)
    if count < 2:
        return None
    cepstra = []
    spectra = []
    for y in np.array_split(z, count):
        if rms(y) < 1e-5:
            continue
        n = fft.next_fast_len(2 * len(y))
        p = abs(fft.rfft(y * signal.windows.tukey(len(y), 0.1), n=n)) ** 2
        # A periodic pure tone can produce a high lag peak without a broadband echo.
        if np.mean(p > np.max(p) * 1e-5) < 0.065:
            continue
        log_power = np.log(p + np.max(p) * 1e-8 + 1e-14)
        c = fft.irfft(log_power, n=n)[:15200]
        cepstra.append(c)
        spectra.append((n, log_power))
    if len(cepstra) < 2:
        return None
    bank = np.array(cepstra)
    c = np.median(bank, axis=0)
    noise = np.median(abs(c[560:7200]))
    env = rms(windows(z, 80, 40))
    pulses = signal.find_peaks(env, distance=24, prominence=0.25 * np.percentile(env, 95))[0]
    intervals = np.diff(pulses) * 40
    loc = signal.find_peaks(c[:7268], height=max(0.024, 10 * noise), prominence=0.022, distance=70)[
        0
    ]
    for i in sorted(loc[(loc >= 400) & (loc <= 7200)], key=lambda k: -c[k]):
        # A repeated riff can make a sharper comb than its actual echo. Skip that
        # peak and its beat multiples, while still looking for a separate repeat.
        if len(intervals) >= 5:
            beats = np.rint(i / intervals)
            coincident = (
                (beats >= 1) & (beats <= 6) & (abs(i - beats * intervals) < max(80, i * 0.04))
            )
            # Individual pick peaks can move by tens of milliseconds within the
            # attack, so allow a wider margin at the single inter-onset interval.
            coincident |= abs(intervals - i) < max(160, i * 0.055)
            if np.mean(coincident) > 0.58:
                continue
        mask = np.r_[i - 66 : i - 4, i + 5 : i + 67]
        if c[i] < max(3 * np.percentile(abs(c[mask]), 90), 0.023):
            continue
        votes = bank[:, i] > np.maximum(0.016, 4 * np.median(abs(bank[:, mask]), axis=1))
        if votes.sum() < max(2, len(bank) * 0.8):
            continue
        # Ambiguous weak peaks at a single pitch are common on regular riffs.
        if c[i] < 0.075 and (
            np.std(bank[:, i]) > c[i] * 0.48 or votes.sum() < max(3, len(bank) * 0.9)
        ):
            continue
        bands = _echo_bands(spectra, i)
        support = np.median(bands, axis=0)
        count = int(np.sum(support > max(0.012, 0.35 * c[i])))
        positive = np.mean(bands > 0)
        if count < 4 or positive < 0.88 or np.mean(support[-2:]) < 0.3 * np.mean(support[:2]):
            continue
        strong = c[i] >= 0.08 and votes.sum() >= 3 and count == 5 and positive >= 0.92
        # Near 50 ms a dry chord's pitch comb can dominate. Require much
        # stronger, consistent support here than for longer delay times.
        if i < 560 and (not strong or c[i] < 0.16 or positive < 0.98):
            continue
        fb = None
        if 2 * i < len(c) - 2:
            # log(1 + a z^-d / (1 - b z^-d)) gives c2/c1 ~ b - a/2.
            second = c[2 * i]
            if second > max(0.01, 5 * noise):
                val = (second / c[i] + c[i] / 2) * 100
                if 0 < val < 85:
                    fb = rnd(val)
        return dict(
            ms=rnd(i / 8),
            strength=rnd(c[i]),
            feedback_hint_pct=fb,
            confidence="strong" if strong else "tentative",
            agreeing_windows=int(votes.sum()),
            windows=len(bank),
            agreeing_bands=count,
            bands=5,
        )
    return None


def effects(x):
    """Lag and decay hints. Reject ambiguous narrowband autocorrelation and weak tails."""
    m = mono(x)
    w = signal.resample_poly(m, 1, 6).astype("float64")
    z = signal.sosfilt(signal.butter(2, [280, 3650], fs=8000, btype="bandpass", output="sos"), w)
    delay = echo_estimate(z)
    env = db(rms(windows(m, 960, 480)))
    # Decay from an exposed ending only. The guitar's own sustain can dominate it.
    end = None
    top = np.max(env)
    idx = np.flatnonzero(env >= top - 12)
    if len(idx):
        tail = env[idx[-1] :]
        if len(tail) > 20:
            tail = ndimage.median_filter(tail, 5)
            t = np.arange(len(tail)) * 0.01
            good = (tail < top - 15) & (tail > max(top - 47, np.min(tail) + 3))
            if good.sum() >= 12 and np.ptp(tail[good]) >= 11:
                sl, inter = np.polyfit(t[good], tail[good], 1)
                r = np.corrcoef(t[good], tail[good])[0, 1]
                if sl < -7 and r < -0.93:
                    end = rnd(-60 / sl)
    width, cor, rate = None, None, None
    if x.ndim == 2 and x.shape[1] == 2 and min(x.std(0)) > 1e-7:
        side = (x[:, 0] - x[:, 1]) * 0.5
        width = rnd(np.clip(db(rms(side) / rms(x.mean(1))), -90, 45))
        cor = rnd(np.corrcoef(x.T)[0, 1])
        if len(x) > SR * 4 and width > -42:
            motion = db(rms(windows(side, 2400, 480))) - db(rms(windows(m, 2400, 480)))
            freq, powr = signal.periodogram(np.clip(motion, -60, 15), fs=100)
            b = (freq > 0.22) & (freq < 5)
            j = np.argmax(powr[b])
            if powr[b][j] > 0.27 * powr[b].sum() and motion.std() > 0.6:
                rate = rnd(freq[b][j])
    return dict(
        delay=delay,
        decay60_s=end,
        side_mid_db=width,
        stereo_correlation=cor,
        modulation_hz=rate,
        note="Echo, modulation and decay are clues. Doubling, playing and room sound can produce similar measurements.",
    )


def fit_curve(delta, strength=0.75, cab=False, tilt=0):
    """Smooth, bounded third-octave correction in dB from a measured difference."""
    delta = delta - np.median(delta[5:16])
    curve = ndimage.gaussian_filter1d(delta, 0.92) * strength
    curve += np.clip(np.log2(CENTERS / 1200), -2, 2) * tilt
    if cab:
        prior = np.interp(
            np.log2(CENTERS),
            np.log2([80, 130, 600, 1900, 3800, 6000, 10000]),
            [-6, 0, -1, 2, 2, -7, -24],
        )
        curve = np.clip(0.82 * curve + 0.18 * prior, prior - 9, prior + 9)
        curve[-1] = min(-16, curve[-1])
    else:
        curve = np.clip(curve, -8, 8)
    return curve


def minimum_ir(curve, cab=False):
    """Minimum-phase response of a 22-band curve at its stated gain."""
    n = 16384
    f = np.maximum(1, fft.rfftfreq(n, 1 / SR))
    ends = [-70, -35, -6, -37, -65, -85] if cab else [0, 0, 0, 0, 0, 0]
    mag = np.interp(
        np.log2(f),
        np.log2(np.r_[1, 32, 55, CENTERS, 13500, 20000, 24000]),
        np.r_[ends[:3], curve, ends[3:]],
    )
    c = fft.irfft(mag * np.log(10) / 20)
    c[1 : n // 2] *= 2
    c[n // 2 + 1 :] = 0
    h = fft.irfft(np.exp(fft.rfft(c)))[:2048]
    h[1024:] *= np.cos(np.linspace(0, np.pi / 2, 1024)) ** 2
    return h


def design_ir(ref, base, strength=0.75, cab=False, tilt=0):
    """Smooth bounded minimum-phase fit. No attempt to invert deep notches."""
    delta = np.array(ref["spectrum"]) - base["spectrum"]
    curve = fit_curve(delta, strength, cab, tilt)
    h = minimum_ir(curve, cab)
    h *= 0.65 / np.max(abs(h))
    h[np.abs(h) < 1.0e-9] = 0
    return h.astype(np.float32), np.round(curve, 2).tolist()


def convolve(x, h):
    """Filter audio with a mono or left/right impulse response. A stereo IR widens mono."""
    if h.ndim == 2 and x.ndim == 1:
        x = x[:, None]
    if h.ndim == 1 and x.ndim == 2:
        h = h[:, None]
    return signal.oaconvolve(x, h, axes=0)[: len(x)].astype(np.float32)


def matched_events(target, take):
    """Report a separate time-aligned check for comparable performances.
    Estimate constant latency using spectral flux. No stretching, no impact on search.
    """

    def onset(x):
        m = mono(x)
        x = signal.resample_poly(m, 1, 4).astype("float32")
        w = windows(x, 288, 48)
        spec = np.abs(fft.rfft(w * signal.windows.hann(288).astype("float32"), axis=-1))
        v = np.maximum(np.diff(np.sqrt(spec), axis=0), 0).sum(axis=1)
        return v - v.mean()

    # Limit diagnostic memory on long takes. This check is independent from the objective.
    n = min(len(target), len(take), SR * 45)
    if n < SR * 1.1:
        return None
    a, b = onset(target[:n]), onset(take[:n])
    cc = signal.correlate(b, a, mode="full", method="fft")
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    if scale < 1e-8:
        return None
    center = len(a) - 1
    v = cc[center - 75 : center + 76] / scale
    lag = int(np.argmax(v)) - 75
    if np.max(v) < 0.40:
        return None
    peaks = signal.find_peaks(a, prominence=max(1e-7, a.std() * 2), distance=28)[0]
    hits = []
    left, right = mono(target), mono(take)
    for k in peaks:
        # Positive lag means the candidate arrived later.
        s = int(k) * 192 + 288
        t = s + lag * 192
        if min(s, t) < 0 or max(s, t) + 5040 > n:
            continue

        def punch(x, i):
            y = x[i : i + 5040]
            return float(db(rms(y[:1248])) - db(rms(y[1920:])))

        hits.append(punch(right, t) - punch(left, s))
    return dict(
        lag_ms=lag * 4,
        agreement=rnd(v[lag + 75]),
        events=len(hits),
        attack_delta_db=med(hits, None) if len(hits) >= 3 else None,
        attack_mae_db=med(abs(np.array(hits)), None) if len(hits) >= 3 else None,
    )


def diagnostics(reference, x, details):
    measured = balance(x)
    dif = measured - np.array(details["spectrum"])
    dif -= np.median(dif[5:17])
    return dict(
        spectrum=np.round(measured, 2).tolist(),
        paired=matched_events(reference, x),
        band_delta_db={
            label: rnd(np.mean(dif[lo:hi]))
            for label, lo, hi in [
                ("body", 3, 8),
                ("mids", 8, 14),
                ("presence", 14, 18),
                ("top", 18, 21),
            ]
        },
    )
