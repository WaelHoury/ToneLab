"""Independent left/right cabinet fitting, mono compatibility and two-amp blending.

Extra width is added as an equal and opposite signal in the two channels, so it
disappears from the mono sum instead of cancelling the guitar.
"""

from functools import lru_cache

import numpy as np
from scipy import fft, ndimage, signal

from audioio import mono
from config import SR
from dsp import CENTERS, convolve, fit_curve, minimum_ir, rnd

MONO_FLOOR = -3.5  # dB. Unrelated channels lose 3 dB, identical channels lose none.
_NFFT = 8192


def _cross(a, b, n):
    """Averaged power of two signals and their cross-spectrum from one set of windows."""
    window = signal.windows.hann(n, False).astype(np.float32)
    starts = range(0, len(a) - n + 1, n // 2)
    pa = pb = pc = 0.0
    for i in range(0, len(starts), 64):
        part = np.asarray(starts[i : i + 64])[:, None] + np.arange(n)
        x, y = a[part], b[part]
        x = fft.rfft((x - x.mean(1, keepdims=True)) * window, axis=1)
        y = x if b is a else fft.rfft((y - y.mean(1, keepdims=True)) * window, axis=1)
        pa = pa + np.sum(x.real**2 + x.imag**2, axis=0, dtype=np.float64)
        pb = pb + np.sum(y.real**2 + y.imag**2, axis=0, dtype=np.float64)
        pc = pc + np.sum(np.conj(x) * y, axis=0, dtype=np.complex128)
    scale = 2 / (len(starts) * SR * float(np.sum(window**2)))
    return fft.rfftfreq(n, 1 / SR), pa * scale, pb * scale, pc * scale


@lru_cache(maxsize=16)
def _edges(n, step):
    f = np.arange(n) * step
    low = np.searchsorted(f, CENTERS / 2 ** (1 / 6))
    return low, np.searchsorted(f, CENTERS * 2 ** (1 / 6))


def _bands(p, f):
    """Sum of a linear spectrum in third-octave bands."""
    low, high = _edges(len(f), float(f[1]))
    total = np.concatenate((np.zeros(1, p.dtype), np.cumsum(p)))
    return total[high] - total[low]


def spectra(x):
    """Left power, right power and cross-spectrum in third-octave bands."""
    x = np.asarray(x, dtype=np.float32)
    x = x[:, None] if x.ndim == 1 else x
    left = np.ascontiguousarray(x[:, 0])
    right = left if x.shape[1] == 1 else np.ascontiguousarray(x[:, 1])
    f, a, b, c = _cross(left, right, min(_NFFT, len(x)))
    return _bands(a, f), _bands(b, f), _bands(c, f)


def _loss(left, right, cross):
    total = left + right
    return 10 * np.log10(
        np.maximum((total + 2 * np.real(cross)) / np.maximum(2 * total, 1e-30), 1e-6)
    )


def compatibility(x):
    """How much of a stereo take survives in mono, overall, by band and over time."""
    x = np.asarray(x)
    if x.ndim == 1 or x.shape[1] == 1:
        return dict(
            stereo=False,
            verdict="mono",
            loss_db=0.0,
            worst_band_db=0.0,
            worst_moment_db=0.0,
            correlation=1.0,
            bands=[],
            issues=[],
            safe=True,
        )
    left, right, cross = spectra(x)
    total = left + right
    loud = 10 * np.log10(total / max(total.max(), 1e-30) + 1e-12) > -26
    bands = _loss(left, right, cross)
    overall = float(_loss(left.sum(), right.sum(), cross.sum()))
    n = round(0.4 * SR)
    moments = []
    for i in range(0, max(1, len(x) - n + 1), n // 2):
        w = x[i : i + n].astype(np.float64)
        a, b, c = np.mean(w[:, 0] ** 2), np.mean(w[:, 1] ** 2), np.mean(w[:, 0] * w[:, 1])
        moments.append((a + b, float(_loss(a, b, c)), i / SR))
    top = max(m[0] for m in moments)
    active = [m for m in moments if m[0] > top * 10**-2.6]
    worst = min(active, key=lambda m: m[1])
    lag, polarity, agreement = _delay(x)
    issues = []
    if overall < -6 and polarity < 0:
        issues.append("One channel is inverted. The guitar cancels in mono.")
    elif overall < -4.5:
        issues.append("Much of the guitar disappears in mono.")
    dips = [
        dict(hz=int(c), loss_db=rnd(v)) for c, v, k in zip(CENTERS, bands, loud, strict=True)
        if k and v < -5.5
    ]
    if dips:
        issues.append(
            "Phase cancellation near " + ", ".join(f"{d['hz']} Hz" for d in dips[:5]) + "."
        )
    if worst[1] < -7:
        issues.append(f"Strong cancellation around {worst[2]:.1f} s.")
    corr = np.real(cross.sum()) / np.sqrt(left.sum() * right.sum() + 1e-30)
    return dict(
        stereo=True,
        verdict="cancels" if overall < -6 else "check" if issues else "safe",
        safe=not issues,
        loss_db=rnd(overall),
        worst_band_db=rnd(bands[loud].min()),
        worst_moment_db=rnd(worst[1]),
        worst_moment_s=rnd(worst[2]),
        correlation=rnd(corr),
        lag_ms=rnd(1000 * lag / SR),
        lag_agreement=rnd(agreement),
        inverted=bool(polarity < 0 and corr < -0.3),
        bands=[
            dict(hz=int(c), loss_db=rnd(v), significant=bool(k))
            for c, v, k in zip(CENTERS, bands, loud, strict=True)
        ],
        cancelled=dips,
        issues=issues,
    )


def _delay(x, limit=0.03):
    """Relative arrival and polarity of the right channel. Positive means it is late."""
    y = x[: 45 * SR].astype(np.float64)
    n = fft.next_fast_len(2 * len(y))
    a, b = fft.rfft(y[:, 0], n), fft.rfft(y[:, 1], n)
    c = b * np.conj(a)
    # Partial whitening keeps one loud string from deciding the delay.
    cc = fft.irfft(c / np.maximum(abs(c), 1e-12 + abs(c).max() * 1e-6) ** 0.5, n)
    k = round(limit * SR)
    v = np.r_[cc[-k:], cc[: k + 1]]
    i = int(np.argmax(abs(v)))
    scale = np.sqrt(np.mean(abs(v) ** 2)) + 1e-30
    return i - k, 1 if v[i] >= 0 else -1, float(min(1, abs(v[i]) / (12 * scale)))


def _changed(before, after):
    """Average audible change per channel, ignoring overall gain."""
    out = []
    for a, b in zip(spectra(before)[:2], spectra(after)[:2], strict=True):
        w = a / a.sum()
        d = 10 * np.log10((b + b.sum() * 1e-7) / (a + a.sum() * 1e-7))
        out.append(np.sqrt(np.sum(w * (d - np.sum(w * d)) ** 2)))
    return float(np.mean(out))


def _width(x):
    s, m = np.std(x[:, 0] - x[:, 1]), np.std(x[:, 0] + x[:, 1])
    return 20 * np.log10(max(s, 1e-9) / max(m, 1e-9))


def _fold(x, floor):
    """Move cancelled bands into the mono sum through a quarter-turn phase shift."""
    n = fft.next_fast_len(len(x) + SR // 4)
    f = fft.rfftfreq(n, 1 / SR)
    m = fft.rfft((x[:, 0] + x[:, 1]) / 2, n)
    s = fft.rfft((x[:, 0] - x[:, 1]) / 2, n)
    pm = _bands(abs(m) ** 2, f)
    ps = _bands(abs(s) ** 2, f)
    # Wanted: |M'|^2 >= share * (|M'|^2 + |S'|^2), with unchanged total power.
    share = 10 ** (floor / 10)
    total = pm + ps
    need = np.maximum(0, share * total - pm)
    k = np.sqrt(np.clip(need / np.maximum(ps, 1e-30), 0, 1))
    k = np.clip(ndimage.gaussian_filter1d(k, 0.8) * 1.04, 0, 1)
    if k.max() < 0.02:
        return x.copy(), k
    gain = np.interp(np.log2(np.maximum(f, 1)), np.log2(CENTERS), k)
    turn = m + gain * s * -1j
    keep = s * np.sqrt(np.maximum(0, 1 - gain**2))
    a, b = fft.irfft(turn + keep, n)[: len(x)], fft.irfft(turn - keep, n)[: len(x)]
    return np.stack((a, b), 1).astype(np.float32), k


def correct(x, floor=MONO_FLOOR):
    """Apply the smallest change that restores the mono sum. Never alters mono input.

    Tried in order of transparency: polarity, arrival time, then a phase rotation of
    only the bands that cancel. Every option is measured on the actual samples.
    """
    x = np.asarray(x, dtype=np.float32)
    before = compatibility(x)
    if not before["stereo"] or before["safe"]:
        return x, dict(applied=False, method="unchanged", before=before, after=before, options=[])
    lag, polarity, agreement = _delay(x)
    trials = [("unchanged", x)]
    flipped = np.column_stack((x[:, 0], -x[:, 1]))
    trials.append(("polarity", flipped))
    if lag and abs(lag) <= round(0.03 * SR):
        early = np.zeros_like(x)
        k = abs(lag)
        moved = 0 if lag < 0 else 1
        early[:, 1 - moved] = x[:, 1 - moved]
        early[: len(x) - k, moved] = x[k:, moved]
        early[:, 1] *= polarity
        trials.append(("arrival time" if polarity > 0 else "arrival time and polarity", early))
    for name, y in list(trials):
        if name in ("unchanged", "polarity"):
            z, _ = _fold(y, floor)
            trials.append(("phase rotation" if name == "unchanged" else "polarity and phase", z))
    rows = []
    for name, y in trials:
        after = compatibility(y)
        moved = _changed(x, y)
        shrink = max(0.0, _width(x) - _width(y)) if name != "unchanged" else 0.0
        # An inverted copy is not real width. Do not reward keeping it.
        lost = 0.0 if before["correlation"] < -0.6 else min(shrink, 12)
        deficit = (
            2.2 * max(0, floor - 1 - after["loss_db"])
            + 0.9 * max(0, -5.5 - after["worst_band_db"])
            + 0.4 * max(0, -7 - after["worst_moment_db"])
        )
        rows.append((deficit + 1.1 * moved + 0.12 * lost, name, y, after, moved))
    rows.sort(key=lambda r: r[0])
    _, name, y, after, moved = rows[0]
    peak = float(np.max(abs(y)))
    limit = max(float(np.max(abs(x))), 0.98)
    if peak > limit:
        y = y * (limit / peak)
    return y.astype(np.float32), dict(
        applied=name != "unchanged",
        method=name,
        before=before,
        after=after,
        channel_change_db=rnd(moved),
        width_change_db=rnd(_width(y) - _width(x)),
        options=[
            dict(
                method=r[1],
                loss_db=r[3]["loss_db"],
                worst_band_db=r[3]["worst_band_db"],
                channel_change_db=rnd(r[4]),
            )
            for r in rows
        ],
    )


def _allpass(h):
    for hz, q in ((126, 0.84), (303, 1.1), (569, 1.5), (910, 0.9), (1780, 1.15), (2270, 1.25)):
        w = 2 * np.pi * hz / SR
        a = np.sin(w) / (2 * q)
        d = [1 + a, -2 * np.cos(w), 1 - a]
        h = signal.lfilter(d[::-1], d, h)
    return h


def _smooth(v, sigma=0.92):
    return ndimage.gaussian_filter1d(v, sigma)


def image(ref, base, width=1.0, floor=MONO_FLOOR):
    """Left/right balance and correlation still missing from a take, in 22 bands."""
    pl, pr, pc = spectra(ref)
    bl, br, bc = spectra(base)
    level = 10 * np.log10((pl + pr) / max((pl + pr).max(), 1e-30) + 1e-12)
    trust = np.clip((level + 45) / 15, 0, 1)
    tiny = max((pl + pr).max(), 1e-30) * 1e-9
    diff = 10 * np.log10((pl + tiny) / (pr + tiny))
    own = max((bl + br).max(), 1e-30) * 1e-9
    diff = diff - 10 * np.log10((bl + own) / (br + own))
    diff = np.clip(_smooth(diff * trust), -12, 12)

    def coherence(a, b, c):
        return np.real(c) / np.sqrt(a * b + 1e-30)

    wanted = coherence(pl, pr, pc) * trust + (1 - trust)
    have = coherence(bl, br, bc)
    least = 2 * 10 ** ((floor + 0.4) / 10) - 1
    rho = np.clip(1 - width * (1 - wanted), max(least, -0.1), 1)
    # The take may already be wide. Only the missing part is added by the cabinet.
    rho = np.where(have < rho + 0.02, 1.0, rho)
    return diff, np.clip(_smooth(rho, 0.7), max(least, -0.1), 1)


def pair_ir(curve, diff, rho, cab=False, base=None, side_info=None):
    """Build a left/right impulse response with bounded loss in mono.

    side_info reuses the delay found for an earlier version of the same cabinet.
    """
    side = np.clip((1 - rho) / 2, 0, 0.62)
    # Hold the power sum of both channels at the shared curve.
    lift = -10 * np.log10((10 ** (diff / 20) + 10 ** (-diff / 20)) / 2) / 1
    common = 10 * np.log10(np.maximum(1 - side, 1e-3))
    left = minimum_ir(curve + diff / 2 + lift + common, cab)
    right = minimum_ir(curve - diff / 2 + lift + common, cab)
    info = dict(delay_ms=0.0, side=False)
    if side.max() < 0.02:
        return np.column_stack((left, right)), info
    extra = minimum_ir(curve + lift + 10 * np.log10(np.maximum(side, 1e-6)), cab)
    n = 8192
    f = fft.rfftfreq(n, 1 / SR)
    weight = np.ones(len(CENTERS)) if base is None else base / base.max()
    weight = weight**0.35
    best = None
    fl, fr = fft.rfft(left, n), fft.rfft(right, n)
    want = [_bands(abs(v) ** 2, f) / (1 - side) for v in (fl, fr)]
    known = side_info and side_info.get("side")
    for turned in [side_info["dispersed"]] if known else (True, False):
        s = _allpass(extra) if turned else extra
        for delay in [side_info["delay"]] if known else range(210, 620, 23):
            late = np.pad(s, (delay, 0))[:2048]
            fs = fft.rfft(late, n)
            error = sum(
                np.sum(weight * (10 * np.log10(_bands(abs(v) ** 2, f) / (w + 1e-20) + 1e-9)) ** 2)
                for v, w in ((fl + fs, want[0]), (fr - fs, want[1]))
            )
            if best is None or error < best[0]:
                best = error, delay, late, turned
    _, delay, late, turned = best
    h = np.column_stack((left + late, right - late))
    h[-256:] *= np.cos(np.linspace(0, np.pi / 2, 256))[:, None] ** 2
    return h, dict(
        delay_ms=rnd(1000 * delay / SR), delay=delay, side=True, dispersed=turned
    )


def _finish(h, peak=0.65):
    h = h * (peak / np.max(abs(h)))
    h[abs(h) < 1e-9] = 0
    return h.astype(np.float32)


def design_pair(ref, base, strength=0.85, cab=False, tilt=0, width=1.0, target=None):
    """Fit left and right separately from training audio. Returns a (2048, 2) response."""
    from dsp import balance

    wanted = np.array(target["spectrum"]) if target is not None else balance(ref)
    curve = fit_curve(wanted - balance(base), strength, cab, tilt)
    amount = min(1.0, strength)
    diff, rho = image(ref, base, width)
    diff, rho = diff * amount, 1 - (1 - rho) * amount
    left, right, _ = spectra(base)
    h, info = pair_ir(curve, diff, rho, cab, left + right)
    h = _finish(h)
    y = convolve(base if np.ndim(base) == 2 else np.asarray(base)[:, None], h)
    report = compatibility(y)
    return h, dict(
        left=np.round(curve + diff / 2, 2).tolist(),
        right=np.round(curve - diff / 2, 2).tolist(),
        difference_db=np.round(diff, 2).tolist(),
        correlation=np.round(rho, 3).tolist(),
        mono={k: report[k] for k in ("verdict", "safe", "loss_db", "worst_band_db", "issues")},
        **info,
    )


def phase_paths(a, b, limit=96):
    """Best arrival and polarity for path B against path A, from their cross-spectrum."""
    a, b = mono(np.asarray(a, np.float32)), mono(np.asarray(b, np.float32))
    f, pa, pb, c = _cross(a, b, min(4096, len(a)))
    ba, bb = _bands(pa, f), _bands(pb, f)
    share = np.sqrt(ba * bb)
    weight = share / max(share.sum(), 1e-30)
    rows = []
    for polarity in (1, -1):
        for delay in range(0, limit + 1, 2):
            turn = polarity * np.exp(-2j * np.pi * f * delay / SR)
            cross = np.real(_bands(c * turn, f))
            gain = 10 * np.log10(np.maximum((ba + bb + 2 * cross) / (ba + bb + 1e-30), 1e-6))
            loss = float(np.sum(weight * np.minimum(gain, 0) ** 2) ** 0.5)
            rows.append((loss + 0.002 * delay + (0.05 if polarity < 0 else 0), loss, delay,
                         polarity, float(gain[share > share.max() * 0.02].min())))
    start = next(r for r in rows if r[2] == 0 and r[3] == 1)
    best = min(rows)
    # Keep the natural relationship when a change would not be audible.
    if start[1] - best[1] < 0.35:
        best = start
    return dict(
        delay=best[2],
        polarity=best[3],
        cancellation_before_db=rnd(start[4]),
        cancellation_after_db=rnd(best[4]),
        corrected=best is not start,
    )


def shift_ir(h, delay=0, polarity=1):
    if not delay and polarity == 1:
        return h
    out = np.zeros_like(h)
    out[delay:] = h[: len(h) - delay] * polarity
    return out


def plugin_ir(h):
    """The response exactly as AmpliTube 5 stores it.

    The plugin clears the last two of the 2048 samples in both channels. Clearing them here
    keeps the preset, the recalled preset and the exported WAV identical.
    """
    h = np.array(h, dtype=np.float32)
    h[2046:] = 0
    return h


def _trim(v):
    """Identical channels need to be filtered only once."""
    return v[:, :1] if v.shape[1] == 2 and np.array_equal(v[:, 0], v[:, 1]) else v


def pair_error(match, x, y):
    """Quick estimate of how well two amps together can follow every pick, in dB.

    x and y are cells() of each amp alone. No filter is designed and no audio is made.
    """
    ga, gb = _solve(match, x, y)
    n = len(CENTERS)
    t, x, y = (v.reshape(-1, n) for v in (match.target, x, y))
    w = np.repeat(match.weight, len(match.target[0]))
    t, x, y = (v / max(np.average(v.sum(1), weights=w), 1e-30) for v in (t, x, y))
    mix = x * ga + y * gb
    floor = t.sum(1).max() * 1e-6
    d = np.clip(10 * np.log10((mix + floor) / (t + floor)), -15, 15)
    share = np.sqrt(t / t.sum(1, keepdims=True).clip(1e-30))
    d -= np.average(d, weights=share * w[:, None])
    return float(np.sqrt(np.average(d**2, weights=share * w[:, None])))


def split_paths(match, a, b):
    """Per-band power shares of two amps, solved over every pick and envelope phase."""
    from strings import cells

    return _solve(match, cells(a, match.times), cells(b, match.times))


def _solve(match, x, y):
    from scipy.optimize import nnls

    t = match.target.reshape(-1, len(CENTERS))
    x, y = (v.reshape(-1, len(CENTERS)) for v in (x, y))
    w = np.repeat(match.weight, len(match.target[0]))
    t, x, y = (v / max(np.average(v.sum(1), weights=w), 1e-30) for v in (t, x, y))
    ga, gb = np.zeros(len(CENTERS)), np.zeros(len(CENTERS))
    for k in range(len(CENTERS)):
        # Compress loud cells so quiet ringing tails still influence the split.
        s = np.sqrt(w) / np.sqrt(t[:, k] + t[:, k].mean() + 1e-12)
        m = np.column_stack((x[:, k] * s, y[:, k] * s))
        v = t[:, k] * s
        lean = 1 / (1 + (CENTERS[k] / 1500) ** 2)
        ridge = 0.05 * np.linalg.norm(m, axis=0)
        prior = np.array([lean, 1 - lean]) * t[:, k].sum() / np.maximum(
            (x[:, k].sum(), y[:, k].sum()), 1e-30
        )
        m = np.vstack((m, np.diag(ridge)))
        v = np.r_[v, ridge * prior]
        ga[k], gb[k] = nnls(m, v)[0]
    return ga, gb


def design_paths(ref, a, b, match=None, strength=1.0, tilt=0, width=1.0, target=None):
    """Two coordinated left/right cabinets for a dual-amp rig.

    a and b are the cabless renders of each amp alone. The amps share the spectrum as
    the picks suggest, then both cabinets are corrected against their actual sum.
    """
    from dsp import balance

    a, b = (np.asarray(v, np.float32) for v in (a, b))
    a, b = (v[:, None] if v.ndim == 1 else v for v in (a, b))
    wanted = np.array(target["spectrum"]) if target is not None else balance(ref)
    if match is not None and match.usable:
        ga, gb = split_paths(match, a, b)
        basis = "picks"
    else:
        # Without comparable picks use a gentle crossover, the usual body/bright split.
        lean = 1 / (1 + (CENTERS / 1500) ** 2)
        pt = 10 ** (wanted / 10)
        pa, pb = (10 ** (balance(v) / 10) for v in (a, b))
        ga, gb = lean * pt / pa, (1 - lean) * pt / pb
        basis = "crossover"
    most = 10 * np.log10(max(ga.max(), gb.max(), 1e-30))
    ca, cb = (
        _smooth(np.clip(10 * np.log10(np.maximum(g, 1e-30)) - most, -42, 0), 0.8) for g in (ga, gb)
    )
    phase = phase_paths(convolve(a, minimum_ir(ca, True)), convolve(b, minimum_ir(cb, True)))
    diff, rho = image(ref, a, width)
    amount = min(1.0, strength)
    diff, rho = diff * amount, 1 - (1 - rho) * amount
    left, right, _ = spectra(a)
    shared = np.zeros(len(CENTERS))
    best = info = other = None
    a, b = _trim(a), _trim(b)
    for _ in range(4):
        ha, info = pair_ir(ca + shared, diff, rho, True, left + right, info)
        hb, other = pair_ir(cb + shared, diff, rho, True, left + right, other)
        hb = shift_ir(hb, phase["delay"], phase["polarity"])
        y = convolve(a, ha) + convolve(b, hb)
        off = wanted - balance(y)
        off -= np.median(off[5:16])
        error = float(np.sqrt(np.mean(np.minimum(abs(off[1:20]), 15) ** 2)))
        if best is None or error < best[0]:
            best = error, ha, hb, y, info, shared.copy()
        shared = np.clip(shared + 0.75 * _smooth(off, 0.7), -14, 14)
    error, ha, hb, y, info, shared = best
    if tilt:
        t = np.clip(np.log2(CENTERS / 1200), -2, 2) * tilt
        ha, info = pair_ir(ca + shared + t, diff, rho, True, left + right, info)
        hb, _ = pair_ir(cb + shared + t, diff, rho, True, left + right, other)
        hb = shift_ir(hb, phase["delay"], phase["polarity"])
    scale = 0.86 / max(np.max(abs(ha)), np.max(abs(hb)))
    ha, hb = (plugin_ir(np.where(abs(h * scale) < 1e-9, 0, h * scale)) for h in (ha, hb))
    y = convolve(a, ha) + convolve(b, hb)
    total = [float(np.std(convolve(v, h))) for v, h in ((a, ha), (b, hb))]
    return ha, hb, y, dict(
        basis=basis,
        phase=dict(phase, delay_ms=rnd(1000 * phase["delay"] / SR)),
        share_a=rnd(total[0] ** 2 / max(total[0] ** 2 + total[1] ** 2, 1e-30)),
        spectrum_error_db=rnd(error),
        **info,
    )
