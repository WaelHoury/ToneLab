"""Pitch-conditioned residual cabinet fitting and localized recording repairs."""

import numpy as np
from scipy import fft, ndimage
from config import SR
from dsp import convolve, track
from stereo import plugin_ir

GRID = np.geomspace(45, 12000, 128)


def mono(x):
    return x.mean(axis=1) if x.ndim == 2 else x


def partials(x, low):
    """Group stable frames by pitch, independent of tempo or phrase order."""
    y = mono(x)
    rows = np.asarray(track(y, low))
    if len(rows) < 3:
        return {}
    times, hz, confidence = rows[:, :3].T
    cents = 1200 * np.log2(hz / 440)
    steady = (np.diff(times) < 0.024) & (abs(np.diff(cents)) < 36)
    keep = np.r_[False, steady] & np.r_[steady, False] & (confidence >= 0.62)
    idx = np.flatnonzero(keep)
    if not len(idx):
        return {}
    idx = idx[:: max(1, int(np.ceil(len(idx) / 600)))]
    groups = {}
    window = np.hanning(3360)
    for batch in np.array_split(idx, int(np.ceil(len(idx) / 64))):
        centers = np.rint(times[batch] * SR).astype(int)
        frames = y[np.clip(centers[:, None] + np.arange(-1680, 1680), 0, len(y) - 1)]
        spectra = abs(fft.rfft(frames * window, 8192))
        for i, mag in zip(batch, spectra):
            freq = hz[i] * np.arange(1, 21)
            width = np.clip(freq * 0.012, 10, hz[i] * 0.32)
            bins = np.rint(
                (freq[:, None] + width[:, None] * np.linspace(-1, 1, 25)) * 8192 / SR
            ).astype(int)
            level = 20 * np.log10(np.maximum(1e-10, mag[np.clip(bins, 0, 4096)].max(1)))
            groups.setdefault(round(cents[i] / 100), []).append((hz[i], level))
    result = {}
    for key, items in groups.items():
        if len(items) < 3:
            continue
        pitches, levels = zip(*items)
        result[key] = (np.median(pitches), np.percentile(levels, 60, axis=0), len(items))
    return result


def residual(reference, rendered, low, strength):
    """Robust fit on common, audible partials. Regularize unsupported regions to flat."""
    a, b = partials(reference, low), partials(rendered, low)
    rows = []
    for key in sorted(a.keys() & b.keys()):
        f, r, n = a[key]
        g, t, m = b[key]
        if abs(1200 * np.log2(f / g)) > 40:
            continue
        level = np.minimum(r - r.max(), t - t.max())
        for j in np.flatnonzero(level > -45):
            hz = (j + 1) * (f + g) / 2
            if 50 <= hz <= 10000:
                weight = min(1, np.sqrt(min(n, m) / 12)) * np.clip(1 + level[j] / 50, 0.1, 1)
                rows.append((hz, r[j] - t[j], weight, key))
    info = dict(partials=len(rows), pitches=len({r[-1] for r in rows}))
    if info["pitches"] < 2 or len(rows) < 6:
        return np.zeros_like(GRID), dict(
            info, applied=False, reason="Too few shared stable partials. Kept broad fit."
        )
    f, delta, w, _ = np.array(rows).T
    delta -= np.median(delta[w >= np.median(w)])
    ident = np.eye(len(GRID))
    A = np.stack([np.interp(np.log(f), np.log(GRID), v) for v in ident], axis=1)
    D = np.diff(ident, 2, axis=0)
    regularizer = 0.13 * ident + 0.25 * D.T @ D
    v = np.zeros(len(GRID))
    for _ in range(6):
        weights = w * w / np.sqrt(1 + ((A @ v - delta) / 4) ** 2)
        v = np.linalg.solve(regularizer + A.T @ (weights[:, None] * A), A.T @ (weights * delta))
    v = np.clip(v * strength, -6, 6)
    return v, dict(
        info, applied=True, frequency_hz=GRID.round(2).tolist(), gain_db=v.round(3).tolist()
    )


def correction(curve, bands):
    """Minimum-phase correction, including optional narrow user-specified bells."""
    n = 16384
    f = np.maximum(fft.rfftfreq(n, 1 / SR), 1)
    db = np.interp(np.log(f), np.log(np.r_[20, GRID, 20000]), np.r_[0, curve, 0])
    for band in bands:
        db += band["db"] * np.exp(-0.5 * (np.log2(f / band["hz"]) / band["octaves"]) ** 2)
    cep = fft.irfft(np.clip(db, -18, 18) * np.log(10) / 20)
    cep[1 : n // 2] *= 2
    cep[n // 2 + 1 :] = 0
    h = fft.irfft(np.exp(fft.rfft(cep)))[:2048]
    h[-256:] *= np.cos(np.linspace(0, np.pi / 2, 256)) ** 2
    return h


def refine(req, reference, rendered, irs, info, strength=1):
    if not (req.get("harmonic_ir") or req.get("ir_bands")):
        return irs
    curve = np.zeros_like(GRID)
    if req.get("harmonic_ir"):
        curve, info["harmonics"] = residual(reference, rendered, req.get("low", 69), strength)
    bands = req.get("ir_bands", [])
    info["bands"] = bands
    if not bands and not np.any(curve):
        return irs
    filt = correction(curve, bands)
    out = [convolve(h, filt) for h in irs]
    scale = min(1, 0.95 / max(1e-12, max(np.max(abs(h)) for h in out)))
    info["peak_scale"] = float(scale)
    return [plugin_ir(h * scale) for h in out]


def cleanup(x, mode, blocks=None):
    """Detect exact repeats bounded by discontinuities. Never replace missing audio."""
    y = x.copy()
    samples = x.reshape(len(x), -1)
    events = []
    seen = np.zeros(len(x), bool)
    for size in blocks or [
        32,
        48,
        64,
        96,
        128,
        144,
        160,
        192,
        240,
        256,
        288,
        384,
        480,
        512,
        960,
        1024,
        2048,
    ]:
        if len(x) < size * 2 + 8:
            continue
        equal = (samples[size:] == samples[:-size]).all(1)
        edges = np.flatnonzero(np.diff(equal.astype(np.int8), prepend=0, append=0))
        pairs = edges.reshape(-1, 2)
        for i, j in pairs[pairs[:, 1] - pairs[:, 0] >= size]:
            if (
                j - i < size
                or j - i > size + 2
                or i < 4
                or j + size + 4 >= len(x)
                or seen[i : j + size].any()
            ):
                continue
            if not np.any(samples[i:j]):
                continue
            joins = []
            for pos in (i, i + size, j + size):
                local = samples[pos - 32 : pos + 32] if pos >= 32 else samples[: pos + 32]
                jump = np.max(abs(samples[pos] - samples[pos - 1]))
                if jump > max(0.0003, 3 * np.median(abs(np.diff(local, axis=0)))):
                    joins.append(int(pos))
            if not joins and np.ptp(samples[i:j]) < 0.00001:
                continue
            seen[i : j + size] = True
            events.append(dict(sample=int(i), frames=int(size), joins=joins))
            if mode == "repair":
                for pos in joins:
                    a, b = max(0, pos - 48), min(len(y), pos + 48)
                    z = y[a:b]
                    w = np.cos(np.linspace(-np.pi / 2, np.pi / 2, b - a)) ** 2
                    if z.ndim == 2:
                        w = w[:, None]
                    z += w * (ndimage.gaussian_filter1d(z, 9, axis=0) - z)
    # A click makes two large, opposite edges across a single sample. Ignore
    # already identified packet joins and attacks with sustained HF energy.
    clicks = []
    for channel in range(samples.shape[1]):
        col = samples[:, channel]
        diff = np.diff(col)
        candidates = (
            np.flatnonzero(
                (np.minimum(abs(diff[:-1]), abs(diff[1:])) > 0.008)
                & (abs(diff[:-1] + diff[1:]) < 0.2 * abs(diff[:-1]))
            )
            + 1
        )
        for pos in candidates:
            if pos < 48 or pos + 48 >= len(col) or seen[pos - 2 : pos + 3].any():
                continue
            surrounding = np.r_[diff[pos - 48 : pos - 1], diff[pos + 1 : pos + 48]]
            if abs(diff[pos]) < 8 * max(0.001, np.max(abs(surrounding))):
                continue
            clicks.append(dict(sample=int(pos), channel=channel + 1))
            if mode == "repair":
                # Suppress the impulse by local median filtering only this sample.
                y.reshape(len(y), -1)[pos, channel] = np.median(col[pos - 1 : pos + 2])
    quiet = (samples == 0).all(1)
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8), prepend=0, append=0))
    gaps = [
        (int(i), int(j - i)) for i, j in edges.reshape(-1, 2) if i and j < len(x) and j - i >= 48
    ]
    y[quiet] = x[quiet]
    return y, dict(
        mode=mode,
        clicks=clicks[:250],
        click_count=len(clicks),
        repeated_blocks=len(events),
        events=events[:250],
        silent_runs=gaps[:250],
        clipped_frames=int(np.sum((abs(samples) >= 1).any(1))),
        smoothed_joins=sum(len(e["joins"]) for e in events) if mode == "repair" else 0,
        edited=bool(mode == "repair" and (clicks or any(e["joins"] for e in events))),
    )
