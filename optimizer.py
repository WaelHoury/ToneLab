"""Reproducible, offline effects and cabinet search for exported amp audio at 48 kHz.

Feed only the training phrase to optimize(). Each log entry contains a complete
recipe. render() reuses its settings, including the output trim, on a full take.
There is no plugin host, device access or file I/O in this module.
"""

import hashlib
import json
import math
from copy import deepcopy

import numpy as np
from scipy import signal

from audioio import mono
from config import SR
from dsp import CENTERS, balance, transients

EQ_HZ = (150, 600, 2200, 5000)
FX = {
    # Default, minimum and maximum. Delay and room are additive percentages.
    "delay": (0, 0, 35),
    "ms": (325, 50, 900),
    "feedback": (16, 0, 65),
    "room": (0, 0, 35),
    "decay": (1.8, 0.3, 6),
    "chorus": (0, 0, 6),
    "rate": (0.7, 0.2, 5),
}


def _number(value, lo, hi, key):
    if type(value) not in (int, float) or not lo <= value <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}.")
    return float(value)


def _settings(fx):
    if not fx:
        return {}
    if not isinstance(fx, dict) or fx.keys() - FX.keys():
        raise ValueError("Invalid effect settings.")
    return {k: _number(fx.get(k, default), lo, hi, k) for k, (default, lo, hi) in FX.items()}


def _audio(x, ir=False):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    if (
        x.ndim != 2
        or x.shape[1] not in (1, 2)
        or not len(x)
        or len(x) > SR * (2 if ir else 180)
        or x.dtype.kind not in "iuf"
        or not np.isfinite(x).all()
        or x.max() > 64
        or x.min() < -64
    ):
        raise ValueError("Expected finite 48 kHz mono or stereo samples within the duration limit.")
    x = np.ascontiguousarray(x, dtype=np.float32)
    if ir:
        if np.max(abs(x)) < 1e-8:
            raise ValueError("Silent cabinet impulse response.")
    elif max(v.std(dtype=np.float64) for v in x.T) < 1e-6:
        raise ValueError("Silent fitting section or recording.")
    return x


def _digest(x):
    h = hashlib.sha256(str(x.shape).encode())
    h.update(x)
    return h.hexdigest()


def _unit(h):
    # One scale for both sides keeps the recorded stereo balance.
    energy = np.sum(h * h, dtype=np.float64) / h.shape[1]
    if energy < 1e-20:
        raise ValueError("Cabinet microphones cancelled one another.")
    return h / float(math.sqrt(energy))


class _Cabinets:
    def __init__(self, impulses):
        if len(impulses) > 128:
            raise ValueError("Choose at most 128 cabinet impulses.")
        self.samples, self.labels, self.hashes = [], [], []
        self.pairs = {}
        for label, h in impulses:
            h = _audio(h, ir=True)
            self.labels.append(str(label))
            self.hashes.append(_digest(h))
            self.samples.append(_unit(h))

    def alignment(self, a, b):
        """One relative offset and polarity for the stereo pair. No circular wrap."""
        if (a, b) not in self.pairs:
            x, y = self.samples[a], self.samples[b]
            channels = max(x.shape[1], y.shape[1])
            cc = sum(
                signal.correlate(x[:, i % x.shape[1]], y[:, i % y.shape[1]], method="fft")
                for i in range(channels)
            )
            peak = int(np.argmax(abs(cc)))
            self.pairs[a, b] = peak - len(y) + 1, (1 if cc[peak] >= 0 else -1)
        return self.pairs[a, b]

    def choice(self, a, b=None, mix=0.0):
        ids = [a] if b is None else [a, b]
        if a == b or any(type(i) is not int or not 0 <= i < len(self.samples) for i in ids):
            raise ValueError("Missing or repeated cabinet impulse.")
        shift, polarity = (0, 1) if b is None else self.alignment(a, b)
        return dict(
            a=a,
            b=b,
            mix=mix,
            shift=shift,
            polarity=polarity,
            labels=[self.labels[i] for i in ids],
            hashes=[self.hashes[i] for i in ids],
        )

    def kernel(self, cab):
        if cab is None and not self.samples:
            return None
        if not isinstance(cab, dict):
            raise ValueError("Select a cabinet for the amp-only input.")
        a, b = cab.get("a"), cab.get("b")
        mix = _number(cab.get("mix"), 0, 1, "Cabinet mix")
        if (b is None and mix != 0) or cab != self.choice(a, b, mix):
            raise ValueError("Cabinet selection, alignment or IR samples changed since fitting.")
        x = self.samples[a]
        if b is None:
            return x
        y = self.samples[b]
        start_a, start_b = max(0, -cab["shift"]), max(0, cab["shift"])
        h = np.zeros(
            (max(len(x) + start_a, len(y) + start_b), max(x.shape[1], y.shape[1])),
            dtype=np.float32,
        )
        h[start_a : start_a + len(x)] += (1 - mix) * x
        h[start_b : start_b + len(y)] += mix * cab["polarity"] * y
        return _unit(h)


def cabinet_ir(recipe, impulses):
    """Return the exact combined 48 kHz IR for WAV export, or None for a finished rig."""
    return _Cabinets(impulses).kernel(recipe["cab"])


def _eq(gains):
    """RBJ low shelf, two wide peaking filters and high shelf."""
    if not isinstance(gains, (list, tuple)) or len(gains) != 4:
        raise ValueError("Provide four EQ gains.")
    rows = []
    for hz, db in zip(EQ_HZ, gains, strict=True):
        a = 10 ** (_number(db, -8, 8, "EQ gain") / 40)
        if a == 1:
            continue
        w = 2 * math.pi * hz / SR
        c, s = math.cos(w), math.sin(w)
        if hz in (EQ_HZ[0], EQ_HZ[-1]):
            sign = 1 if hz == EQ_HZ[0] else -1
            u, v, t = a + 1, (a - 1) * sign, math.sqrt(2 * a) * s
            row = [
                a * (u - v * c + t),
                2 * a * (v - u * c),
                a * (u - v * c - t),
                u + v * c + t,
                -2 * (v + u * c),
                u + v * c - t,
            ]
        else:
            alpha = s / (2 * 0.82)
            row = [1 + alpha * a, -2 * c, 1 - alpha * a, 1 + alpha / a, -2 * c, 1 - alpha / a]
        rows.append(np.asarray(row) / row[3])
    return np.asarray(rows)


def _dynamics(x, comp, attack, version=1):
    """Linked stereo gain from causal power followers. Positive attack adds punch.

    Version 2 recipes find picks above 1.2 kHz, where a new pick stands out even while
    other strings ring. Version 1 recipes keep their original sound.
    """
    power = np.mean(x * x, axis=1)

    def envelope(seconds, power=power):
        a = math.exp(-1 / (SR * seconds))
        return signal.lfilter([1 - a], [1, -a], power).astype(np.float32)

    fast = envelope(0.003)
    slow = envelope(0.055)
    # Up to 5:1 above -20 dBFS. The slower follower reduces gain pumping.
    over = np.maximum(0, 10 * np.log10(1e-12 + 0.22 * fast + 0.78 * slow) + 20)
    edge = np.clip((fast - slow) / (fast + slow + 1e-9), 0, 1)
    if version >= 2 and attack:
        sos = signal.butter(2, 1200, "highpass", fs=SR, output="sos")
        bright = np.mean(signal.sosfilt(sos, x, axis=0) ** 2, axis=1).astype(np.float32)
        quick, late = envelope(0.0015, bright), envelope(0.075, bright)
        floor = 1e-10 + 1e-3 * float(np.mean(bright))
        pick = np.clip(2 * np.log10((quick + floor) / (late + floor)) - 0.2, 1e-6, 1)
        # Hold each pick over the first 25 ms of the note instead of a single spike.
        clock = np.arange(len(pick)) / (SR * 0.022)
        held = np.exp(np.maximum.accumulate(np.log(pick) + clock) - clock).astype(np.float32)
        # A note body keeps part of the boost, so the peak gain is set above the request.
        edge = 1.6 * np.maximum(edge, held)
    gain = 10 ** ((attack * edge - 0.8 * comp * over) / 20)
    return x * gain[:, None]


def _convolve(x, h):
    # Bound temporary FFT storage even for a long stereo take and a 6 s room.
    block = 12 * SR
    if len(x) <= block:
        return signal.oaconvolve(x, h, axes=0)[: len(x)].astype(np.float32, copy=False)
    out = np.zeros((len(x), max(x.shape[1], h.shape[1])), np.float32)
    for start in range(0, len(x), block):
        y = signal.oaconvolve(x[start : start + block], h, axes=0)
        size = min(len(y), len(x) - start)
        out[start : start + size] += y[:size]
    return out


def _space(x, fx):
    if fx["chorus"]:
        # Two fractional delay lines with opposite modulation, up to 30% wet.
        out = np.empty((len(x), 2), dtype=np.float32)
        for start in range(0, len(x), 262144):
            n = np.arange(start, min(start + 262144, len(x)))
            lfo = 0.0025 * np.sin(n * (2 * math.pi * fx["rate"] / SR))
            for ch, sign in enumerate((1, -1)):
                source = x[:, ch % x.shape[1]]
                pos = n - SR * (0.014 + sign * lfo)
                k = np.floor(pos).astype(int)
                frac = pos - k
                v = source[k.clip(0)] * (1 - frac) + source[(k + 1).clip(0)] * frac
                out[n, ch] = source[n] + fx["chorus"] * 0.05 * np.where(pos >= 0, v, 0)
        x = out
    if fx["delay"]:
        lag = round(fx["ms"] * SR / 1000)
        if lag < len(x):
            wet = x[:-lag].copy()
            step, feedback = lag, fx["feedback"] / 100
            # Each doubling fills twice as many terms of the geometric echo train.
            while step < len(wet) and feedback > 1e-7:
                wet[step:] += feedback * wet[:-step]
                step *= 2
                feedback *= feedback
            x = x.copy()
            x[lag:] += fx["delay"] / 100 * wet
    if fx["room"]:
        # Independent, band-limited stereo reflections with a fixed 17 ms predelay.
        n = round(fx["decay"] * SR)
        noise = np.random.default_rng(5721).standard_normal((n, 2), dtype=np.float32)
        sos = signal.butter(2, [130, 5600], btype="bandpass", fs=SR, output="sos")
        h = signal.sosfilt(sos, noise, axis=0)
        h *= np.exp(-math.log(1000) * np.arange(n) / n)[:, None]
        h = np.pad(_unit(h).astype(np.float32), ((round(0.017 * SR), 0), (0, 0)))
        x = x + fx["room"] / 100 * _convolve(x, h)
    return x


def _render(x, recipe, bank):
    required = {"cab", "comp", "attack_db", "drive_db", "gain_db", "eq_db", "fx"}
    if not isinstance(recipe, dict) or recipe.get("version") not in (1, 2) or required - recipe.keys():
        raise ValueError("Incomplete or unknown offline recipe.")
    comp = _number(recipe["comp"], 0, 1, "Compression")
    attack = _number(recipe["attack_db"], -6, 6, "Attack")
    drive = _number(recipe["drive_db"], 0, 24, "Drive")
    gain = _number(recipe["gain_db"], -120, 120, "Output trim")
    fx = _settings(recipe["fx"])
    h = bank.kernel(recipe["cab"])
    sos = _eq(recipe["eq_db"])
    if comp or attack:
        x = _dynamics(x, comp, attack, recipe["version"])
    if drive:
        factor = 10 ** (drive / 20)
        high = signal.resample_poly(x, 2, 1, axis=0)
        high *= factor
        np.tanh(high, out=high)
        x = signal.resample_poly(high, 1, 2, axis=0) / factor
        del high
    if h is not None:
        x = _convolve(x, h)
    if len(sos):
        x = signal.sosfilt(sos, x, axis=0).astype(np.float32)
    if fx:
        x = _space(x, fx)
    y = (x * 10 ** (gain / 20)).astype(np.float32, copy=False)
    if not np.isfinite(y).all() or np.max(abs(y)) < 1e-8:
        raise ValueError("Invalid or silent offline render.")
    return y


def render(x, recipe, impulses=()):
    """Render a full take, retaining its duration and any stereo IR or FX channels."""
    return _render(_audio(x), recipe, _Cabinets(impulses))


def _rounded(value, lo, hi):
    return round(float(np.clip(value, lo, hi)), 3)


def _guided_eq(y, target, gains):
    """Regularized four-band fit. The fifth coefficient absorbs overall level."""
    basis = []
    for band in range(4):
        test = [0.0] * 4
        test[band] = 1.0
        response = signal.sosfreqz(_eq(test), worN=CENTERS, fs=SR)[1]
        basis.append(20 * np.log10(abs(response)))
    a = np.column_stack([*basis, np.ones(len(CENTERS))])
    diff = np.asarray(target) - balance(y)
    diff = np.clip(diff - np.median(diff[5:17]), -14, 14)
    penalty = np.diag([0.3, 0.3, 0.3, 0.3, 0])
    delta = np.linalg.solve(a.T @ a + penalty, a.T @ diff)
    return [_rounded(gains[i] + 0.87 * delta[i], -8, 8) for i in range(4)]


def _ranked(log):
    rows = [r for r in log if r["error"] is not None]
    if not rows:
        return []
    minimum = min(r["error"] for r in rows)

    def key(row):
        # Float32 RMS matching can differ by a few last-place bits. Keep the
        # earlier control on numerical ties, and preserve raw errors in the log.
        score = row["error"]
        return minimum if math.isclose(score, minimum, rel_tol=1e-6, abs_tol=1e-9) else score

    return sorted(rows, key=key)


def _proposals(x, bank, fx, hints, seed, log):
    """Screen the library, then vary interacting controls around successful trials."""
    rng = np.random.default_rng(seed)
    flat = dict(
        version=2,
        cab=None,
        eq_db=[0.0] * 4,
        drive_db=0,
        comp=0,
        attack_db=0,
        fx={},
        gain_db=0,
    )
    count = len(bank.samples)
    if not count:
        yield "baseline", flat
    for i in range(count):
        yield "cabinet", dict(flat, cab=bank.choice(i))

    def best():
        rows = _ranked(log)
        return rows[0]["recipe"] if rows else log[0]["recipe"]

    singles = [r["recipe"]["cab"]["a"] for r in _ranked(log) if r["stage"] == "cabinet"]
    if len(singles) > 1:
        yield "mic blend", dict(flat, cab=bank.choice(*singles[:2], 0.5))
    if fx:
        yield "reference effects", dict(best(), fx=fx)

    def tone(parent):
        if hints.get("spectrum") is not None and len(x) >= 4096 and _ranked(log):
            return _guided_eq(_render(x, parent, bank), hints["spectrum"], parent["eq_db"])
        return [2, 0, 1, -3]

    yield "tone", dict(best(), eq_db=tone(best()))
    yield "drive", dict(best(), drive_db=7)
    yield "compression", dict(best(), comp=0.63)
    attack = 3.0
    target_attack = hints.get("metrics", {}).get("attack_db")
    if target_attack is not None and len(x) >= SR // 2 and _ranked(log):
        actual = transients(mono(_render(x, best(), bank)))[0]["attack_db"]
        if actual is not None and abs(target_attack - actual) > 0.25:
            attack = _rounded(1.45 * (target_attack - actual), -6, 6)
    yield "attack", dict(best(), attack_db=attack)
    if fx:
        for key, amount in (("delay", 13), ("room", 10), ("chorus", 2.4)):
            isolated = dict(fx, delay=0, room=0, chorus=0)
            isolated[key] = fx[key] or amount
            yield key, dict(best(), fx=isolated)
    if len(singles) > 1:
        for mix in (0.25, 0.75):
            yield "mic balance", dict(best(), cab=bank.choice(*singles[:2], mix))
        for i in singles[2:5]:
            yield "alternate mic", dict(best(), cab=bank.choice(singles[0], i, 0.5))
    yield "attack", dict(best(), attack_db=-attack)
    yield "drive", dict(best(), drive_db=16)
    yield "tone", dict(best(), eq_db=tone(best()))
    if fx:
        for mix in (0.55, 1.65):
            wet = dict(fx)
            for key in ("delay", "room", "chorus"):
                wet[key] = _rounded(fx[key] * mix, *FX[key][1:])
            yield "effects balance", dict(best(), fx=wet)

    # Keep several parents in play. A mic that scores poorly flat can complement
    # another EQ curve. Periodically re-fit that curve after nonlinear changes.
    groups = ["eq", "drive", "compression", "attack"]
    if len(singles) > 1:
        groups.append("cab")
    if fx:
        groups += ["delay", "room", "chorus"]
    for step in range(2048):
        elite = _ranked(log)[:4]
        parent = elite[0]["recipe"] if elite else log[0]["recipe"]
        if step % 4 == 3 and elite:
            parent = elite[int(rng.integers(len(elite)))]["recipe"]
        if step % 15 == 14 and hints.get("spectrum") is not None:
            yield "tone", dict(parent, eq_db=tone(parent))
        r = deepcopy(parent)
        scale = (1 + step / 30) ** -0.5

        def perturb(v, spread, lo, hi, scale=scale):
            return _rounded(v + rng.normal() * spread * scale, lo, hi)

        chosen = [groups[step % len(groups)]]
        if step % 3 != 0:
            chosen.append(groups[int(rng.integers(len(groups)))])
        for group in chosen:
            if group == "eq":
                for i in rng.choice(4, size=1 + step % 4, replace=False):
                    r["eq_db"][i] = perturb(r["eq_db"][i], 3.0, -8, 8)
            elif group == "drive":
                r["drive_db"] = perturb(r["drive_db"], 7.0, 0, 24)
            elif group == "compression":
                r["comp"] = perturb(r["comp"], 0.48, 0, 1)
            elif group == "attack":
                r["attack_db"] = perturb(r["attack_db"], 4, -6, 6)
            elif group == "cab":
                cab = r["cab"]
                if cab["b"] is not None and rng.random() < 0.6:
                    a, b = cab["a"], cab["b"]
                    mix = perturb(cab["mix"], 0.24, 0.05, 0.95)
                else:
                    a, b = map(int, rng.choice(singles, size=2, replace=False))
                    mix = _rounded(rng.uniform(0.1, 0.9), 0.1, 0.9)
                r["cab"] = bank.choice(a, b, mix)
            else:
                wet = r["fx"] or dict(fx, delay=0, room=0, chorus=0)
                width = 2 if group == "chorus" else 10
                wet[group] = perturb(wet[group] or fx[group], width, *FX[group][1:])
                if group == "delay":
                    wet["feedback"] = perturb(wet["feedback"], 16, 0, 65)
                    if rng.random() < 0.35:
                        wet["ms"] = perturb(wet["ms"], 65, 50, 900)
                elif group == "room":
                    wet["decay"] = perturb(wet["decay"], 0.85, 0.3, 6)
                else:
                    wet["rate"] = perturb(wet["rate"], 0.7, 0.2, 5)
                r["fx"] = wet
        yield "joint refinement", r


def _json(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _rms(x):
    return math.sqrt(np.mean(x * x, dtype=np.float64))


def _evaluate(x, level, recipe, bank, objective):
    y = _render(x, recipe, bank)
    rms = _rms(y)
    if rms < 1e-8 or not math.isfinite(rms):
        raise ValueError("Insufficient signal after processing.")
    factor = level / rms
    # Keep headroom on export. Evaluate every proposal at the very same RMS,
    # including the control. A large output trim cannot improve the score.
    trim = 20 * math.log10(min(factor, 0.9 / float(np.max(abs(y)))))
    recipe["gain_db"] = _number(trim, -120, 120, "Output trim")
    score = objective(y * factor)
    if not isinstance(score, (float, int, np.integer, np.floating)) or isinstance(score, bool):
        raise ValueError("The objective must return one numeric error.")
    error = float(score)
    if not math.isfinite(error):
        raise ValueError("The objective returned a non-finite error.")
    return error


def optimize(
    x,
    objective,
    *,
    impulses=(),
    budget=24,
    fx=None,
    hints=None,
    progress=None,
    cancel=None,
    resume=(),
    checkpoint=None,
    seed=0,
):
    """Minimize objective(48 kHz audio) within the inclusive trial budget.

    Pass dsp.describe(training_reference) as hints. Nonempty fx enables the FX
    search and seeds it with delay, feedback, room, decay, chorus and rate.
    Use checkpoint(row) to persist completed trials. Supply those rows, in
    order, with the same objective and inputs to resume a cancelled search.
    """
    if type(budget) is not int or not 1 <= budget <= 120:
        raise ValueError("Choose 1 to 120 whole offline trials.")
    if type(seed) is not int or seed < 0:
        raise ValueError("The search seed must be a nonnegative integer.")
    if len(resume) > budget:
        raise ValueError("The saved search exceeds the trial budget.")
    x = _audio(x)
    level = _rms(x)
    fx = _settings(fx)
    hints = hints or {}
    bank = _Cabinets(impulses)
    source = hashlib.sha256(
        _json([_digest(x), bank.labels, bank.hashes, fx, hints, seed]).encode()
    ).hexdigest()
    log, seen = [], set()

    def check():
        if cancel is not None and cancel():
            raise InterruptedError("Cancelled between offline trials.")

    check()
    for stage, candidate in _proposals(x, bank, fx, hints, seed, log):
        check()
        recipe = deepcopy(candidate)
        recipe["gain_db"] = 0
        if not any(recipe["fx"].get(k) for k in ("room", "delay", "chorus")):
            recipe["fx"] = {}
        key = _json(recipe)
        if key in seen:
            continue
        seen.add(key)
        i = len(log)
        row = dict(trial=i + 1, source=source, stage=stage, recipe=recipe, error=None)
        if i < len(resume):
            saved = deepcopy(resume[i])
            if (
                not isinstance(saved, dict)
                or saved.get("source") != source
                or saved.get("trial") != i + 1
                or saved.get("stage") != stage
                or not isinstance(saved.get("recipe"), dict)
                or dict(saved["recipe"], gain_db=0) != recipe
                or "error" not in saved
                or (
                    saved["error"] is not None
                    and (
                        type(saved["error"]) not in (int, float)
                        or not math.isfinite(saved["error"])
                    )
                )
            ):
                raise ValueError("The saved trials do not match this offline search.")
            _number(saved["recipe"].get("gain_db"), -120, 120, "Saved output trim")
            row = saved
        else:
            try:
                row["error"] = _evaluate(x, level, recipe, bank, objective)
            except (ArithmeticError, ValueError) as exc:
                row["reason"] = str(exc)
            if checkpoint is not None:
                checkpoint(deepcopy(row))
        log.append(row)
        if progress is not None:
            progress(f"Offline trial {i + 1}/{budget} · {stage}", (i + 1) / budget)
        check()
        if len(log) >= budget:
            break
    valid = _ranked(log)
    if not valid:
        raise ValueError("No usable offline trials. " + log[0].get("reason", "Check the audio."))
    return deepcopy(valid[0]["recipe"]), log
