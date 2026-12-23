"""Automatic AmpliTube chain search: amps, pedals, cabinets, two amp paths and effects.

Each amp path is rendered alone and without a cabinet. Cabinets and the balance of two
amps are then solved offline, so one plugin render answers many questions. The assembled
chain is rendered again before anything is chosen, and the saved preset is recalled and
compared control by control. Only the fitting passage drives choices.
"""

import hashlib
import json
import time
from copy import deepcopy
from xml.etree import ElementTree as ET

import numpy as np

import chain
import config
import rig
from audioio import db, wav
from config import SR, dump
from dsp import balance, clamp, convolve, design_ir, fit_curve, minimum_ir, rnd, score
from stereo import plugin_ir

GAIN = 0.01  # dB. A change has to help by more than this.
# A second amp always fits the search audio better. Keep it only when it is also this much
# closer on the half of the passage its cabinets never saw.
DUAL_GAIN = 0.10


class Spent(Exception):
    """The render budget is used up. Keep the best result so far."""


def _key(p):
    return json.dumps(p, sort_keys=True)


def _starts(kind, device):
    """Two or three musically different first settings, inside the saved range."""
    r = device["ranges"]
    at = lambda k, share: r[k][0] + share * (r[k][1] - r[k][0])
    wanted = dict(
        acoustic=[
            dict(Mix=0.5, Body=5, Top=6, BodyType="1", ABC="A"),
            dict(Mix=0.85, Body=4, Top=7, BodyType="2", ABC="B"),
        ],
        compressor=[{"Comp": 0.35}, {"Comp": 0.7}],
        eq=[
            dict(Band1600=1.3, Band3200=1.9, Band6400=1.9),
            dict(Band200=0.6, Band400=0.7, Band800=1.2),
        ],
        drive=[{"Drive": 0.08}, {"Drive": 0.35}],
    )[kind]
    if kind in ("compressor", "drive"):
        wanted = [{k: at(k, v) for k, v in row.items() if k in r} for row in wanted]
    choices = chain._CHOICES.get(kind, {})
    return [
        {
            k: v if k in choices else clamp(v, *r[k])
            for k, v in row.items()
            if k in r or (k in choices and k in device["attrib"])
        }
        for row in wanted
    ]


ORDER = dict(compressor=0, acoustic=1, eq=2, drive=3)
TWEAKS = dict(
    acoustic=("Mix", "Top", "Body", "Treble", "Bass"),
    compressor=("Comp", "Level"),
    eq=("Band3200", "Band1600", "Band6400", "Band400", "Band800", "Band200", "Band100"),
    drive=("Drive", "Tone", "Level", "Volume"),
)


def moves(p, palette, kinds, step=1.0):
    """Single, reversible changes to one amp path, most audible first."""
    out = []
    c = p["amp"]["controls"]

    def knob(k, d):
        if k not in c or isinstance(c[k], bool) or k in p["amp"].get("locked", ()):
            return
        v = round(clamp(c[k] + d * step, 0, 10), 3)
        if abs(v - c[k]) >= 0.05:
            q = deepcopy(p)
            q["amp"]["controls"][k] = v
            out.append((f"{k} {'up' if d > 0 else 'down'}", f"{k} {c[k]:g} to {v:g}", q))

    knob("gain", 1.7)
    knob("gain", -1.7)
    have = {d["kind"] for d in p["pedals"]}
    for kind in kinds:
        key = palette.kind(kind)
        if kind in have or step < 1 or key is None:
            continue
        for i, settings in enumerate(_starts(kind, palette.devices[key])):
            q = deepcopy(p)
            q["pedals"].append(palette.pedal(key, **settings))
            q["pedals"].sort(key=lambda d: -1 if d.get("fixed") else ORDER[d["kind"]])
            out.append((f"add {kind} {i}", f"add {kind}", q))
    for i, d in enumerate(p["pedals"]):
        if d.get("fixed"):
            continue
        device = palette.devices[d["device"]]
        for k in TWEAKS[d["kind"]]:
            if k not in device["ranges"]:
                continue
            lo, hi = device["ranges"][k]
            now = float(d["settings"].get(k, device["attrib"][k]))
            for sign in (1, -1):
                v = now * 1.6 ** (sign * step) if k.startswith("Band") else (
                    now + sign * 0.25 * step * (hi - lo)
                )
                v = round(clamp(v, lo, hi), 4)
                if abs(v - now) < 0.01 * (hi - lo):
                    continue
                q = deepcopy(p)
                q["pedals"][i]["settings"][k] = v
                word = "up" if sign > 0 else "down"
                out.append((f"{d['kind']} {k} {word}", f"{d['kind']} {k} {now:.3g} to {v:.3g}", q))
        for k, options in chain._CHOICES.get(d["kind"], {}).items():
            if k not in device["attrib"] or step < 0.5:
                continue
            now = d["settings"].get(k, device["attrib"][k])
            for v in options:
                if v != now:
                    q = deepcopy(p)
                    q["pedals"][i]["settings"][k] = v
                    out.append((f"{d['kind']} {k} {v}", f"{d['kind']} {k} {now} to {v}", q))
        q = deepcopy(p)
        del q["pedals"][i]
        out.append((f"remove {d['kind']}", f"remove {d['kind']}", q))
    if "comp" in c:
        q = deepcopy(p)
        q["amp"]["controls"]["comp"] = not c["comp"]
        out.append(("amp compressor", "amp compressor " + ("off" if c["comp"] else "on"), q))
    for k, d in (("presence", 1.8), ("mid", 1.6), ("volume", 1.7), ("master", 1.7),
                 ("bass", -1.6), ("treble", 1.6)):
        knob(k, d)
        knob(k, -d)
    return out


def narrow(irs, share):
    """Reduce left/right differences of fitted cabinets. The mono sum stays the same."""
    out = []
    for h in irs:
        if h.ndim == 1:
            out.append(h)
            continue
        m = h.mean(1, keepdims=True)
        out.append((m + share * (h - m)).astype(np.float32))
    return out


class Search:
    def __init__(self, s, host, palette, x, kinds, stereo):
        self.s, self.host, self.palette, self.x = s, host, palette, x
        self.kinds, self.stereo = kinds, stereo
        self.budget = int(s.opt("budget", 48))
        self.used = 0
        self.stages = []
        self.solos = {}
        self.rows = {}
        self.pairs = {}
        self.match = s.picks[0]
        self.trim = s.opt("trim", 0)
        self.strength = s.opt("strength", 0.85)
        self.width = s.opt("width", 1.0)
        self.fixed = getattr(palette, "fixed", [])
        self.imported = getattr(palette, "imported", None)
        self.folds = self._folds()

    def _folds(self):
        """Two halves of the fitting passage, to test every cabinet on audio it never saw."""
        s = self.s
        n = min(len(self.x), len(s.fit_ref))
        half = n // 2
        if half < SR:
            return []
        parts = []
        for a, b in ((0, half), (half, n)):
            ref = s.fit_ref[a:b]
            if ref.std() < 1e-6 or self.x[a:b].std() < 1e-6:
                return []
            d = s.desc(ref)
            d["spectrum"] = (np.array(d["spectrum"]) + s.pick_bias[0]).tolist()
            for k, v in (("attack_db", s.pick_bias[1]), ("tail_db", s.pick_bias[2])):
                if d["metrics"].get(k) is not None:
                    d["metrics"][k] += v
            m = self.match
            parts.append(
                dict(
                    a=a,
                    b=b,
                    ref=ref,
                    target=d,
                    match=m.part(a / SR, b / SR) if m is not None and m.usable else None,
                )
            )
        return [(parts[0], parts[1]), (parts[1], parts[0])]

    def judge(self, z, part):
        return self.s.blend(
            score(part["target"], self.s.desc(z), self.s.focus), part["match"], z
        )["error"]

    def crossed(self, row):
        """Error on the half each cabinet was not fitted to. Costs no renders."""
        if "crossed" not in row:
            errors = []
            for fit, test in self.folds:
                self.s.check_cancel()
                ys = [self.solo(p) for p in row["paths"]]
                a = [y[fit["a"] : fit["b"]] for y in ys]
                b = [y[test["a"] : test["b"]] for y in ys]
                if len(ys) == 1:
                    h, _ = self.cab(a[0], fold=fit)
                    z = convolve(b[0], h)
                else:
                    ha, hb, *_ = self.blend_paths(*a, fold=fit)
                    z = convolve(b[0], ha) + convolve(b[1], hb)
                errors.append(self.judge(z, test))
            row["crossed"] = rnd(np.mean(errors)) if errors else None
            row["halves"] = [rnd(e) for e in errors]
        return row["crossed"]

    # Records -----------------------------------------------------------------
    def log(self, stage, name, change, status, **more):
        fit = more.pop("fit", None)
        spec = more.pop("spec", None)
        row = dict(stage=stage, name=name, change=change, status=status, renders=self.used)
        if spec:
            row["settings"] = chain.outline(spec)
        if fit:
            row.update(error=fit["error"], components=fit["components"], picks=fit.get("picks", 0))
            self.s.trials.append(
                dict(name=name, phase=stage, params=dict(change=change, status=status), fit=fit)
            )
        row.update({k: v for k, v in more.items() if v is not None})
        self.stages.append(row)
        return row

    def progress(self, text, share):
        self.s.note(f"{text} · {self.used}/{self.budget} renders", 0.12 + 0.62 * share)

    # Renders -----------------------------------------------------------------
    def spend(self, r):
        if self.used >= self.budget:
            raise Spent
        self.used += 1
        y = self.host.render(self.x, r)
        if rig.gain_only(self.x, y):
            raise rig.Rejected("Only the DI level changed. A device may be bypassed.")
        return y

    def solo(self, p):
        """One amp path without cabinet or effects. Every setting is rendered once."""
        key = _key(p)
        if key not in self.solos:
            r = chain.build(dict(paths=[p], input_db=self.trim), self.palette, solo=0)
            y = self.spend(r)
            same = np.allclose(y[:, 0], y[:, -1], atol=1e-6)
            self.solos[key] = y[:, :1].copy() if same else y
        return self.solos[key]

    # Offline cabinets --------------------------------------------------------
    def cab(self, y, fold=None):
        ref, target = (fold["ref"], fold["target"]) if fold else (self.s.fit_ref, self.s.training)
        tilt = self.s.opt("tilt", 0)
        from precision import fit_cabinet

        if self.imported is not None:
            h, info = self.imported, dict(imported=True)
        elif self.stereo:
            from stereo import design_pair

            h, info = design_pair(ref, y, self.strength, True, tilt, self.width, target)
        else:
            have = dict(spectrum=balance(y))
            h, curve = design_ir(target, have, self.strength, True, tilt)
            info = dict(average=curve)
        if self.s.r.get("harmonic_ir") or self.s.r.get("ir_bands"):
            (h,) = fit_cabinet(self.s, [y], [h], info, self.strength, fold)
        return plugin_ir(h), info

    def blend_paths(self, a, b, fold=None):
        from stereo import design_paths

        ref, target, match = (
            (fold["ref"], fold["target"], fold["match"])
            if fold
            else (self.s.fit_ref, self.s.training, self.match)
        )
        ha, hb, y, info = design_paths(
            ref,
            a,
            b,
            match,
            min(1.0, self.strength / 0.85),
            self.s.opt("tilt", 0),
            self.width if self.stereo else 0.0,
            target,
        )
        if not self.stereo:
            ha, hb = ha.mean(1), hb.mean(1)
        if self.s.r.get("harmonic_ir") or self.s.r.get("ir_bands"):
            from precision import fit_cabinet

            ha, hb = fit_cabinet(self.s, [a, b], [ha, hb], info, self.strength, fold)
            y = convolve(a, ha) + convolve(b, hb)
        return ha, hb, y, info

    def one(self, p):
        """Predicted fit of a single amp path with its own cabinet."""
        key = _key(p)
        if key not in self.rows:
            y = self.solo(p)
            h, info = self.cab(y)
            fit = self.s.objective(convolve(y, h))
            self.rows[key] = dict(error=fit["error"], fit=fit, paths=[p], irs=[h], info=info)
        return self.rows[key]

    def two(self, a, b):
        """Predicted fit of two paths, with the split between them solved per band."""
        key = _key([a, b])
        if key not in self.pairs:
            ya, yb = self.solo(a), self.solo(b)
            self.s.check_cancel()
            ha, hb, y, info = self.blend_paths(ya, yb)
            fit = self.s.objective(y)
            self.pairs[key] = dict(
                error=fit["error"], fit=fit, paths=[a, b], irs=[ha, hb], info=info
            )
        return self.pairs[key]

    def spec(self, state, output=0.0):
        return dict(
            paths=state["paths"],
            input_db=self.trim,
            output_db=output,
            cab_db=[-11.5, -11.5],
            fx=state.get("fx") or {},
        )

    def name(self, state):
        return " + ".join(p["amp"]["name"] for p in state["paths"])

    def whole(self, state):
        """Render the assembled chain. This is the only score that can win."""
        r = chain.build(self.spec(state), self.palette, state["irs"])
        y = self.spend(r)
        fit = self.s.objective(y)
        return dict(state, error=fit["error"], fit=fit, audio=y)

    # Stages ------------------------------------------------------------------
    def screen(self, amps):
        """Every amp at its starting setting, each with the best cabinet for it."""
        out = []
        most = max(1, self.budget // 2)
        for i, amp in enumerate(amps):
            p = chain.path(amp, self.fixed)
            if i >= most:
                reason = "Budget. Raise it to test."
                self.log("amps", amp["name"], "start", "skipped", reason=reason)
                continue
            self.progress("Testing " + amp["name"], 0.25 * i / len(amps))
            try:
                row = self.one(p)
            except (rig.Rejected, ValueError) as exc:
                self.log("amps", amp["name"], "start", "failed", reason=str(exc))
                self.s.excluded.append(dict(name=amp["name"], stage="amps", reason=str(exc)))
                continue
            except Spent:
                break
            out.append(row)
            self.log(
                "amps",
                amp["name"],
                "start",
                "accepted",
                fit=row["fit"],
                spec=self.spec(row),
                source="cabless render with an offline cabinet",
            )
        out.sort(key=lambda r: r["error"])
        for row in out[3:]:
            for log in self.stages:
                if log["name"] == self.name(row) and log["status"] == "accepted":
                    log.update(status="rejected", reason="Three other amps fit more closely.")
        return out

    def climb(self, stage, start, evaluate, options, until, guard=None):
        """Greedy search with momentum and shrinking steps, shared by every stage.

        guard returns an error on audio a change was not fitted to. A change that only
        helps the passage it was fitted to is rejected.
        """
        best, step, last = start, 1.0, None
        tried = set()
        while self.used < until and step > 0.2:
            queue = [m for m in options(best, step) if (m[0], step, _key(m[2])) not in tried]
            if not queue:
                step *= 0.55
                continue
            queue.sort(key=lambda m: m[0] != last)
            word, change, candidate = queue[0]
            tried.add((word, step, _key(candidate)))
            self.s.check_cancel()
            name = self.name(best)
            self.progress(f"{stage.title()} · {change}", self.used / max(1, self.budget))
            try:
                row = evaluate(best, candidate)
            except Spent:
                break
            except (rig.Rejected, ValueError) as exc:
                self.log(stage, name, change, "failed", reason=str(exc))
                continue
            better = row["error"] + GAIN < best["error"]
            # Removing a device that does nothing is an improvement too.
            simpler = word.startswith("remove") and row["error"] <= best["error"] + GAIN
            unsure = None
            if better and guard:
                old, new = guard(best), guard(row)
                if None not in (old, new) and new > old:
                    better, unsure = False, new - old
            ok = better or simpler
            self.log(
                stage,
                name,
                change,
                "accepted" if ok else "rejected",
                fit=row["fit"],
                spec=self.spec(row),
                previous_error=best["error"],
                crossed_error=row.get("crossed"),
                reason=None
                if better
                else "Simpler and equally close."
                if simpler
                else f"Closer here, but {unsure:+.3f} dB on the other half of the passage."
                if unsure is not None
                else f"No improvement ({row['error'] - best['error']:+.3f} dB).",
            )
            if ok:
                best, last = row, word
            elif word == last:
                last = None
        return best

    def tune(self, starts, until):
        """Pedals and amp controls for the leading amps."""
        out = []
        for i, row in enumerate(starts):
            share = self.used + (until - self.used) // (len(starts) - i)
            out.append(
                self.climb(
                    "pedals and controls",
                    row,
                    lambda best, p: self.one(p),
                    lambda best, step: moves(best["paths"][0], self.palette, self.kinds, step),
                    share,
                    self.crossed,
                )
            )
        return sorted(out, key=lambda r: (r.get("crossed") or 0) + r["error"])

    def pool(self, limit=7):
        """Different sounding paths already rendered. Pairs of these cost no renders."""
        rows = sorted(self.rows.values(), key=lambda r: r["error"])
        chosen = rows[:3]
        kinds = lambda r: {d["kind"] for d in r["paths"][0]["pedals"]}
        gain = lambda r: r["paths"][0]["amp"]["controls"].get("gain", 5)
        for test in (
            *[lambda r, a=a: r["paths"][0]["amp"]["id"] == a
              for a in dict.fromkeys(r["paths"][0]["amp"]["id"] for r in rows)][:4],
            lambda r: "acoustic" in kinds(r),
            lambda r: not kinds(r),
            lambda r: "drive" in kinds(r),
        ):
            chosen += [r for r in rows if test(r)][:1]
        chosen += [min(rows, key=gain), max(rows, key=gain)]
        unique = {_key(r["paths"][0]): r for r in chosen}
        return list(unique.values())[:limit]

    def pair(self, until):
        rows = self.pool()
        couples = [(a, b) for i, a in enumerate(rows) for b in rows[i + 1 :]]
        if self.match is not None and self.match.usable:
            # Rank every couple on pick data first. Design cabinets for the best few only.
            from stereo import pair_error
            from strings import cells

            known = {
                id(r): cells(self.solo(r["paths"][0]), self.match.times) for r in rows
            }
            couples.sort(key=lambda v: pair_error(self.match, known[id(v[0])], known[id(v[1])]))
        found = []
        for a, b in couples[:6]:
            self.s.check_cancel()
            self.progress("Blending two amps", 0.5)
            try:
                found.append(self.two(a["paths"][0], b["paths"][0]))
            except (rig.Rejected, ValueError) as exc:
                name = " + ".join(r["paths"][0]["amp"]["name"] for r in (a, b))
                self.log("two amps", name, "blend", "failed", reason=str(exc))
        if not found:
            return None
        found.sort(key=lambda r: r["error"])
        found = sorted(found, key=lambda r: (self.crossed(r) or 0) + r["error"])
        for k, row in enumerate(found):
            self.log(
                "two amps",
                self.name(row),
                "blend",
                "accepted" if not k else "rejected",
                fit=row["fit"],
                spec=self.spec(row),
                crossed_error=row.get("crossed"),
                blend={v: row["info"][v] for v in ("basis", "phase", "share_a")},
                reason=None if not k else "Another pair fits more closely.",
            )

        def options(best, step):
            out = []
            sides = [moves(p, self.palette, self.kinds, step) for p in best["paths"]]
            # Alternate between the paths so both improve together.
            for n in range(max(map(len, sides))):
                for side in (1, 0):
                    if n < len(sides[side]):
                        word, change, p = sides[side][n]
                        both = list(best["paths"])
                        both[side] = p
                        out.append((f"{word} {'AB'[side]}", f"amp {'AB'[side]} · {change}", both))
            return out

        return self.climb(
            "two amps", found[0], lambda best, v: self.two(*v), options, until, self.crossed
        )

    def assemble(self, state, stage="complete chain"):
        """Check the offline prediction against the real chain."""
        state = dict(state, fx=dict(self.s.fx) if self.s.fx else {}, predicted=state["error"])
        row = self.whole(state)
        gap = row["error"] - state["predicted"]
        self.log(
            stage,
            self.name(row),
            "assemble",
            "accepted",
            fit=row["fit"],
            spec=self.spec(row),
            predicted_error=state["predicted"],
            prediction_gap_db=rnd(gap),
            source="complete chain render",
        )
        return row

    def joint(self, state, until):
        """Effects, cabinets, balance, pedals and amps, judged on the complete chain."""
        locked = set(self.s.r)

        def residual(audio, target):
            return minimum_ir(
                fit_curve(np.array(target["spectrum"]) - balance(audio), 0.7, False)
            )

        def helps(best):
            """Would a correction learned on one half also help the other?"""
            y = best["audio"]
            before, after = [], []
            for fit, test in self.folds:
                g = residual(y[fit["a"] : fit["b"]], fit["target"])
                z = y[test["a"] : test["b"]]
                before.append(self.judge(z, test))
                after.append(self.judge(convolve(z, g), test))
            return not before or np.mean(after) < np.mean(before)

        def correct(best):
            g = residual(best["audio"], self.s.training)
            irs = [convolve(np.pad(h, ((0, 0),) * h.ndim), g) for h in best["irs"]]
            peak = max(np.max(abs(h)) for h in irs)
            return [plugin_ir(h * min(1.0, 0.88 / peak)) for h in irs]

        def options(best, step):
            out = []
            add = lambda word, change, **v: out.append((word, change, dict(v)))
            if "helps" not in best:
                best["helps"] = (
                    self.imported is None and not self.s.r.get("ir_bands") and helps(best)
                )
            if best["helps"]:
                add("cabinet", "correct the cabinets from the real chain", correct=best["error"])
            fx = best.get("fx") or {}
            for k, lo, hi in (("room", 0, 35), ("delay", 0, 35), ("decay", 0.3, 6),
                              ("feedback", 0, 65), ("chorus", 0, 6)):
                if not fx or k in locked or (not fx.get(k) and k in ("decay", "feedback")):
                    continue
                for sign in (-1, 1):
                    v = rnd(clamp(fx.get(k, 0) * 1.45 ** (sign * step)
                                  or (3.0 * step if sign > 0 else 0), lo, hi))
                    if abs(v - fx.get(k, 0)) > 0.02:
                        word = "up" if sign > 0 else "down"
                        add(f"{k} {word}", f"{k} {fx.get(k, 0):g} to {v:g}", fx=dict(fx, **{k: v}))
            if len(best["paths"]) == 2:
                for d in (1.6, -1.6):
                    add(f"balance {d > 0}", f"amp B {d * step:+.1f} dB", balance=d * step)
                add("polarity", "invert amp B", flip=True)
            for i, p in enumerate(best["paths"]):
                for word, change, q in moves(p, self.palette, self.kinds, 0.6 * step)[:14]:
                    paths = list(best["paths"])
                    paths[i] = q
                    add(f"{word} {'AB'[i]}", f"amp {'AB'[i]} · {change}", paths=paths)
            return out

        def evaluate(best, v):
            state = {k: v for k, v in best.items() if k != "helps"}
            state.update({k: v[k] for k in ("paths", "fx") if k in v})
            irs = list(best["irs"])
            if "correct" in v:
                irs = correct(best)
            if "balance" in v:
                irs[1] = irs[1] * 10 ** (v["balance"] / 20)
                peak = max(np.max(abs(h)) for h in irs)
                irs = [h * min(1.0, 0.88 / peak) for h in irs]
            if "flip" in v:
                irs[1] = -irs[1]
            return self.whole(dict(state, irs=irs))

        return self.climb("everything together", state, evaluate, options, until)

    def mono(self, state):
        """Keep the guitar audible on one speaker. Uses the least narrowing that works."""
        from stereo import compatibility

        before = compatibility(state["audio"])
        report = dict(before={k: before[k] for k in ("verdict", "safe", "loss_db", "issues")},
                      corrected=False)
        state = dict(state, mono=report)
        best = None
        if (
            getattr(self, "imported", None) is not None
            or before["safe"]
            or self.s.r.get("mono_safe") is False
            or not self.stereo
        ):
            return state
        for share in (0.7, 0.45, 0.2, 0.0):
            trial = dict(state, irs=narrow(state["irs"], share))
            r = chain.build(self.spec(trial), self.palette, trial["irs"])
            try:
                y = self.host.render(self.x, r)
                after = compatibility(y)
                fit = self.s.objective(y)
            except (rig.Rejected, ValueError) as exc:
                # A failed repair must not cost the chain that already works.
                self.log("mono", self.name(state), f"cabinet width {share:.0%}", "failed",
                         reason=str(exc))
                continue
            good = after["safe"]
            self.log(
                "mono", self.name(state), f"cabinet width {share:.0%}",
                "accepted" if good else "rejected", fit=fit,
                reason=None if good else "Cancellation remains.",
                mono_loss_db=after["loss_db"],
            )
            if good or best is None or after["loss_db"] > best[0] + 0.5:
                best = after["loss_db"], share, after, dict(
                    trial, error=fit["error"], fit=fit, audio=y
                )
            if good:
                break
        if best is None:
            self.s.warnings.append("The mono correction could not be rendered. Check it by ear.")
            return state
        loss, share, after, trial = best
        if not after["safe"]:
            # The rack effects can be wide on their own. Keep a clear improvement at least.
            self.s.warnings.append(
                "Some mono cancellation comes from the amp or effects, not the cabinet."
            )
            if loss < before["loss_db"] + 1:
                return state
        report.update(
            corrected=True,
            width_kept=share,
            after={k: after[k] for k in ("verdict", "safe", "loss_db", "issues")},
        )
        return dict(trial, mono=report)


def second_amp(single, double):
    """Does the second amp earn its complexity? Returns the decision and the reason."""
    a, b = (v.get("crossed") or v["error"] for v in (single, double))
    gain = 1 - b / max(a, 1e-9)
    if double["error"] > single["error"]:
        return False, "One amp fits the search passage at least as closely."
    if gain < DUAL_GAIN:
        return False, (
            f"On audio the cabinets were not fitted to, two amps are {100 * gain:.0f}% closer. "
            f"{100 * DUAL_GAIN:.0f}% is needed."
        )
    return True, f"Two amps are {100 * gain:.0f}% closer on audio the cabinets were not fitted to."


def confidence(final, baseline, state, picks):
    """A plain verdict with its reasons. Based on reserved audio wherever it exists."""
    good, bad = [], []
    held, fit = final.get("held"), final.get("fit")
    if held is None:
        bad.append("No reserved passage. The result is only checked on the audio it was fitted to.")
    else:
        if baseline and baseline.get("held"):
            d = baseline["held"]["error"] - held["error"]
            (good if d > 0.05 else bad).append(
                f"Reserved passage is {abs(d):.2f} dB {'closer' if d > 0 else 'further away'} "
                "than the starting rig."
            )
        gap = held["error"] - fit["error"]
        (bad if gap > 1 else good).append(f"Reserved error is {gap:+.2f} dB against the fit.")
    gap = state["error"] - state.get("predicted", state["error"])
    if gap > 0.6:
        bad.append("The complete chain differs from the separate amp renders.")
    if picks is not None and picks.usable:
        good.append(f"{len(picks.match['pairs'])} picks were compared one by one.")
    else:
        bad.append("Individual picks could not be paired. The score uses the whole phrase.")
    worse = held is None or (
        baseline and baseline.get("held") and held["error"] > baseline["held"]["error"]
    )
    level = "low" if worse or len(bad) > 2 else "high" if not bad else "medium"
    return dict(level=level, supports=good, limits=bad)


def candidates(s, palette, support):
    """Selected TONEX models and AmpliTube amps, with reasons for everything skipped."""
    import native

    out, unsupported = [], []
    wanted = list(dict.fromkeys(s.r.get("models", [])))
    models = {m["id"]: m for m in native.catalog(amps=True)} if wanted else {}
    base = dict(gain=s.opt("gain", 4.5))
    for key in wanted:
        m = models.get(key)
        if m is None or m["target"] not in (1, 2, 3, 4):
            reason = "Missing or incompatible TONEX amp model."
            unsupported.append(dict(kind="amp", name=str(key), reason=reason))
            s.excluded.append(dict(name=str(key), reason=reason))
        else:
            out.append(chain.tonex(m, **base))
    names = s.r.get("amps", [])
    if names == ["auto"]:
        names = list(palette.amps)[:6]
    for key in names:
        if key in palette.amps:
            amp = chain.native(palette, key)
            if "gain" in s.r and "gain" in amp["controls"]:
                amp["controls"]["gain"] = s.r["gain"]
            locked = s.r.get("amp_controls", {}).get(key, {})
            if locked:
                from refinement import editable, numeric

                device = palette.amps[key]
                fields = device["attrib"]
                amp["locked"] = []
                for field, value in locked.items():
                    if (
                        field not in fields
                        or not editable(field, fields[field])
                        or not numeric(value)
                    ):
                        raise ValueError(f"{key} has no editable numeric control {field}.")
                    for knob, name in device["controls"].items():
                        if name == field:
                            if not 0 <= value <= 10:
                                raise ValueError(f"{field} must be between 0 and 10.")
                            amp["controls"][knob] = value
                            amp["locked"].append(knob)
                    fields[field] = str(value)
                amp["parameters"] = locked
            out.append(amp)
        else:
            import difflib

            near = difflib.get_close_matches(key, palette.amps, 3, 0.4)
            reason = "No saved preset contains this amp." + (
                " Similar: " + ", ".join(near) + "." if near else ""
            )
            unsupported.append(dict(kind="amp", name=key, reason=reason))
            s.excluded.append(dict(name=key, reason=reason))
    kinds = []
    for kind in s.r.get("pedals", chain.PEDALS):
        if support[kind]["available"]:
            kinds.append(kind)
        else:
            unsupported.append(dict(kind="pedal", name=kind, reason=support[kind]["reason"]))
    return out, kinds, unsupported


def export(s, host, search, state, index, label):
    """Set headroom, save, recall the exact file and verify it. Returns the new clip."""
    title, pickup = s.result["title"], s.r.get("pickup", "Neck")
    build = lambda out: chain.build(
        search.spec(state, out), search.palette, state["irs"], title, pickup
    )
    z = host.render(s.di, build(0.0))
    output = rnd(clamp(-6 - float(db(np.max(abs(z)))), -40, 9))
    name = f"ToneLab-{index:02}.at5p"
    tmp = s.folder / (name + ".tmp")
    try:
        rig.save_preset(build(output), tmp)
        preset = tmp.read_bytes()
        z = host.stable(s.di, ET.fromstring(preset), ceiling=0.94)
        if rig.gain_only(s.di, z):
            raise rig.Rejected("Final recall only changed the DI level.")
        s.objective(s.split(z)[0])
        tmp.replace(s.folder / name)
    finally:
        tmp.unlink(missing_ok=True)
    clip = s.add(label + " · " + search.name(state), z, preset=name)
    outline = chain.outline(search.spec(state, output))
    digest = hashlib.sha256(preset).hexdigest()
    clip.update(verified=True, digest=digest, chain=outline, selection_error=state["error"])
    clip["mono_check"] = state.get("mono")
    if state.get("info", {}).get("harmonics"):
        clip["harmonics"] = state["info"]["harmonics"]
        if clip["harmonics"].get("reason"):
            s.warnings.append(clip["harmonics"]["reason"])
    for letter, h in zip("AB", state["irs"], strict=False):
        file = f"Cabinet-{index:02}{letter if len(state['irs']) == 2 else ''}.wav"
        wav(s.folder / file, h, True)
        clip["ir" if letter == "A" else "ir_b"] = file
    clip.update(s.evaluate(z))
    dump(
        s.folder / f"Chain-{index:02}.json",
        dict(preset=name, digest=digest, chain=outline, cabinet=state.get("info")),
    )
    return clip


def run_chain(s):
    palette = chain.Palette(config.PRESETS)
    support = palette.support()
    layout = s.r["chain"]
    amps, kinds, unsupported = candidates(s, palette, support)
    palette.fixed = []
    for row in s.r.get("fixed_pedals", []):
        device = row["device"]
        if device not in palette.devices:
            device = next(
                (name for name, saved in palette.devices.items() if saved["id"] == device), device
            )
        if device not in palette.devices or palette.devices[device]["kind"] not in chain.PEDALS:
            raise ValueError(f"Unknown pedal device {device}.")
        palette.fixed.append(
            dict(
                palette.pedal(device, **row.get("settings", {})),
                fixed=True,
                model_id=palette.devices[device]["id"],
            )
        )
    if s.r.get("cabinet_ir"):
        from refinement import load_ir

        palette.imported = load_ir(s.r["cabinet_ir"])
    report = s.result["chain"] = dict(
        requested=layout,
        support=support,
        unsupported=unsupported,
        stages=[],
        budget=int(s.opt("budget", 48)),
        renders_used=0,
        selected=None,
        alternatives=[],
    )
    asked = layout == "dual"
    second = report["second_amp"] = dict(
        used=False, reason="Not requested." if layout == "single" else "No amp passed."
    )
    s.result.update(verified_presets=0, plugin_passes=0)
    if not amps:
        s.warnings.append(
            "No usable amps were selected. Add models or amps. AmpliTube was not opened."
        )
        return
    want_dual = layout in ("dual", "auto")
    if want_dual and not support["dual"]["available"]:
        reason = support["dual"]["reason"]
        if layout == "dual":
            raise ValueError("Two amp paths are not available. " + reason)
        unsupported.append(dict(kind="layout", name="dual", reason=reason))
        want_dual = False
    s.target()
    x = s.split(s.di)[0]
    if x.std() < 1e-6:
        raise ValueError("No active DI in the fitting passage. Adjust DI start.")
    ref = s.fit_ref
    wide = ref.ndim == 2 and ref.shape[1] == 2 and not np.allclose(ref[:, 0], ref[:, 1], atol=1e-4)
    stereo = bool(s.r.get("stereo_ir", wide))
    report["stereo_cabinet"] = stereo
    s.note("Opening AmpliTube offline. A cold start can take several minutes.", 0.09)
    t = time.perf_counter()
    host = s.open_host()
    s.timings["plugin_init_s"] = rnd(time.perf_counter() - t)
    t = time.perf_counter()
    search = Search(s, host, palette, x, kinds, stereo)
    report["stages"] = search.stages
    B = search.budget

    first = search.screen(amps)
    if not first:
        s.result["plugin_passes"] = host.n
        s.warnings.append("No amp passed. No preset was created. See the excluded list.")
        return
    start = first[0]
    singles = search.tune(first[: 3 if want_dual and B >= 30 else 2], round(B * 0.55))
    search.crossed(singles[0])
    contenders = [("Single amp", singles[0])]
    if want_dual:
        double = None
        try:
            double = search.pair(round(B * 0.75))
            reason = "No two amp settings could be blended. Add a contrasting amp or model."
        except Spent:
            reason = "The render budget ran out before two amps could be blended. Raise it."
        except (rig.Rejected, ValueError) as exc:
            reason = "Two amps could not be blended. " + str(exc)
        if double:
            contenders.append(("Two amps", double))
            if asked:
                # The requested layout gets the remaining budget first.
                contenders.reverse()
        else:
            second["reason"] = reason
            search.log("two amps", search.name(singles[0]), "blend", "failed", reason=reason)
    elif layout == "auto":
        second["reason"] = support["dual"]["reason"]
    done = []
    for i, (label, row) in enumerate(contenders):
        try:
            state = search.assemble(row)
            share = search.used + (B - search.used) // (len(contenders) - i)
            state = search.joint(state, share)
            done.append((label, search.mono(state)))
        except Spent:
            reason = "The render budget ran out before this chain was assembled. Raise it."
            search.log("complete chain", search.name(row), "assemble", "failed", reason=reason)
            s.warnings.append(label + " was not assembled. Raise the budget.")
            if label == "Two amps":
                second["reason"] = reason
        except (rig.Rejected, ValueError) as exc:
            search.log("complete chain", search.name(row), "assemble", "failed", reason=str(exc))
            s.excluded.append(dict(name=search.name(row), stage="chain", reason=str(exc)))
            if label == "Two amps":
                second["reason"] = "The two-amp chain failed when assembled. " + str(exc)
    report["two_fold_error"] = {k: row.get("crossed") for k, row in contenders}
    if not asked:
        if len(done) == 2:
            keep, reason = second_amp(done[0][1], done[1][1])
            search.log(
                "one or two amps",
                search.name(done[1][1]),
                "keep the second amp",
                "accepted" if keep else "rejected",
                fit=done[1][1]["fit"],
                previous_error=done[0][1]["error"],
                crossed_error=done[1][1].get("crossed"),
                previous_crossed_error=done[0][1].get("crossed"),
                reason=reason,
            )
            second["reason"] = reason
            if keep:
                done.reverse()
    s.timings["chain_search_s"] = rnd(time.perf_counter() - t)
    report["renders_used"] = search.used

    # Reserved audio is rendered only now, first for the rig before any optimization.
    s.note("Rendering the starting rig", 0.8)
    baseline = None
    try:
        y = host.stable(s.di, chain.build(search.spec(start), palette, start["irs"]))
        baseline = s.add("Starting rig · " + search.name(start), y, "baseline")
        baseline.update(s.evaluate(y))
    except (rig.Rejected, ValueError) as exc:
        s.warnings.append("Starting rig unavailable. " + str(exc))
    clips = []
    for i, (label, state) in enumerate(done, 1):
        s.note("Checking preset recall · " + label, 0.84 + 0.05 * i)
        try:
            shown = "Alternative · single amp" if asked and label == "Single amp" else label
            clip = export(s, host, search, state, i, shown)
            clip["confidence"] = confidence(clip, baseline, state, search.match)
            clip["layout"] = "dual" if label == "Two amps" else "single"
            clips.append(clip)
        except (rig.Rejected, ValueError) as exc:
            search.log("preset", search.name(state), "recall", "failed", reason=str(exc))
            s.excluded.append(
                dict(name=search.name(state), stage="preset", reason="Final preset · " + str(exc))
            )
            if label == "Two amps":
                second["reason"] = "The two-amp preset failed its final recall. " + str(exc)
    s.result.update(verified_presets=len(clips), plugin_passes=host.n)
    # An explicit two-amp request is never answered with one amp. That result stays separate.
    best = next((c for c in clips if not asked or c["layout"] == "dual"), None)
    second["used"] = best is not None and best["layout"] == "dual"
    if asked and second["used"]:
        second["reason"] = "Requested."
    row = lambda c: dict(
        name=c["name"],
        status="starting rig" if c is baseline else "selected" if c is best else "alternative",
        layout=c.get("layout", "single"),
        file=c["file"],
        preset=c.get("preset"),
        fit=(c.get("fit") or {}).get("error"),
        held=(c.get("held") or {}).get("error"),
        picks_held=((c.get("strings") or {}).get("held") or {}).get("error"),
        mono_loss_db=(c.get("mono") or {}).get("loss_db", 0.0),
    )
    report["comparison"] = [row(c) for c in ([baseline] if baseline else []) + clips]
    report["alternatives"] = [
        dict(
            file=c["file"],
            name=c["name"],
            layout=c["layout"],
            preset=c["preset"],
            confidence=c["confidence"],
            settings=c["chain"],
        )
        for c in clips
        if c is not best
    ]
    if asked and not best:
        s.warnings.append(
            f"No two-amp chain was selected. {second['reason']} "
            + (
                f"{clips[0]['file']} is a verified single-amp alternative, not the requested "
                "layout."
                if clips
                else "Compare the starting rig."
            )
        )
    elif not clips:
        s.warnings.append("No chain passed preset verification. Compare the starting rig.")
    if not best:
        return
    report.update(selected=best["file"], confidence=best["confidence"], settings=best["chain"])
    if baseline and best.get("held") and baseline.get("held"):
        if best["held"]["error"] > baseline["held"]["error"] + 0.005:
            s.warnings.append(
                "The optimized chain lost to the starting rig on the reserved passage. "
                "Compare both by ear."
            )
    s.result["ir_usage"] = (
        "The fitted cabinets are embedded in the preset. The WAV copies are for other hosts."
    )
