"""New jobs and options through the real session engine. All audio is generated."""

import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import soundfile as sf

import app
import engine
import options
import pitch
import stereo
import strings
from config import SR
from dsp import convolve
from tests import synthetic as syn
from tests.test_resilience import Isolated


class Tuning(Isolated):
    def test_pitch_job_keeps_time_and_reports_it(self):
        x, truth = syn.arpeggio(20, 0.28, 3)
        folder, r = self.job("pitch", 12, wet=[self.save("Take", x)], semitones=1)
        clip = r["clips"][-1]
        self.assertTrue(r["pitch"]["passed"])
        self.assertEqual(clip["pitch"]["semitones"], 1)
        y = sf.read(folder / clip["file"], dtype="float32")[0]
        times = np.array([p["time"] for p in strings.picks(y)])
        for t in (truth[0], truth[len(truth) // 2], truth[-1]):
            self.assertLess(np.min(abs(times - t)), 0.02)
        self.assertEqual(app.report(folder)["task"], "pitch")

    def test_pitch_job_detects_the_difference_to_a_reference(self):
        ref, _ = syn.arpeggio(20, 0.28, 3)
        x, _ = syn.arpeggio(20, 0.28, 4, shift=-1)
        job = dict(wet=[self.save("Low", x)], reference=self.save("Record", ref))
        _, r = self.job("pitch", 12, **job)
        self.assertEqual(r["clips"][-1]["pitch"]["semitones"], 1)
        self.assertGreater(r["clips"][-1]["pitch"]["detected"]["confidence"], 0.5)
        noise = np.random.default_rng(2).standard_normal(6 * SR).astype("float32") * 0.1
        with self.assertRaisesRegex(ValueError, "Set semitones yourself"):
            self.job("pitch", 12, **dict(job, wet=[self.save("Noise", noise)]))

    def test_reference_shift_fits_in_the_tuning_of_the_take(self):
        ref, _ = syn.arpeggio(26, 0.27, 3)
        x, _ = syn.arpeggio(26, 0.27, 3, shift=-1, bright=0.2)
        job = dict(reference=self.save("Record", ref), wet=[self.save("Low", x)], seconds=8)
        _, plain = self.job("match", **job)
        self.assertTrue(any("reference_shift=-1" in w for w in plain["warnings"]))
        _, r = self.job("match", **job, reference_shift=-1)
        self.assertTrue(r["reference_shift"]["passed"], r["reference_shift"]["problems"])
        self.assertAlmostEqual(r["strings"]["transpose_st"], 0, delta=0.2)
        self.assertFalse(any("reference_shift=" in w for w in r["warnings"]))


class Passages(Isolated):
    """A tuned reference may not carry reserved audio into the fitting audio."""

    # Unordered roles, a long gap, a very short gap, touching passages and other take offsets.
    layouts = {
        "fit then held": [("fit", 0, 2.5, 0.4), ("held", 2.5, 1.5, 3.5)],
        "held first": [("held", 0.2, 1.2, 4.1), ("fit", 1.45, 2, 0.1), ("held", 5, 1, 2.5)],
        "split fit": [("fit", 4, 1.5, 0), ("held", 2, 1.2, 2), ("fit", 0.5, 1, 4)],
    }

    def spec(self, rows):
        return [
            dict(name=f"P{i}", role=role, start=a, seconds=n, take_start=t)
            for i, (role, a, n, t) in enumerate(rows)
        ]

    def tuned(self, ref, passages):
        from alignment import regions

        s = engine.Session(
            dict(task="ir", reference=self.p, wet=[self.p], seconds=6.5, reference_shift=-1,
                 **(dict(passages=passages) if passages else {})),
            engine.folder_new(), lambda *a: None,
        )  # fmt: skip
        s.setup_studio()
        s.ref = ref.copy()
        # Measuring every pick takes most of the time. The whole job below keeps it.
        with patch.object(pitch, "check", return_value=dict(passed=True, problems=[])):
            s.tune_reference()
        self.assertEqual(s.ref.shape, ref.shape)
        if passages:
            s.passages = regions(passages, len(ref))
            return s, *s.partition(s.ref, "start")
        return s, *s.split(s.ref)

    def changed(self, ref, ranges):
        """The same recording with completely different audio in these ranges."""
        other = ref.copy()
        rng = np.random.default_rng(8)
        for a, b in ranges:
            a, b = round(a * SR), round(b * SR)
            other[a:b] = (0.7 * rng.standard_normal(other[a:b].shape)).astype("float32")
        return other

    def isolated(self, name):
        x, _ = syn.arpeggio(24, 0.27, 3)
        ref = x[: round(6.5 * SR), None]
        rows = self.layouts[name]
        passages = self.spec(rows)
        used = {k: [(a, a + n) for role, a, n, _ in rows if role == k] for k in ("fit", "held")}
        edges = [0, *sorted(v for r in (*used["fit"], *used["held"]) for v in r), 6.5]
        gaps = [(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True) if b > a]
        _, fit, held = self.tuned(ref, passages)
        with self.subTest(changed="held"):
            _, same, other = self.tuned(self.changed(ref, used["held"]), passages)
            np.testing.assert_array_equal(fit, same)
            self.assertGreater(abs(held - other).max(), 0.1)
        with self.subTest(changed="fit"):
            _, other, same = self.tuned(self.changed(ref, used["fit"]), passages)
            np.testing.assert_array_equal(held, same)
            self.assertGreater(abs(fit - other).max(), 0.1)
        with self.subTest(changed="gaps"):
            _, *same = self.tuned(self.changed(ref, gaps), passages)
            np.testing.assert_array_equal(fit, same[0])
            np.testing.assert_array_equal(held, same[1])
        # Takes keep their own offsets, so these may not matter for the reference.
        with self.subTest(changed="take offsets"):
            plain = [{k: v for k, v in p.items() if k != "take_start"} for p in passages]
            _, *same = self.tuned(ref, plain)
            np.testing.assert_array_equal(fit, same[0])
            np.testing.assert_array_equal(held, same[1])

    def test_a_passage_never_reaches_the_one_it_touches(self):
        self.isolated("fit then held")

    def test_a_short_gap_and_reserved_audio_first_stay_separate(self):
        self.isolated("held first")

    def test_several_fitting_passages_in_any_order_stay_separate(self):
        self.isolated("split fit")

    def test_default_reserved_ending_stays_separate(self):
        x, _ = syn.arpeggio(24, 0.27, 3)
        ref = x[: round(6.5 * SR), None]
        s, fit, held = self.tuned(ref, None)
        cut = len(fit) / SR
        _, same, other = self.tuned(self.changed(ref, [(cut, 6.5)]), None)
        np.testing.assert_array_equal(fit, same)
        self.assertGreater(abs(held - other).max(), 0.1)
        self.assertEqual(s.result["reference_shift"]["semitones"], -1)

    def test_whole_job_ignores_the_reserved_reference(self):
        x, _ = syn.arpeggio(24, 0.27, 3)
        ref = syn._shape(x, [(80, 2), (900, 0), (4000, -6), (9000, -9)])[: round(6.5 * SR), None]
        rows = [("fit", 0.3, 3, 0.3), ("held", 3.7, 2, 3.7)]
        low, _ = syn.arpeggio(24, 0.27, 3, shift=-1)
        job = dict(wet=[self.save("Low", low)], passages=self.spec(rows), reference_shift=-1)
        results = []
        for name, y in (("A", ref), ("B", self.changed(ref, [(3.3, 6.5)]))):
            folder, r = self.job("ir", 6.5, reference=self.save(name, y), **job)
            clip = r["clips"][-1]
            results.append((clip, sf.read(folder / clip["ir"], dtype="float32")[0]))
        (a, first), (b, second) = results
        np.testing.assert_array_equal(first, second)
        self.assertEqual(a["fit"], b["fit"])
        self.assertNotEqual(a["held"], b["held"])


class Exclusions(Isolated):
    """A check of nothing is a failure. A check of some takes says how many."""

    def short(self, name):
        return self.save(name, np.zeros(4 * SR, "float32"))

    def test_pitch_never_passes_without_a_take(self):
        x, _ = syn.arpeggio(12, 0.28, 3)
        silent = [self.short("Silent A"), self.short("Silent B")]
        for wet in (silent, silent[:1]):
            with self.subTest(takes=len(wet)), self.assertRaises(ValueError) as stop:
                self.job("pitch", 4, wet=wet, semitones=1)
            self.assertIn("Silent", str(stop.exception))
        _, r = self.job("pitch", 4, wet=[silent[0], self.save("Good", x)], semitones=1)
        d = r["pitch"]
        self.assertTrue(d["passed"])
        self.assertEqual((d["takes_requested"], d["takes_checked"]), (2, 1))
        self.assertEqual([v["name"] for v in r["excluded"]], ["Silent A"])

    def test_mono_is_never_safe_without_a_take(self):
        x, _ = syn.arpeggio(12, 0.28, 3)
        silent = [self.short("Silent A"), self.short("Silent B")]
        with self.assertRaisesRegex(ValueError, "No usable takes remain.*Silent A.*Silent B"):
            self.job("mono", 4, wet=silent)
        good = self.save("Good", np.c_[x, 0.8 * x])
        _, r = self.job("mono", 4, wet=[silent[0], good])
        d = r["mono"]
        self.assertTrue(d["safe"])
        self.assertEqual((d["takes_requested"], d["takes_checked"]), (2, 1))

    def test_takes_that_cannot_be_compared_do_not_pass_or_stop_the_batch(self):
        ref, _ = syn.arpeggio(20, 0.28, 3)
        low, _ = syn.arpeggio(20, 0.28, 4, shift=-1)
        noise = np.random.default_rng(2).standard_normal(6 * SR).astype("float32") * 0.1
        noise = [self.save(k, noise) for k in ("Noise A", "Noise B")]
        job = dict(reference=self.save("Record", ref))
        with self.assertRaisesRegex(ValueError, "No usable takes remain"):
            self.job("pitch", 6, wet=noise, **job)
        same = self.save("Same", ref)
        _, r = self.job("pitch", 6, wet=[noise[0], self.save("Low", low), same], **job)
        d = r["pitch"]
        self.assertEqual((d["takes_requested"], d["takes_checked"]), (3, 2))
        self.assertEqual([v["name"] for v in d["takes"]], ["Low"])
        self.assertEqual(d["unchanged"], ["Same"])
        self.assertEqual([v["name"] for v in r["excluded"]], ["Noise A"])


class Stereo(Isolated):
    def test_mono_job_repairs_cancellation_and_leaves_good_files_alone(self):
        x, _ = syn.arpeggio(16, 0.28, 2)
        late = np.column_stack((x, np.r_[np.zeros(30, "float32"), x[:-30]]))
        wet = [
            self.save("Inverted", np.column_stack((x, -x))),
            self.save("Late", late),
            self.save("Good", np.column_stack((x, 0.8 * x))),
        ]
        folder, r = self.job("mono", 8, wet=wet)
        bad, comb, good = r["mono"]["takes"]
        self.assertEqual((bad["verdict"], bad["method"]), ("cancels", "polarity"))
        self.assertGreater(bad["gain_in_mono_db"], 20)
        self.assertTrue(comb["applied"] and comb["after"]["safe"])
        self.assertFalse(good["applied"])
        y = sf.read(folder / bad["corrected_file"], dtype="float32")[0]
        np.testing.assert_allclose(y[:, 0], y[:, 1], atol=1e-6)
        _, r = self.job("mono", 8, wet=wet[:1], mono_safe=False)
        self.assertEqual(r["mono"]["takes"][0]["method"], "report only")
        self.assertFalse(r["mono"]["safe"])

    def test_left_and_right_cabinets_are_fitted_separately(self):
        x, _ = syn.arpeggio(26, 0.27, 5)
        left = syn._shape(x, [(80, 3), (400, 0), (2000, -4), (6000, -9)])
        right = syn._shape(x, [(80, -5), (400, 1), (2000, 3), (6000, -3)])
        ref = self.save("Wide", np.column_stack((left, right)))
        job = dict(reference=ref, wet=[self.save("Raw", x)], seconds=8, strength=1.0)
        _, plain = self.job("ir", **job)
        folder, r = self.job("ir", stereo_ir=True, **job)
        h = sf.read(folder / r["clips"][-1]["ir"], dtype="float32")[0]
        self.assertEqual(h.shape, (2048, 2))
        self.assertIn("left", r["clips"][-1]["stereo_ir"])

        def off(clip, f):
            from dsp import balance

            y = sf.read(f / clip["file"], dtype="float32", always_2d=True)[0]
            sides = [(left, y[:, 0]), (right, y[:, -1])]
            d = [(balance(a) - balance(b))[3:18] for a, b in sides]
            return np.mean([np.std(v) for v in d])

        base = off(plain["clips"][-1], folder.parent / plain["id"])
        self.assertLess(off(r["clips"][-1], folder), 0.65 * base)
        self.assertTrue(r["clips"][-1]["mono"]["safe"])

    def test_width_never_costs_the_mono_sum(self):
        x, _ = syn.arpeggio(20, 0.28, 6)
        wide = syn.noise_wide(np.column_stack((x, x)))
        h, info = stereo.design_pair(wide, x[:, None], 1.0, False)
        y = convolve(x, h)
        self.assertLess(np.corrcoef(y.T)[0, 1], 0.9)
        self.assertTrue(stereo.compatibility(y)["safe"], info["mono"])


class Picks(Isolated):
    def test_every_pick_is_scored_and_exported(self):
        x, _ = syn.arpeggio(28, 0.27, 5)
        dull = syn._shape(x, [(80, 2), (1000, 0), (4000, -8), (9000, -12)])
        job = dict(reference=self.save("Reference", x), seconds=8)
        wet = [self.save("Same", 0.7 * x), self.save("Dull", dull)]
        folder, r = self.job("compare", wet=wet, **job)
        same, other = r["clips"][1:]
        self.assertLess(same["strings"]["fit"]["error"], 0.1)
        self.assertGreater(other["strings"]["fit"]["components"]["tone_db"], 1)
        self.assertGreater(same["strings"]["held"]["pairs"], 4)
        self.assertIn("pick_tone_db", other["fit"]["components"])
        with (folder / "Strings.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({v["section"] for v in rows}, {"fit", "held"})
        self.assertGreater(float(rows[-1]["take_s"]), 5.5)
        self.assertGreaterEqual(r["reference"]["metrics"]["picks"], 27)
        _, off = self.job("compare", wet=wet, strings=False, **job)
        self.assertNotIn("strings", off["clips"][1])
        self.assertNotIn("pick_tone_db", off["clips"][1]["fit"]["components"])

    def test_ringing_passages_skip_the_single_pitch_harmonic_estimate(self):
        for ring, count in ((True, 26), (False, 26)):
            x, _ = syn.arpeggio(count, 0.27, 3, ring=ring)
            job = dict(reference=self.save("Ref", x), wet=[self.save("Same", x)], seconds=7)
            _, r = self.job("ir", **job)
            fit = r["clips"][1]["fit"]
            with self.subTest(ring=ring):
                self.assertTrue(r["strings"]["used"])
                self.assertEqual("harmonics_db" in fit["unused"], ring)
                # The measurement itself stays visible.
                self.assertIn("harmonics_db", fit["components"])
                self.assertLess(fit["error"], 0.05)

    def test_requested_attack_moves_the_per_pick_target(self):
        x, _ = syn.arpeggio(28, 0.27, 5)
        job = dict(reference=self.save("Reference", x), wet=[self.save("Take", x)], seconds=8)
        _, r = self.job("match", direction="snappier attack but smooth", retouch=True, **job)
        before, after = r["clips"][1:3]
        change = [c["strings"]["fit"]["attack_bias_db"] for c in (before, after)]
        self.assertGreater(change[1], change[0] + 0.3)


class Options(unittest.TestCase):
    base = dict(task="match", reference="r.wav", wet=["t.wav"])

    def test_typos_stop_and_extras_warn(self):
        for key, value, meant in (
            ("budegt", 10, "budget"),
            ("stereo_irs", True, "stereo_ir"),
            ("referense", "x", "reference"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"mean {meant}"):
                engine.limits(dict(self.base, **{key: value}))
        extra = dict(self.base, x_agent="mine", presence_boost=3)
        engine.limits(extra)
        self.assertEqual(len(options.warnings(extra)), 1)
        self.assertIn("presence_boost", options.warnings(extra)[0])
        self.assertNotIn("x_agent", options.warnings(extra)[0])

    def test_misplaced_options_explain_themselves(self):
        plugin = dict(self.base, mode="at5", di="d.wav", models=["m"])
        for req, message in (
            (dict(self.base, chain="auto"), "needs mode at5"),
            (dict(plugin, chain="triple"), "accepts single, dual, auto"),
            (dict(plugin, pedals=["eq"]), "need chain"),
            (dict(plugin, chain="auto", pedals=["fuzz"]), "Unknown pedal fuzz"),
            (dict(plugin, chain="auto", budget=3), "at least 6"),
            (dict(plugin, chain="auto", custom_ir=False), "fits the cabinet"),
            (dict(self.base, stereo_ir="yes"), "true or false"),
            (dict(self.base, stereo_ir=True, search=True), "without joint search"),
            (dict(self.base, semitones=2), "works with pitch"),
            (dict(self.base, width=9), "between 0 and 1.5"),
            (dict(task="pitch", wet=["a.wav"]), "Set semitones"),
            (dict(task="mono"), "Add at least one"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                engine.limits(req)
        engine.limits(dict(plugin, chain="auto", pedals=[], stereo_ir=False))

    def test_every_form_field_is_a_known_option(self):
        import re

        from config import ROOT

        code = "".join((ROOT / "ui" / f).read_text("utf-8") for f in ("app.js", "studio.js"))
        # Fields of the library dialog are outside the job form.
        other = {"cat", "q", "saved", "sameDI", "findSound", "soundRef", "soundDI", "soundTouch"}
        fields = set(re.findall(r"(?:input|select|check|drop)\('(\w+)'", code)) - other
        self.assertGreater(len(fields), 40)
        self.assertEqual(fields - set(options.OPTIONS), set())

    def test_capabilities_and_examples_are_valid(self):
        d = options.capabilities()
        json.dumps(d, allow_nan=False)
        for name, job in d["examples"].items():
            with self.subTest(name=name):
                engine.limits(job)
        checked = app.check_job(dict(self.base, budegt=3))
        self.assertFalse(checked["valid"])
        self.assertIn("budget", checked["problem"])
        checked = app.check_job(self.base)
        self.assertEqual(checked["missing_files"], ["r.wav", "t.wav"])
        out = io.StringIO()
        with patch("sys.argv", ["app.py", "capabilities"]), redirect_stdout(out):
            with patch.object(app, "init"):
                app.main()
        self.assertIn("chain", json.loads(out.getvalue())["options"])
        # An invalid job also fails the command, so scripts can stop early.
        with patch("sys.argv", ["app.py", "check", "-"]), redirect_stdout(io.StringIO()):
            with patch("sys.stdin", io.StringIO(json.dumps(self.base))), patch.object(app, "init"):
                with self.assertRaises(SystemExit) as stop:
                    app.main()
        self.assertEqual(stop.exception.code, 1)


class Required(Isolated):
    """Problems a job would only meet later are found before any audio or plugin opens."""

    def lack(self, **req):
        d = app.check_job(req)
        self.assertEqual(d["valid"], not d["problems"])
        json.dumps(d, allow_nan=False)
        return d

    def test_missing_inputs_are_named_for_every_kind_of_job(self):
        at5 = dict(mode="at5", allow_plugin=True)
        vst = dict(mode="tonex", allow_plugin=True)
        p, amps = self.p, "models or amps"
        for req, options_ in (
            (dict(task="match", chain="dual", **at5), ["reference", "di", amps]),
            (dict(task="match", chain="auto", reference=p, di=p, **at5), [amps]),
            (dict(task="match", chain="auto", reference=p, di=p, models=[], **at5), [amps]),
            (dict(task="match", chain="auto", reference=p, di=p, amps=["auto"], **at5), []),
            (dict(task="match", **at5), ["reference", "di", "models"]),
            (dict(task="scan", **at5), ["di", "models"]),
            (dict(task="reamp", di=p, models=["m"], **at5), []),
            (dict(task="reamp", **vst), ["di", "presets"]),
            (dict(task="match", reference=" ", di=p, presets=[p], **vst), ["reference"]),
            (dict(task="match"), ["reference", "wet"]),
            (dict(task="match", reference=p, wet=[p]), []),
            (dict(task="ir", reference=p), ["wet"]),
            (dict(task="compare", wet=[p]), ["wet"]),
            (dict(task="compare", wet=[p, p]), []),
            (dict(task="scan"), ["wet"]),
            (dict(task="profile"), ["di"]),
            (dict(task="analyze"), ["reference"]),
            (dict(task="effects", reference=None), ["reference"]),
            (dict(task="analyze", reference=p), []),
        ):
            with self.subTest(req={k: v for k, v in req.items() if v != p}):
                d = self.lack(**req)
                self.assertEqual(d["missing_options"], options_)
                self.assertEqual(d["valid"], not options_, d["problems"])
                self.assertEqual(len(d["problems"]), len(options_))

    def test_the_same_inputs_stop_a_job_before_it_renders(self):
        job = dict(task="match", mode="at5", chain="dual", allow_plugin=True)
        with patch("rig.Host") as host, self.assertRaisesRegex(ValueError, "Add reference"):
            self.job(**job)
        host.assert_not_called()
        with patch("subprocess.Popen") as start, self.assertRaisesRegex(ValueError, "Add di"):
            app.dispatch(dict(job, reference=self.p, models=["m"]))
        start.assert_not_called()

    def test_tiny_pitch_changes_are_refused_up_front(self):
        job = dict(task="pitch", wet=[self.p])
        for extra in ({}, dict(reference=self.p)):
            for v in (0, 0.0, -0.0, 0.001, -0.001, 0.0099):
                with self.subTest(semitones=v, **extra):
                    d = self.lack(**job, **extra, semitones=v)
                    self.assertFalse(d["valid"])
                    self.assertIn("semitones must be at least 0.01", d["problem"])
            for v in (0.01, -0.5, 12):
                self.assertTrue(self.lack(**job, **extra, semitones=v)["valid"])
                self.assertTrue(pitch._ratio(v))
        self.assertIn("Set semitones", self.lack(**job)["problem"])
        self.assertTrue(self.lack(**job, reference=self.p)["valid"])
        fit = dict(task="match", reference=self.p, wet=[self.p])
        self.assertIn("reference_shift", self.lack(**fit, reference_shift=0.001)["problem"])
        for v in (0, -1, 0.25):
            self.assertTrue(self.lack(**fit, reference_shift=v)["valid"])

    def test_malformed_values_give_json_errors(self):
        values = (
            None, "", "x", [], {}, 0, -1, 10**400, 1.5, True, False, [None], [[]], [{}], [3],
            {"a": []}, float("nan"), float("inf"), [["x"]], "\0", "x" * 5000,
        )  # fmt: skip
        jobs = [
            dict(task="match", reference=self.p, wet=[self.p]),
            dict(task="match", mode="at5", chain="dual", allow_plugin=True),
            dict(task="pitch", wet=[self.p]),
            dict(task="scan", mode="tonex"),
        ]
        for job in jobs:
            for key in options.OPTIONS:
                for v in values:
                    with self.subTest(task=job["task"], key=key, value=repr(v)[:40]):
                        d = app.check_job(dict(job, **{key: v}))
                        self.assertEqual(d["valid"], not d["problems"])
                        self.assertTrue(all(isinstance(p, str) and p for p in d["problems"]))
                        json.dumps(d, allow_nan=False)
        for req in (None, [], "text", 4, {}, dict(task=[]), dict(task={}), dict(task="x")):
            with self.subTest(req=req):
                self.assertFalse(app.check_job(req)["valid"])

    def test_the_command_always_answers_in_json(self):
        def run(arg, stdin=""):
            out = io.StringIO()
            with (
                patch("sys.argv", ["app.py", "check", arg]),
                patch("sys.stdin", io.StringIO(stdin)),
                patch.object(app, "init"),
                redirect_stdout(out),
            ):
                try:
                    app.main()
                    code = 0
                except SystemExit as stop:
                    code = stop.code
            return code, json.loads(out.getvalue())

        good = dict(task="match", reference=self.p, wet=[self.p])
        code, d = run("-", json.dumps(good))
        self.assertEqual((code, d["valid"], d["problems"]), (0, True, []))
        self.assertEqual(set(d), {
            "valid", "problems", "missing_options", "missing_files", "warnings", "opens_plugin",
            "needs_consent",
        })  # fmt: skip
        for arg, text in (("-", "{"), ("-", ""), ("-", "[]"), ("-", "null"),
                          (str(self.root / "nothing.json"), ""), (str(self.root), "")):
            with self.subTest(arg=arg[-12:], text=text):
                code, d = run(arg, text)
                self.assertEqual((code, d["valid"]), (1, False))
                self.assertTrue(d["problem"])

    def test_older_jobs_stay_valid(self):
        p = self.p
        for req in (
            dict(task="match", reference=p, wet=[p], title=2025, search=True, budget=4),
            dict(task="match", reference=p, wet=[p], di=p, ambience=True, ms=380, labels={p: "A"}),
            dict(task="profile", di=p, guitar=335, volume=7),
            dict(task="scan", wet=[p], setting=5),
            dict(task="scan", mode="at5", di=p, models=["m"], sweep=True, allow_plugin=True),
            dict(task="match", mode="at5", di=p, reference=p, models=["m"], allow_plugin=True,
                 custom_ir=False, budget=0),
            dict(task="ir", reference=p, wet=[p], amp_only=True, title=None),
            dict(task="compare", wet=[p, p], take_labels=["A", "B"], x_agent={"any": [1]}),
            dict(task="compare", wet=[p, p], reference=""),
        ):
            with self.subTest(req=str(req).replace(p, "p")):
                self.assertTrue(self.lack(**req)["valid"], self.lack(**req)["problems"])

    def test_examples_and_the_guide_agree_with_the_checks(self):
        d = options.capabilities()
        for name, job in d["examples"].items():
            with self.subTest(name=name):
                self.assertEqual(options.missing(job), [])
        need = d["required"]
        chain = {"reference": 1, "di": 1, "models or amps": 1}
        self.assertEqual(need["match · at5 · chain"], chain)
        self.assertEqual(need["compare · audio"], {"wet": 2})


class Limits(unittest.TestCase):
    def test_pitch_check_needs_enough_picks(self):
        x, _ = syn.arpeggio(3, 0.3, 1)
        y, _ = pitch.shift(x, 1)
        self.assertIsNone(pitch.check(x, y, 1)["passed"])


if __name__ == "__main__":
    unittest.main()
