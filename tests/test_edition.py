"""Integrated 2.0 regressions. All user folders and hosts are replaced with fixtures."""

import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import app
import config
import musician
import native
import preparation
import rig
from benchmark import color
from benchmark_real import demo, evaluate
from config import SR, dump, read
from optimizer import render
from studio import read_irs
from tests.test_resilience import MODEL, Isolated


def spans():
    return [
        dict(name="A", role="fit", start=0, seconds=1.5),
        dict(name="B", role="fit", start=2, take_start=2.1, seconds=1.5),
        dict(name="C", role="held", start=4, seconds=2),
    ]


class RecordingJobs(Isolated):
    def test_audio_only_disables_all_vendor_operations(self):
        import os

        import engine

        with patch.dict(os.environ, TONELAB_AUDIO_ONLY="1"):
            self.assertTrue(app.doctor()["audio_only"])
            self.assertFalse(app.doctor()["at_version"])
            with self.assertRaises(ValueError):
                config.catalog()
            with self.assertRaises(ValueError):
                config.ik_idle()
            for mode in ("at5", "amplitube", "tonex"):
                with self.assertRaises(ValueError):
                    engine.limits(dict(task="scan", mode=mode, allow_plugin=True))
            self.job("analyze", reference=self.p)

    def test_direct_adjustment_preserves_reference(self):
        source = self.save("Other", color(self.x, 190, 2900))
        _, d = self.job(
            "match",
            4,
            wet=[source],
            reference=self.p,
            retouch=True,
            direction="slightly warmer, less fizzy",
        )
        base, adjusted = d["clips"][-2:]
        self.assertGreater(adjusted["metrics"]["warmth_db"], base["metrics"]["warmth_db"])
        self.assertLess(adjusted["metrics"]["air_db"], base["metrics"]["air_db"])
        self.assertEqual(len(d["trials"]), 1)
        self.assertNotIn("search", d["validation"]["method"])

    def test_goal_bias_keeps_unmodified_reference_holdout(self):
        other = self.save("Alternate", color(self.x, 200, 2600))
        job = dict(reference=self.p, wet=[other], passages=spans(), search=True, budget=4)
        _, a = self.job("match", **job)
        _, b = self.job("match", direction="a warmer sound and softer pick attack", **job)
        self.assertEqual(a["clips"][1]["held"], b["clips"][1]["held"])
        self.assertNotEqual(a["clips"][1]["fit"], b["clips"][1]["fit"])
        self.assertEqual(len(b["clips"][1]["passages"]), 3)

    def test_held_perturbation_and_silent_entrance(self):
        altered = self.x.copy()
        altered[4 * SR :] *= 0.2
        alternate = self.save("altered", altered)
        z = self.save("rest", np.zeros(SR // 4))
        _, a = self.job(
            "match", wet=[z, self.p], reference=self.p, passages=spans(), search=True, budget=4
        )
        _, b = self.job(
            "match", wet=[self.p], reference=alternate, passages=spans(), search=True, budget=4
        )
        self.assertEqual(len(a["excluded"]), 1)
        self.assertEqual(a["trials"], b["trials"])
        self.assertEqual(
            a["clips"][-1]["selection_error"], min(t["fit"]["error"] for t in a["trials"])
        )

    def test_cleanup_never_rejoins_the_reserved_phrase(self):
        calls = []
        real = preparation.prepare

        def quiet(x, *args):
            y, report = real(x, *args)
            calls.append(len(x))
            if len(calls) == 2:
                y = y * 0.001
            report["applied"] = True
            return y, report

        with patch.object(preparation, "prepare", side_effect=quiet):
            _, d = self.job(
                "match",
                5,
                wet=[self.p],
                reference=self.p,
                preparation="survey",
                search=True,
                budget=1,
            )
        self.assertEqual(calls, [round(3.6 * SR), round(1.4 * SR)])
        self.assertEqual(d["validation"]["fit_seconds"], 3.6)
        self.assertIsNone(next(c for c in d["clips"] if c["role"] == "baseline")["held"])

    def test_independent_replay_and_tamper_detection(self):
        other = self.save("cabless", self.x * 0.9)
        h = np.zeros(1536, np.float32)
        h[20:22] = [0.5, 0.4]
        ir = self.save("mic", h)
        job = dict(wet=[other], reference=self.p, search=True, amp_only=True, impulses=[ir])
        f, d = self.job("match", 3, budget=4, **job)
        clip = d["clips"][-1]
        stored = read(f / clip["recipe_file"])
        self.assertEqual(stored["recipe"], clip["recipe"])
        dry = sf.read(f / d["clips"][1]["file"], dtype="float32", always_2d=True)[0]
        expected = sf.read(f / clip["file"], dtype="float32", always_2d=True)[0]
        np.testing.assert_array_equal(render(dry, stored["recipe"], read_irs([ir])), expected)
        _, b = self.job("match", 3, resume=f.name, budget=6, **job)
        self.assertEqual(b["trials"][:4], d["trials"])
        path = f / "Trials-01.json"
        damaged = read(path)
        damaged["rows"][0]["recipe"]["gain_db"] = 40
        dump(path, damaged)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            self.job("match", 3, resume=f.name, budget=6, **job)

    def test_library_exact_input_settings_and_invalidations(self):
        old = self.save("dark", color(self.x, 100, 2000))
        p, _ = self.job("profile", di=self.p)
        a, _ = self.job("analyze", reference=self.p)
        for setting, path in (("dark", old), ("flat", self.p)):
            self.job("scan", di=self.p, wet=[path], models=["example"], setting=setting)
        lib = musician.library(a.name, p.name, exact=True)
        self.assertEqual(lib["count"], 2)
        self.assertIn("flat", lib["items"][0]["rig"])
        soft = musician.library(a.name, p.name, exact=True, touch="soft")
        self.assertEqual(soft["count"], 2)
        self.assertEqual(soft["items"][0]["dynamics"]["basis"], "DI")
        with self.assertRaisesRegex(ValueError, "different durations"):
            self.job("scan", 8, di=self.p, wet=[self.p], wet_start=2)
        config.store_prints([("example", "new", "new", "rejected", dict(name="test"))])
        self.assertFalse(musician.library(a.name)["items"])

    def test_calibration_relative_trim_and_unusable_baseline(self):
        values = self.x.copy()
        values[: 3 * SR] *= 0.2
        source = self.save("Normal", values)
        p, a = self.job("profile", 9, di=source)
        self.assertTrue(a["calibration"]["usable"])
        _, b = self.job("profile", 9, di=self.save("lower", values * 0.5), calibrate=p.name)
        self.assertAlmostEqual(b["calibration"]["match_trim_db"], 6.02, delta=0.1)
        quiet, _ = self.job("profile", 9, di=self.save("weak", values * 0.001))
        _, c = self.job("profile", 9, di=source, calibrate=quiet.name)
        self.assertNotIn("match_trim_db", c["calibration"])

    def test_only_one_choice_per_session(self):
        dull = self.save("dark", color(self.x, 100, 1800))
        f, d = self.job("compare", wet=[dull, self.p], reference=self.p, align=True)
        self.assertTrue((f / "Notes.csv").is_file())
        app.choose(f.name, d["clips"][1]["file"])
        first = musician.listening_profile()
        app.choose(f.name, d["clips"][2]["file"])
        second = musician.listening_profile()
        self.assertEqual(second["sessions"], 1)
        self.assertTrue(any(first["spectrum_db"]))
        np.testing.assert_allclose(first["spectrum_db"], -np.array(second["spectrum_db"]))
        _, linked = self.job(
            "match", wet=[dull], reference=self.p, use_preferences=True, parent=f.name
        )
        self.assertEqual(linked["parent"]["id"], f.name)
        self.assertEqual(linked["preferences"], second)

    def test_tone_request_phrases(self):
        for phrase, direction in [
            ("softer pick attack", -1),
            ("less fizz and tighter attack", 1),
            ("less fizz and a little softer attack", -1),
            ("more vocal, tighter pick attack", 1),
        ]:
            self.assertGreater(musician.interpret(phrase)["metrics"]["attack_db"] * direction, 0)
        for text in ("less bass and mids", "less harsh and fizzy"):
            self.assertEqual([x["amount"] for x in musician.interpret(text)["changes"]], [-1, -1])
        self.assertEqual(musician.interpret("don't make it warmer and brighter")["changes"], [])
        self.assertEqual(len(musician.interpret("longer sustain")["changes"]), 1)
        self.assertGreater(
            musician.interpret("less fizz and make it warmer")["changes"][-1]["amount"], 0
        )

    def test_benchmark_ground_truth_and_ties(self):
        p = self.root / "Example"
        demo(p)
        plan = read(p / "suite.json")
        plan["cases"].append(
            dict(reference="Target.wav", takes=["Drive.wav", "Drive.wav"], expected=0)
        )
        dump(p / "suite.json", plan)
        out = evaluate(p / "suite.json")
        self.assertEqual(out["correct"], 1)
        self.assertIsNone(out["cases"][1]["winner"])
        self.assertTrue(out["cases"][0]["ranking"][0]["reliable"])

    def test_bad_options_rejected_before_render(self):
        for bad in (
            dict(impulses=[self.p]),
            dict(preparation="web"),
            dict(align=1),
            dict(resume="x"),
            dict(direction="play my rig"),
            dict(pan=np.nan),
            dict(passages=[]),
            dict(song_url="https://invalid/"),
        ):
            with patch.object(rig, "Host") as fake, self.assertRaises(ValueError):
                self.job(
                    "match",
                    mode="at5",
                    di=self.p,
                    reference=self.p,
                    models=[MODEL["id"]],
                    allow_plugin=True,
                    **bad,
                )
            fake.assert_not_called()


class NativeJobs(Isolated):
    class Fake:
        n = 0

        def render(self, x, p):
            self.n += 1
            if p.find("AmpA/Amp").get("ToneModelGUID") == "gain":
                return np.c_[x, x] * 2
            y = np.tanh(x * 3) * 0.65
            return np.c_[y, y]

        def stable(self, x, p, ceiling=None):
            return self.render(x, p)

    def test_fake_sweep_and_advanced_effects(self):
        job = dict(mode="at5", di=self.p, models=[MODEL["id"]], allow_plugin=True)
        with patch.object(rig, "Host", self.Fake):
            _, scan = self.job("scan", 3, **job, sweep=True)
            self.assertEqual(len(scan["trials"]), 3)
            self.assertEqual(musician.library()["count"], 3)
            _, d = self.job(
                "match",
                4,
                reference=self.p,
                search=True,
                ambience=True,
                ms=380,
                budget=9,
                custom_ir=False,
                **job,
            )
        self.assertTrue(d["clips"][-1]["verified"])
        self.assertEqual(d["clips"][-1]["fx"]["ms"], 380)
        self.assertTrue(any(t["phase"] == "space" for t in d["trials"]))

    def test_final_fit_must_be_audible(self):
        class Muted(self.Fake):
            def stable(self, x, p, ceiling=None):
                y = self.render(x, p)
                if ceiling:
                    y[: 4 * SR] = 0
                return y

        with patch.object(rig, "Host", Muted):
            f, d = self.job(
                "match",
                5,
                mode="at5",
                di=self.p,
                models=[MODEL["id"]],
                allow_plugin=True,
                reference=self.p,
                budget=0,
                custom_ir=False,
            )
        self.assertEqual(d["verified_presets"], 0)
        self.assertFalse(list(f.glob("*.at5p")))

    def test_gain_only_is_excluded_before_presets(self):
        with (
            patch.object(rig, "Host", self.Fake),
            patch.object(native, "catalog", return_value=[dict(MODEL, id="gain"), MODEL]),
        ):
            _, d = self.job(
                "match",
                3,
                mode="at5",
                di=self.p,
                models=["gain", MODEL["id"]],
                allow_plugin=True,
                reference=self.p,
                budget=0,
                custom_ir=False,
            )
        self.assertEqual(d["verified_presets"], 1)
        self.assertEqual(config.prints()["gain"]["status"], "rejected")
        self.assertEqual(d["clips"][-1]["model"], MODEL["id"])


if __name__ == "__main__":
    unittest.main()
