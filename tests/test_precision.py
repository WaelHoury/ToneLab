"""Portable precision, recall and review regressions. No vendor files or plugins."""

from unittest.mock import patch
from xml.etree import ElementTree as ET
import numpy as np
import soundfile as sf
import app
import chainfit
from types import SimpleNamespace
import chain
import listening
import precision
import refinement
import rig
import stereo
from tests.test_chain import Rigged, Strict
from tests.test_resilience import Isolated


class Recordings(Isolated):
    def test_exact_repeat_local_repair_preserves_length_and_silence(self):
        x = self.x[:48000].copy()
        x[:400] = 0
        x[20000:20144] = x[20144:20288]
        x[19999] += 0.22
        stereo_x = np.stack((x, x * 0.5), axis=1)
        orig = stereo_x.copy()
        unchanged, stats = precision.cleanup(stereo_x, "inspect")
        np.testing.assert_array_equal(unchanged, orig)
        self.assertFalse(stats["edited"])
        self.assertEqual(stats["events"][0]["frames"], 144)
        fixed, stats = precision.cleanup(stereo_x, "repair")
        self.assertTrue(stats["edited"])
        np.testing.assert_array_equal(stereo_x, orig)
        self.assertEqual(fixed.shape, orig.shape)
        np.testing.assert_array_equal(fixed[:19952], orig[:19952])
        np.testing.assert_array_equal(fixed[20336:], orig[20336:])
        self.assertLess(abs(fixed[20000, 0] - fixed[19999, 0]), 0.05)
        np.testing.assert_array_equal(fixed[:, 1], fixed[:, 0] * 0.5)

    def test_repeated_buffers_checked_at_source_rate(self):
        x = self.x[:88200].copy()
        x[9999] += 0.25
        x[10128:10384] = np.tile(x[10000:10128], 2)
        p = self.root / "source.wav"
        sf.write(p, x, 44100, subtype="FLOAT")
        for mode in ("inspect", "repair"):
            _, d = self.job("profile", seconds=2, di=str(p), cleanup=mode, block_sizes=[128])
            report = d["recordings"][0]
            self.assertEqual(report["sample_rate"], 44100)
            self.assertEqual(report["repeated_blocks"], 2)
            self.assertEqual(report["events"][0]["sample"], 10000)
            self.assertEqual(report["edited"], mode == "repair")
            self.assertTrue(all(c["duration"] == 2 for c in d["clips"]))

    def test_inspection_does_not_change_resampling_at_a_shared_boundary(self):
        from audioio import load

        p = self.root / "long.wav"
        sf.write(p, self.x[:88200], 44100, subtype="FLOAT")
        short = self.save("short", self.x[:48000])
        f, d = self.job("compare", seconds=2, wet=[str(p), short], cleanup="inspect")
        take = sf.read(f / d["clips"][0]["file"], always_2d=True, dtype="float32")[0]
        np.testing.assert_array_equal(take, load(p, duration=2)[:48000])

    def test_single_sample_click_is_local(self):
        x = np.linspace(0.01, 0.05, 4800, dtype="float32")
        x[1000] = 0.8
        y, d = precision.cleanup(x, "repair")
        self.assertEqual(d["click_count"], 1)
        self.assertLess(y[1000], 0.05)
        np.testing.assert_array_equal(np.flatnonzero(y != x), [1000])

    def test_zero_crossing_and_digital_silence(self):
        x = np.full(1200, 0.1, dtype="float32")
        x[200] = 0
        x[600:720] = 0
        y, stats = precision.cleanup(x, "repair")
        self.assertTrue(stats["edited"])
        self.assertEqual(y[200], x[199])
        np.testing.assert_array_equal(y[600:720], x[600:720])

    def test_clean_and_silent_audio_are_untouched(self):
        for x in (self.x[:48000], np.zeros(48000), np.ones(48000) * 0.01):
            y, stats = precision.cleanup(x, "repair")
            np.testing.assert_array_equal(x, y)
            self.assertFalse(stats["edited"])

    def test_shared_partials_and_fallback(self):
        y = self.x[:144000]
        curve, info = precision.residual(y, y, 69, 1)
        self.assertTrue(info["applied"])
        np.testing.assert_allclose(curve, 0, atol=1e-8)
        _, info = precision.residual(y, y * 0, 69, 1)
        self.assertFalse(info["applied"])
        h = precision.correction(curve, [dict(hz=2100, db=-4, octaves=0.09)])
        db = 20 * np.log10(abs(np.fft.rfft(h, 48000)))
        self.assertAlmostEqual(db[2100], -4, delta=0.1)
        self.assertAlmostEqual(db[900], 0, delta=0.1)

    def test_pitch_gain_is_not_eq_and_target_bias_is_preserved(self):
        groups = {k: (f, np.arange(6) * -3.0, 20) for k, f in enumerate((220, 330))}
        moved = {k: (f, db + (6 if k else -4), n) for k, (f, db, n) in groups.items()}
        with patch.object(precision, "partials", side_effect=[groups, moved]):
            curve, stats = precision.residual(None, None, 69, 1)
        self.assertTrue(stats["applied"])
        np.testing.assert_allclose(curve, 0, atol=1e-8)
        bias = np.clip(np.log2(precision.CENTERS / 1200), -2, 2) * 2
        shifted = {
            k: (f, db + np.interp(np.log(f * np.arange(1, 7)), np.log(precision.CENTERS), bias), n)
            for k, (f, db, n) in moved.items()
        }
        with patch.object(precision, "partials", side_effect=[groups, shifted]):
            curve, _ = precision.residual(None, None, 69, 1, bias)
        np.testing.assert_allclose(curve, 0, atol=1e-8)

    def test_worse_auto_eq_is_dropped_before_explicit_eq(self):
        bands = [dict(hz=800, db=2, octaves=0.2)]
        base = [np.r_[0.3, np.zeros(2047)]]
        info = {}

        def judge(filters):
            return 1 if filters is base else 2

        with patch.object(
            precision, "residual", return_value=(np.ones_like(precision.GRID), {"applied": True})
        ):
            out = precision.refine(
                dict(harmonic_ir=True, ir_bands=bands), None, None, base, info, 1, judge=judge
            )
        self.assertFalse(info["harmonics"]["applied"])
        np.testing.assert_array_equal(
            out, precision.corrected(base, np.zeros_like(precision.GRID), bands, {})
        )

    def test_harmonic_fold_uses_its_own_reference_and_tilt(self):
        from dsp import describe

        x = self.x[:48000]
        ref = describe(x)
        bias = np.linspace(-1, 1, len(precision.CENTERS))
        req = dict(harmonic_ir=True, tilt=1)
        s = SimpleNamespace(
            r=req,
            opt=req.get,
            pick_bias=(bias,),
            desc=describe,
            focus="balanced",
            blend=lambda fit, match, audio: fit,
        )
        fold = dict(ref=x, target=ref, match=None)
        with patch.object(
            precision, "residual", return_value=(np.ones_like(precision.GRID), {"applied": True})
        ) as fit:
            precision.fit_cabinet(s, [x], [np.r_[0.3, np.zeros(2047)]], {}, 1, fold)
        self.assertIs(fit.call_args.args[0], x)
        np.testing.assert_allclose(
            fit.call_args.args[-1], bias + np.clip(np.log2(precision.CENTERS / 1200), -2, 2)
        )

    def test_harmonic_fit_reduces_a_known_residual(self):
        y = self.x[:192000]
        h = precision.correction(np.zeros_like(precision.GRID), [dict(hz=1300, db=4, octaves=0.4)])
        target = precision.convolve(y, h)
        v, info = precision.residual(target, y, 69, 1)
        self.assertTrue(info["applied"])
        amended = precision.convolve(y, precision.correction(v, []))
        after, _ = precision.residual(target, amended, 69, 1)
        self.assertLess(np.linalg.norm(after), np.linalg.norm(v))

    def test_portable_ir_and_feedback(self):
        f, d = self.job(
            "ir",
            seconds=2,
            reference=self.p,
            wet=[self.p],
            harmonic_ir=True,
            ir_bands=[dict(hz=1250, db=-2, octaves=0.2)],
            blind_review=True,
        )
        self.assertTrue((f / "Review" / "Sample-01.wav").is_file())
        self.assertTrue((f / "Review" / "Reference.wav").is_file())
        self.assertNotIn("Take-", (f / "Review" / "Brief.json").read_text())
        self.assertFalse((f / "preference.json").exists())
        draft = listening.revision(f.name, "Sample-01", "less fizz")
        self.assertTrue(draft["retouch"])
        self.assertTrue(app.check_job(draft)["valid"])
        self.assertTrue(d["clips"][-1]["harmonics"]["applied"])
        _, again = self.job(
            "ir",
            seconds=2,
            reference=self.p,
            wet=[self.p],
            review=dict(session=f.name, choice="Sample-01", direction="less fizz"),
        )
        self.assertTrue(again["direction"]["changes"])
        self.assertEqual(again["review"]["file"], d["blind_review"]["samples"]["Sample-01"])

    def test_rejects_bad_options_before_audio(self):
        for extra in [
            dict(ir_bands=[{}]),
            dict(controls={}),
            dict(fixed_pedals=[]),
            dict(block_sizes=[0], cleanup="inspect"),
            dict(cleanup=True),
            dict(review={"direction": "less fizz"}),
            dict(delay_filter=2000),
            dict(cabinet_ir=self.p),
            dict(base_preset=self.p),
        ]:
            self.assertFalse(
                app.check_job(dict(task="match", reference=self.p, wet=[self.p], **extra))["valid"]
            )


class Devices(Rigged):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(rig, "Host", Strict))
        self.base = self.root / "Original.at5p"
        a = chain.native(self.palette, "TestClean")
        r = chain.build(dict(paths=[chain.path(a)]), self.palette, [stereo.plugin_ir(self.left)])
        rig.save_preset(r, self.base)
        self.args = dict(mode="at5", allow_plugin=True, reference=self.p, di=self.p, seconds=1.5)

    def test_import_only_requested_fields_and_validate_recall(self):
        before = self.base.read_bytes()
        field = "AmpA/Amp.Bass_TestClean"
        vary = "AmpA/Amp.Treble_TestClean"
        f, d = self.job(
            "match",
            **self.args,
            base_preset=str(self.base),
            controls={field: 6.25},
            vary={vary: [2, 8]},
            blind_review=True,
        )
        self.assertEqual(before, self.base.read_bytes())
        self.assertEqual(len(d["trials"]), 2)
        c = d["clips"][-1]
        self.assertTrue(c["verified"])
        self.assertTrue(app.report(f)["clips"][-1]["verified"])
        start = refinement.controls(ET.fromstring(before))
        end = refinement.controls(ET.parse(f / c["preset"]).getroot())
        self.assertEqual(float(end[field]), 6.25)
        self.assertTrue(all(v == end[k] for k, v in start.items() if k not in (field, vary)))
        self.same_files(f, c)
        self.assertEqual(d["plugin_passes"], 7)
        sample = next(k for k, v in d["blind_review"]["samples"].items() if v == c["file"])
        draft = listening.revision(f.name, sample, "less fizz")
        self.assertFalse(draft["allow_plugin"])
        self.assertTrue((f / c["preset"]).samefile(draft["base_preset"]))
        draft["allow_plugin"] = True
        _, revised = self.job(**draft)
        self.assertTrue(revised["refinement"]["cabinet"]["accepted"])

    def test_dual_import_and_changed_ir(self):
        rig.save_preset(self.dual(), self.base)
        f, d = self.job(
            "match",
            **self.args,
            base_preset=str(self.base),
            ir_bands=[dict(hz=900, db=1, octaves=0.3)],
        )
        self.same_files(f, d["clips"][-1])
        self.assertTrue(d["refinement"]["cabinet"]["accepted"])

    def test_single_path_studio_must_survive_recall(self):
        original = refinement.read_preset(self.base)
        recalled = refinement.read_preset(self.base)
        refinement.apply(recalled, {"Studio.Cab1_Bus_Level": -12})
        with self.assertRaisesRegex(rig.Rejected, "Studio"):
            rig.verify_recall(original, recalled)

    def test_studio_flags_are_compared_to_the_import(self):
        for flag in ("Bypass", "Mute"):
            r = refinement.read_preset(self.base)
            r.find("Studio").set(flag, "1")
            rig.verify_recall(r, r)
            with self.assertRaisesRegex(rig.Rejected, "Studio"):
                rig.verify_recall(r, refinement.read_preset(self.base))

    def test_import_scores_auto_eq_before_applying_direction(self):
        from studio import Studio

        calls = []

        def check_target(session, audio, **kwargs):
            calls.append(kwargs.get("raw", False))
            return Studio.objective(session, audio, **kwargs)

        with (
            patch("engine.Session.objective", check_target),
            patch.object(
                precision,
                "residual",
                return_value=(np.ones_like(precision.GRID), {"applied": True}),
            ),
        ):
            _, d = self.job(
                "match",
                **self.args,
                base_preset=str(self.base),
                direction="less fizz",
                harmonic_ir=True,
                budget=11,
            )
        self.assertEqual(calls.count(True), 2)
        self.assertFalse(calls[-1])
        self.assertTrue(d["refinement"]["cabinet"]["accepted"])

    def test_single_tonex_stock_cab_and_arbitrary_rack(self):
        r = rig.build(dict(id="clean", name="Clean"), dict(gain=4))
        r.find("CabA").attrib.update(Bypass="0", CabModel="stock")
        cab = r.find("CabA/Cab")
        cab.clear()
        cab.set("MicLevel", "1")
        rack = r.find("RackMaster")
        rack.set("Bypass", "0")
        eq = rack.find("Slot0")
        eq.clear()
        eq.attrib.update(Bypass="0", Band400="1")
        ET.SubElement(rack, "Slot5", Bypass="0", Mix="25")
        ET.SubElement(r.find("RackA"), "Slot0", Bypass="0", Level="2")
        rig.verify_recall(r, r)
        for path, key in (
            ("CabA/Cab", "MicLevel"),
            ("RackMaster/Slot5", "Mix"),
            ("RackMaster/Slot0", "Band400"),
            ("RackA/Slot0", "Level"),
        ):
            back = ET.fromstring(ET.tostring(r))
            back.find(path).set(key, "3")
            with self.subTest(path=path), self.assertRaises(rig.Rejected):
                rig.verify_recall(r, back)

    def test_dry_recall_tolerance_stays_strict_until_a_time_effect_is_enabled(self):
        r = refinement.read_preset(self.base)
        bank = r.find("RackA")
        ET.SubElement(bank, "Slot0", Bypass="0", Drive="3")
        chorus = ET.SubElement(bank, "Slot1", Bypass="1", Rate="0.5")
        self.assertFalse(chain.has_modulation(r))
        chorus.set("Bypass", "0")
        self.assertTrue(chain.has_modulation(r))

    def test_hot_original_can_be_fixed_and_bad_final_has_actionable_advice(self):
        r = refinement.read_preset(self.base)
        r.find("Output").set("Output", "100")
        rig.save_preset(r, self.base)
        args = dict(self.args, base_preset=str(self.base))
        with self.assertRaisesRegex(rig.Rejected, "Output.Output in controls"):
            self.job("match", **args)
        _, d = self.job("match", **args, controls={"Output.Output": 0.1})
        self.assertTrue(any("Original preset exceeds" in w for w in d["warnings"]))
        self.assertTrue(d["clips"][-1]["verified"])

    def test_budget_accounts_for_stable_original_and_final(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            refinement.validate_precision(
                dict(
                    task="match",
                    base_preset=str(self.base),
                    budget=9,
                    vary={"Output.Output": [0.2]},
                )
            )

    def test_rack_options_checked_before_plugin_and_recalled(self):
        with patch.object(rig, "Host") as opened, self.assertRaisesRegex(ValueError, "Mode"):
            self.job(
                "match",
                **self.args,
                amps=["TestClean"],
                chain="single",
                ambience=True,
                delay_mode="LR",
            )
        opened.assert_not_called()
        template = rig.template("space")
        template.find("RackMaster/Slot1").attrib.update(Mode="Mono", Filter="2000")
        template.find("RackMaster/Slot2").attrib.update(Color="5000", Density="80")
        fx = dict(
            delay=6,
            room=5,
            delay_mode="LR",
            delay_filter=3200,
            reverb_color=4000,
            reverb_density=65,
        )
        with patch.object(rig, "template", return_value=template):
            r = rig.build(dict(id="clean", name="Clean"), dict(gain=4), self.left, fx)
        self.assertEqual(r.find("RackMaster/Slot1").get("Mode"), "LR")
        self.assertEqual(r.find("RackMaster/Slot2").get("Density"), "65")
        rig.verify_recall(r, r)
        back = ET.fromstring(ET.tostring(r))
        back.find("RackMaster/Slot1").set("Mode", "Mono")
        with self.assertRaisesRegex(rig.Rejected, "Mode"):
            rig.verify_recall(r, back)

    def test_invalid_edit_never_opens_plugin(self):
        for key in ("AmpA/Amp.ToneModelGUID", "CabA/Cab.CustomIRBufferL", "AmpA/Amp.Unknown"):
            with patch.object(rig, "Host") as opened, self.assertRaises(ValueError):
                self.job("match", **self.args, base_preset=str(self.base), controls={key: 1})
            opened.assert_not_called()

    def test_native_gain_and_specific_switches(self):
        d = self.palette.amps["TestClean"]
        d["attrib"].update(Gain_TestClean="9", Rhythm_TestClean="1", LeadVolume_TestClean="6")
        d["controls"]["gain"] = "Gain_TestClean"
        req = dict(
            amps=["TestClean"],
            gain=4.75,
            amp_controls={"TestClean": {"Rhythm_TestClean": 0, "LeadVolume_TestClean": 7.5}},
        )
        s = SimpleNamespace(r=req, opt=req.get)
        amps, _, _ = chainfit.candidates(s, self.palette, self.palette.support())
        spec = dict(paths=[chain.path(amps[0])])
        head = chain.build(spec, self.palette, [self.left]).find("AmpA/Amp")
        self.assertEqual(float(head.get("Gain_TestClean")), 4.75)
        self.assertEqual(head.get("Rhythm_TestClean"), "0")
        self.assertEqual(head.get("LeadVolume_TestClean"), "7.5")

    def test_locked_controls_and_fixed_ir_survive_search(self):
        h = stereo.plugin_ir(self.left)
        f, d = self.job(
            "match",
            **self.args,
            chain="single",
            amps=["TestClean"],
            amp_controls={"TestClean": {"Bass_TestClean": 7.25}},
            fixed_pedals=[dict(device="dev-drive", settings=dict(Drive=2))],
            pedals=[],
            cabinet_ir=self.save("Fixed", h),
            budget=8,
        )
        self.assertTrue(d["chain"]["selected"], d["excluded"])
        clip = next(c for c in d["clips"] if c.get("verified"))
        r = ET.parse(f / clip["preset"]).getroot()
        self.assertEqual(float(r.find("AmpA/Amp").get("Bass_TestClean")), 7.25)
        self.assertEqual(float(r.find("StompA1/Slot0").get("Drive")), 2)
        np.testing.assert_array_equal(sf.read(f / clip["ir"], always_2d=True)[0][:, 0], h)
