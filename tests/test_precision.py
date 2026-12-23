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

    def test_single_sample_click_is_local(self):
        x = np.linspace(0.01, 0.05, 4800, dtype="float32")
        x[1000] = 0.8
        y, d = precision.cleanup(x, "repair")
        self.assertEqual(d["click_count"], 1)
        self.assertLess(y[1000], 0.05)
        np.testing.assert_array_equal(np.flatnonzero(y != x), [1000])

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
        self.assertEqual(d["plugin_passes"], 6)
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
