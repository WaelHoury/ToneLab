"""Complete chain search with an invented plugin and invented devices."""

import json
import unittest
from copy import deepcopy
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

import soundfile as sf

import app
import chain
import chainfit
import config
import native
import rig
import stereo
from config import read
from dsp import CENTERS, convolve, minimum_ir
from tests import synthetic as syn
from tests.test_resilience import Isolated

MODELS = [dict(id=k, name=k.title() + " amp", target=1) for k in syn.VOICES]


def cabinet(points):
    f, g = zip(*points, strict=True)
    h = minimum_ir(np.interp(np.log2(CENTERS), np.log2(f), g), True)
    return (h * 0.6 / abs(h).max()).astype("float32")


class Strict(syn.Plugin):
    """Fail the whole test when a cabinet is sent that the plugin would change."""

    def render(self, x, r):
        for path, h in syn.responses(r).items():
            assert not h[-2:].any(), f"Cabinet {path} has a tail AmpliTube clears"
        return super().render(x, r)


class Rigged(Isolated):
    def setUp(self):
        super().setUp()
        self.presets = self.root / "Presets"
        self.enterContext(patch.object(config, "PRESETS", self.presets))
        syn.install(config.TEMPLATES, self.presets)
        self.enterContext(patch.object(native, "catalog", return_value=MODELS))
        self.palette = chain.Palette(self.presets)
        self.left = cabinet([(80, -4), (150, 3), (800, -2), (2500, 3), (5000, -4), (9000, -20)])
        self.right = cabinet([(80, -6), (200, 0), (800, 1), (2500, 4), (5000, -1), (9000, -14)])

    def tonex(self, key, gain, *pedals):
        return chain.path(chain.tonex(next(m for m in MODELS if m["id"] == key), gain=gain), pedals)

    def dual(self):
        a = self.palette.pedal("acoustic-1", Mix=0.7, Body=6, Top=8, BodyType="2", ABC="B")
        spec = dict(
            paths=[self.tonex("clean", 3, a), self.tonex("lead", 5.5)],
            fx=dict(delay=8, ms=310, feedback=20),
        )
        irs = [np.c_[self.left, self.right], 0.4 * np.c_[self.right, self.left]]
        return chain.build(spec, self.palette, irs)

    def same_files(self, folder, clip):
        """The WAV copies must be the cabinets inside the preset, sample by sample."""
        saved = syn.responses(ET.parse(folder / clip["preset"]).getroot())
        files = [clip[k] for k in ("ir", "ir_b") if clip.get(k)]
        self.assertEqual(len(files), len(saved))
        for file, h in zip(files, saved.values(), strict=True):
            y = sf.read(folder / file, dtype="float32", always_2d=True)[0]
            np.testing.assert_array_equal(np.broadcast_to(y, h.shape), h)
            self.assertFalse(y[-2:].any())
            self.assertTrue(y[:-2].any())


class Devices(Rigged):
    def test_devices_are_learned_from_presets_with_their_own_limits(self):
        p = self.palette
        self.assertEqual(
            {d["kind"] for d in p.devices.values()} & set(chain.PEDALS), set(chain.PEDALS)
        )
        self.assertEqual(p.devices["compressor-1"]["ranges"]["Comp"], (10, 80))
        self.assertEqual(p.pedal("compressor-1", Comp=20)["settings"], dict(Comp=20))
        for key, settings, message in (
            ("compressor-1", dict(Comp=90), "between 10 and 80"),
            ("acoustic-1", dict(ABC="D"), "accepts A, B, C"),
            ("acoustic-1", dict(Pickup="H"), "only one saved value"),
            ("eq-1", dict(Band9=1), "no control named"),
            ("fuzz-1", {}, "Unknown device"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                p.pedal(key, **settings)
        s = p.support()
        self.assertTrue(all(s[k]["available"] for k in (*chain.PEDALS, "dual", "amps")))

    def test_missing_devices_are_reported_not_guessed(self):
        s = chain.Palette(self.root / "Nothing").support()
        self.assertFalse(s["acoustic"]["available"])
        self.assertIn("Save one AmpliTube preset", s["acoustic"]["reason"])
        self.assertFalse(s["amps"]["available"])

    def test_dual_layout_routes_two_amps_with_separate_cabinets(self):
        r = self.dual()
        self.assertEqual(r.find("Chain").get("Preset"), "Chain12")
        self.assertEqual(
            [r.find(f"Cab{k}/Cab").get("CustomIRCabID") for k in "AB"], ["0", "1"]
        )
        sides = [r.find("CabA/Cab").get("CustomIRBuffer" + k) for k in "LR"]
        self.assertNotEqual(*sides)
        heard = np.frombuffer(rig.decode(sides[1]), "<f4")[2:]
        np.testing.assert_array_equal(heard, self.right)
        # Four different responses must still fit in one program.
        x = deepcopy(r)
        ET.indent(x, space="")
        self.assertLess(len(ET.tostring(x)), 65530)

    def test_every_active_control_is_compared_on_recall(self):
        r = self.dual()
        rig.verify_recall(r, deepcopy(r))
        for path, key, value in (
            ("Chain", "Preset", "Chain11"),
            ("StompB1/Slot0", "Mix", "0.69"),
            ("StompB1/Slot0", "ABC", "A"),
            ("StompB1/Slot0", "Bypass", "1"),
            ("StompB1", "Stomp0", "another-device"),
            ("StompB1", "Bypass", "1"),
            ("AmpB/Amp", "ToneModelGUID", "clean"),
            ("AmpB/Amp", "Gain", "5"),
            ("AmpB", "Mute", "1"),
            ("CabB/Cab", "CustomIRCabID", "0"),
            ("CabB/Cab", "CustomIRBufferR", r.find("CabB/Cab").get("CustomIRBufferL")),
            ("CabA/Cab", "Volume", "-10"),
            ("Studio", "Cab2_Bus_Pan", "1"),
            ("Studio", "Cab2_Room_Mute", "0"),
            ("RackMaster/Slot1", "DelayTime", "300"),
            ("Input", "Input", "1.2"),
        ):
            with self.subTest(path=path, key=key), self.assertRaises(rig.Rejected):
                back = deepcopy(r)
                back.find(path).set(key, value)
                rig.verify_recall(r, back)
        back = deepcopy(r)
        back.find("StompA1/Slot2").attrib.update(syn.ACOUSTIC)
        with self.assertRaisesRegex(rig.Rejected, "became active"):
            rig.verify_recall(r, back)

    def test_native_amps_keep_their_saved_controls(self):
        key = next(iter(self.palette.amps))
        amp = chain.native(self.palette, key, volume=6)
        r = chain.build(dict(paths=[chain.path(amp)]), self.palette, [self.left])
        self.assertEqual(r.find("AmpA/Amp").get("Volume_TestClean"), "6")
        self.assertNotIn("ToneModelGUID", r.find("AmpA/Amp").attrib)
        back = deepcopy(r)
        back.find("AmpA/Amp").set("Volume_TestClean", "5")
        with self.assertRaises(rig.Rejected):
            rig.verify_recall(r, back)


class Search(Rigged):
    def recordings(self, seconds=8):
        di, _ = syn.arpeggio(26, 0.27, 1)
        y = syn.simulate(di, self.dual())
        return dict(
            reference=self.save("Reference", 0.5 * y / abs(y).max()),
            di=self.save("DI", di),
            seconds=seconds,
            mode="at5",
            allow_plugin=True,
            models=[m["id"] for m in MODELS],
        )

    def test_finds_a_verified_chain_that_beats_the_starting_rig(self):
        with patch.object(rig, "Host", Strict):
            folder, r = self.job(
                "match", chain="auto", budget=22, amps=["Not an amp"], **self.recordings()
            )
        d = r["chain"]
        self.assertLessEqual(d["renders_used"], 22)
        best = next(c for c in r["clips"] if c["file"] == d["selected"])
        start = next(c for c in r["clips"] if c["role"] == "baseline")
        self.assertLess(best["fit"]["error"], 0.75 * start["fit"]["error"])
        self.assertLess(best["held"]["error"], start["held"]["error"])
        self.assertTrue(best["verified"])
        self.assertIn(best["confidence"]["level"], ("high", "medium"))
        self.assertGreater(best["strings"]["fit"]["pairs"], 12)
        self.assertEqual([v["name"] for v in d["comparison"]][0], start["name"])
        self.assertEqual(d["unsupported"][0]["name"], "Not an amp")
        # Every stage explains itself to another program.
        self.assertTrue({"amps", "pedals and controls", "complete chain"} <= {
            v["stage"] for v in d["stages"]
        })
        for row in d["stages"]:
            self.assertIn(row["status"], ("accepted", "rejected", "failed", "skipped"))
            self.assertTrue(row["status"] == "accepted" or row["reason"])
            if row["status"] != "skipped":
                self.assertIn("error", row)
        json.dumps(d, allow_nan=False)
        # The saved file is the verified file, and it renders the exported take.
        saved = folder / best["preset"]
        self.assertTrue(app.report(folder)["clips"][-1]["verified"])
        log = read(folder / saved.name.replace("ToneLab", "Chain").replace(".at5p", ".json"))
        self.assertEqual(log["digest"], best["digest"])
        self.assertIn("Strings.csv", r["artifacts"])
        self.assertIn(log["preset"].replace("ToneLab", "Chain").replace(".at5p", ".json"),
                      r["artifacts"])
        self.assertIn("stages", app.chain_summary(d))
        self.same_files(folder, best)

    def test_explicit_dual_selects_two_amps(self):
        with patch.object(rig, "Host", Strict):
            folder, r = self.job("match", chain="dual", budget=16, **self.recordings(6))
        d = r["chain"]
        best = next(c for c in r["clips"] if c["file"] == d["selected"])
        self.assertEqual(best["layout"], "dual")
        self.assertEqual(len(d["settings"]["paths"]), 2)
        self.assertEqual(d["second_amp"], dict(used=True, reason="Requested."))
        self.same_files(folder, best)
        # The single amp is still there to compare with, under its own name.
        other = d["alternatives"][0]
        self.assertEqual((other["layout"], len(other["settings"]["paths"])), ("single", 1))
        self.assertTrue(other["name"].startswith("Alternative · single amp"))
        self.assertEqual(
            [v["status"] for v in d["comparison"]], ["starting rig", "selected", "alternative"]
        )
        self.assertFalse(any("No two-amp chain" in w for w in r["warnings"]))

    def refused(self, reason, budget=8, host=Strict):
        """An explicit two-amp request that fails has no selected chain, and says why."""
        with patch.object(rig, "Host", host):
            folder, r = self.job("match", chain="dual", budget=budget, **self.recordings(6))
        d = r["chain"]
        self.assertIsNone(d["selected"])
        self.assertNotIn("settings", d)
        self.assertNotIn("confidence", d)
        self.assertFalse(d["second_amp"]["used"])
        self.assertIn(reason, d["second_amp"]["reason"])
        warning = next(w for w in r["warnings"] if "No two-amp chain was selected" in w)
        self.assertIn(reason, warning)
        failed = [v for v in d["stages"] if v["status"] == "failed"]
        self.assertTrue(any(reason in v["reason"] or v["reason"] in warning for v in failed))
        # The working single amp stays usable, but nothing calls it the result.
        (other,) = d["alternatives"]
        clip = next(c for c in r["clips"] if c["file"] == other["file"])
        self.assertTrue(clip["verified"])
        self.assertEqual((clip["layout"], other["layout"]), ("single", "single"))
        self.assertTrue(clip["name"].startswith("Alternative · single amp"))
        self.assertIn(other["file"] + " is a verified single-amp alternative", warning)
        self.assertEqual([v["status"] for v in d["comparison"]], ["starting rig", "alternative"])
        self.assertEqual(r["verified_presets"], 1)
        self.same_files(folder, clip)
        json.dumps(d, allow_nan=False)
        return d

    def test_explicit_dual_without_a_pair_selects_nothing(self):
        with patch.object(chainfit.Search, "pair", return_value=None):
            self.refused("No two amp settings could be blended")

    def test_explicit_dual_without_budget_for_a_pair_selects_nothing(self):
        with patch.object(chainfit.Search, "pair", side_effect=chainfit.Spent):
            self.refused("The render budget ran out")

    def test_explicit_dual_that_cannot_be_assembled_selects_nothing(self):
        original = chainfit.Search.assemble

        def assemble(search, state, *args):
            if len(state["paths"]) == 2:
                raise rig.Rejected("Synthetic assembly failure")
            return original(search, state, *args)

        with patch.object(chainfit.Search, "assemble", assemble):
            self.refused("Synthetic assembly failure", 10)

    def test_explicit_dual_that_fails_its_final_recall_selects_nothing(self):
        class Forgetful(Strict):
            def __init__(self):
                super().__init__()
                self.alter = self.lose

            @staticmethod
            def lose(r):
                # Only the finished preset has an output level of its own.
                dual = r.find("Chain").get("Preset") == "Chain12"
                if dual and float(r.find("Output").get("Output")) != 1:
                    r.find("CabB/Cab").set("Volume", "-3")

        d = self.refused("failed its final recall", 10, Forgetful)
        self.assertIn("Volume", d["second_amp"]["reason"])

    def test_auto_still_falls_back_to_one_amp(self):
        with (
            patch.object(rig, "Host", Strict),
            patch.object(chainfit.Search, "pair", return_value=None),
        ):
            _, r = self.job("match", chain="auto", budget=8, **self.recordings(6))
        d = r["chain"]
        best = next(c for c in r["clips"] if c["file"] == d["selected"])
        self.assertEqual(best["layout"], "single")
        self.assertTrue(best["name"].startswith("Single amp"))
        self.assertEqual(d["alternatives"], [])
        self.assertFalse(d["second_amp"]["used"])
        self.assertIn("No two amp settings could be blended", d["second_amp"]["reason"])
        self.assertFalse(any("No two-amp chain" in w for w in r["warnings"]))

    def test_a_second_amp_must_help_on_unseen_audio(self):
        from chainfit import second_amp

        one = dict(error=1.4, crossed=2.09)
        for error, crossed, keep in ((1.1, 2.0, False), (1.5, 1.2, False), (1.1, 1.5, True)):
            with self.subTest(error=error, crossed=crossed):
                decision, reason = second_amp(one, dict(error=error, crossed=crossed))
                self.assertIs(decision, keep)
                self.assertTrue(reason)

    def test_a_chain_that_fails_recall_is_never_saved(self):
        class Forgetful(syn.Plugin):
            def __init__(self):
                super().__init__()
                self.alter = self.lose

            @staticmethod
            def lose(r):
                if r.find("CabA").get("Bypass") == "0":
                    r.find("CabA/Cab").set("Volume", "-3")

        with patch.object(rig, "Host", Forgetful):
            folder, r = self.job("match", chain="single", budget=8, **self.recordings(6))
        self.assertEqual(r["verified_presets"], 0)
        self.assertFalse(list(folder.glob("*.at5p*")))
        self.assertTrue(any("Volume changed" in v["reason"] for v in r["excluded"]))
        self.assertTrue(any("No chain passed" in w for w in r["warnings"]))

    def test_nothing_usable_never_opens_the_plugin(self):
        job = dict(self.recordings(6), models=["missing"])
        with patch.object(rig, "Host") as host:
            _, r = self.job("match", chain="dual", amps=["Unknown"], **job)
        host.assert_not_called()
        self.assertEqual(len(r["chain"]["unsupported"]), 2)
        self.assertIn("AmpliTube was not opened", " ".join(r["warnings"]))

    def test_mono_cancellation_from_wide_cabinets_is_corrected(self):
        h = np.c_[self.left, -0.8 * self.left]
        di, _ = syn.arpeggio(16, 0.27, 1)
        s = type("S", (), {})()
        s.r, s.warnings, s.trials = {}, [], []
        s.objective = lambda y: dict(error=1.0, components={})
        s.note = s.check_cancel = lambda *a: None
        search = object.__new__(chainfit.Search)
        search.s, search.host, search.palette, search.x = s, syn.Plugin(), self.palette, di
        search.stereo, search.trim, search.used, search.stages = True, 0, 0, []
        state = dict(paths=[self.tonex("clean", 3)], irs=[h], error=1.0)
        r = chain.build(search.spec(state), self.palette, [h])
        fixed = search.mono(dict(state, audio=syn.simulate(di, r)))
        self.assertFalse(fixed["mono"]["before"]["safe"])
        self.assertTrue(fixed["mono"]["corrected"])
        self.assertTrue(fixed["mono"]["after"]["safe"])


class Tails(Rigged):
    """AmpliTube clears the last two samples of every custom cabinet it saves."""

    def test_two_amp_cabinets_keep_their_tail_with_delay_and_polarity(self):
        di, _ = syn.arpeggio(16, 0.27, 1)
        a = syn._shape(di, [(80, 1), (700, 0), (3000, -2), (8000, -3)]).astype("float32")
        ref = np.c_[a, 0.8 * a]
        # The second amp arrives early, or upside down. Its cabinet makes up for that.
        early = np.r_[a[40:], np.zeros(40, "float32")]
        cases = (early, "delay", 0.0), (early, "delay", 1.0), (-a, "polarity", 1.0)
        for b, moved, width in cases:
            ha, hb, y, info = stereo.design_paths(
                ref, a[:, None], b[:, None], None, 1.0, 0, width
            )
            self.assertNotEqual(info["phase"][moved], dict(delay=0, polarity=1)[moved])
            for h in (ha, hb):
                self.assertEqual((h.shape, h.dtype), ((2048, 2), np.float32))
                self.assertFalse(h[-2:].any())
                self.assertTrue(abs(h[:2046]).max() > 0.01)
            # The reported audio is the audio of the finished cabinets.
            np.testing.assert_array_equal(y, convolve(a[:, None], ha) + convolve(b[:, None], hb))

    def test_only_the_tail_is_cleared_and_the_input_is_left_alone(self):
        h = np.full((2048, 2), 0.25, "float32")
        y = stereo.plugin_ir(h)
        self.assertTrue((h == 0.25).all())
        self.assertTrue((y[:2046] == 0.25).all())
        self.assertFalse(y[2046:].any())
        self.assertEqual(stereo.plugin_ir(h[:, 0]).shape, (2048,))

    def test_recall_still_compares_every_other_sample(self):
        r = chain.build(dict(paths=[self.tonex("clean", 3)]), self.palette, [
            stereo.plugin_ir(np.c_[self.left, self.right])
        ])
        back = deepcopy(r)
        syn.flush(back)
        rig.verify_recall(r, back)
        # One more cleared or changed sample is a different cabinet.
        for index in (0, 1000, -3):
            changed = deepcopy(r)
            node = changed.find("CabA/Cab")
            raw = np.frombuffer(rig.decode(node.get("CustomIRBufferR")), "<f4").copy()
            raw[2:][index] += 1e-6
            node.set("CustomIRBufferR", rig.encode(raw.tobytes()))
            with self.subTest(index=index), self.assertRaises(rig.Rejected):
                rig.verify_recall(r, changed)
        # A cabinet with an audible tail is refused, as before.
        loud = np.c_[self.left, self.right]
        loud[-2:] = 1e-4
        r = chain.build(dict(paths=[self.tonex("clean", 3)]), self.palette, [loud])
        back = deepcopy(r)
        syn.flush(back)
        with self.assertRaises(rig.Rejected):
            rig.verify_recall(r, back)

    def test_saved_models_without_a_chain_search_keep_their_cabinet(self):
        di, _ = syn.arpeggio(20, 0.27, 1)
        y = syn.simulate(di, self.dual())
        job = dict(
            reference=self.save("Reference", 0.5 * y / abs(y).max()),
            di=self.save("DI", di),
            mode="at5",
            allow_plugin=True,
            budget=2,
            stereo_ir=True,
        )
        # An amp-only model gets its cabinet first. A complete one gets a replacement.
        for target in (1, 3):
            models = [dict(m, target=target) for m in MODELS[:1]]
            with (
                self.subTest(target=target),
                patch.object(rig, "Host", Strict),
                patch.object(native, "catalog", return_value=models),
            ):
                folder, r = self.job("match", 5, models=[models[0]["id"]], **job)
                self.assertEqual((r["verified_presets"], r["excluded"]), (1, []))
                clip = r["clips"][-1]
                self.assertTrue(clip["verified"])
                self.assertTrue(any(t["phase"] == "cabinet" for t in r["trials"]))
                self.same_files(folder, clip)


if __name__ == "__main__":
    unittest.main()
