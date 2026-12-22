"""Offline adapter checks. All XML, audio, catalog rows and host responses are synthetic."""

import hashlib
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import numpy as np

import native
import rig
from config import SR
from engine import Session

MODEL = dict(id="amp-with-cab", name="Test amp", target=3)
AMP_ONLY = dict(id="amp-only", name="Direct test", target=1)
FX = dict(delay=12, ms=314.3, feedback=17, room=9, decay=1.6, chorus=2, rate=0.8)
TEMPLATE = """<Preset Format="at5p">
  <Chain Preset="Chain11"/><MetaInfo/><Input/><Output/><StompA1/><StompA2><Slot0 Bypass="0"/></StompA2><RackA/>
  <AmpA Bypass="1"><Amp ToneModelGUID="placeholder"/></AmpA>
  <CabA><Cab CustomIRBufferL="placeholder"/></CabA>
  <RackMaster>
    <Slot0 ChorusLevel="0" Rate="1"/><Slot1 DelayTime="300" Feedback="0" Mix="0"/>
    <Slot2 DecayTime="1" Mix="0"/><Slot3 Bypass="0"/>
  </RackMaster>
</Preset>"""


class RigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for key in ("native", "space"):
            (self.folder / (key + ".at5p")).write_text(TEMPLATE, encoding="utf-8")
        self.enterContext(patch.object(rig, "TEMPLATES", self.folder))
        self.enterContext(patch.object(native, "catalog", return_value=[MODEL, AMP_ONLY]))
        self.index = self.enterContext(patch.object(Session, "stage"))
        self.ir = np.zeros(2048, np.float32)
        self.ir[0] = 0.65
        self.expected = rig.build(MODEL, dict(gain=4.5, comp=True), self.ir, FX)
        t = np.arange(SR) / SR
        self.di = (
            0.1 * np.sin(440 * np.pi * t) + 0.015 * np.random.default_rng(42).standard_normal(SR)
        ).astype("float32")
        self.y = np.tanh(np.column_stack((self.di, self.di)) * 1.8)

    def test_recall_enforces_active_parameters(self):
        r = self.expected
        self.assertEqual(r.find("RackA").get("Bypass"), "0")
        self.assertEqual(r.find("StompA2").get("Bypass"), "1")
        self.assertEqual(r.find("RackMaster/Slot3").get("Bypass"), "1")
        self.assertEqual(r.find("AmpA").get("Bypass"), "0")
        for path, key, value in [
            ("AmpA/Amp", "ToneModelGUID", "previous-model"),
            ("AmpA/Amp", "ModelEnable", "Off"),
            ("AmpA/Amp", "CabVIREnable", "On"),
            ("AmpA/Amp", "Gain", "nan"),
            ("AmpA/Amp", "CompPosition", "Pre"),
            ("AmpA/Amp", "CompAttack", "7"),
            ("AmpA/Amp", "CompMakeUp", "2"),
            ("AmpA/Amp", "CompThreshold", "-12"),
            ("Output", "Output", "0"),
            ("StompA2", "Bypass", "0"),
            ("RackMaster/Slot0", "Rate", "2"),
            ("RackMaster/Slot0", "ChorusLevel", "5"),
            ("RackMaster/Slot1", "DelayTime", "350"),
            ("RackMaster/Slot1", "Mix", "0"),
            ("RackMaster/Slot1", "Feedback", "25"),
            ("RackMaster/Slot2", "DecayTime", "0.5"),
            ("RackMaster/Slot2", "Mix", "4"),
            ("CabA/Cab", "Volume", "-3"),
            ("CabA/Cab", "CustomIRBufferL", "invalid"),
        ]:
            with self.subTest(path=path, key=key):
                returned = deepcopy(r)
                returned.find(path).set(key, value)
                with self.assertRaises(rig.Rejected):
                    rig.verify_recall(r, returned)

    def test_recall_allows_rounding_and_bypassed_settings(self):
        returned = deepcopy(self.expected)
        returned.find("RackMaster/Slot1").set("DelayTime", "314")
        returned.find("AmpA/Amp").set("Gain", "4.50001")
        returned.find("RackMaster/Slot2").set("DecayTime", "1.600003")
        rig.verify_recall(self.expected, returned)
        dry = rig.build(MODEL, dict(gain=4.5), fx=dict(delay=0, room=0, chorus=0))
        self.assertEqual(dry.find("RackMaster").get("Bypass"), "1")
        returned = deepcopy(dry)
        returned.find("RackMaster/Slot1").set("DelayTime", "120")
        rig.verify_recall(dry, returned)

    def test_ir_checks_both_channels_and_all_samples(self):
        field = "CustomIRBufferR"
        returned = deepcopy(self.expected)
        cab = returned.find("CabA/Cab")
        data = np.frombuffer(rig.decode(cab.get(field)), dtype="<f4").copy()
        data[-1] = 5e-9
        cab.set(field, rig.encode(data.tobytes()))
        rig.verify_recall(self.expected, returned)
        data[-1] = 0.001
        cab.set(field, rig.encode(data.tobytes()))
        with self.assertRaises(rig.Rejected):
            rig.verify_recall(self.expected, returned)

    def test_audio_and_repeatability(self):
        rig.check_audio(self.di, self.y)
        for bad in (
            self.y[:100],
            self.y * np.nan,
            np.zeros_like(self.y),
            np.column_stack((self.di, self.di)),
        ):
            with self.assertRaises(rig.Rejected):
                rig.check_audio(self.di, bad)
        # A small moving delay is allowed. Changed gain or a displaced envelope fails.
        wet = self.y + 0.05 * np.roll(self.y, 100, axis=0)
        other = self.y + 0.05 * np.roll(self.y, 145, axis=0)
        self.assertTrue(rig.repeatable(wet, other, wet=True))
        self.assertFalse(rig.repeatable(wet, other * 1.6, wet=True))
        shaped = self.y.copy()
        shaped[: SR // 2] *= 0.45
        self.assertFalse(rig.repeatable(shaped, np.roll(shaped, SR // 2, axis=0), wet=True))

    def test_unsupported_selection_never_opens_host(self):
        session = Session(
            dict(task="scan", mode="at5", models=["missing", "amp-only"]),
            self.folder,
            lambda *args: None,
        )
        with patch.object(rig, "Host") as host:
            native.run_native(session)
            host.assert_not_called()
        self.index.assert_not_called()
        self.assertEqual(len(session.excluded), 2)
        self.assertEqual(session.result["plugin_passes"], 0)

    def test_vst_paths_are_checked_before_loading(self):
        paths = [self.folder / "exists.vstpreset", self.folder / "missing.vstpreset"]
        paths[0].write_bytes(b"synthetic")
        fake = SimpleNamespace(load_plugin=Mock())
        with (
            patch.dict(sys.modules, {"pedalboard": fake}),
            patch("config.ik_idle") as idle,
            patch("config.vst_location"),
            self.assertRaises(ValueError),
        ):
            list(rig.standard_batch("tonex", paths, self.di, lambda *args: None))
        idle.assert_not_called()
        fake.load_plugin.assert_not_called()

    def render_session(self, final_passes):
        session = Session(
            dict(task="reamp", mode="at5", models=["missing", MODEL["id"]]),
            self.folder,
            lambda *args: None,
        )
        session.di, session.fingerprint = self.di, "synthetic"
        # Keep Host.stable real, without constructing a vendor host or calling its API.
        host = object.__new__(rig.Host)
        host.n = 0
        outputs = iter([self.y, self.y, self.y, *final_passes])

        def render(di, preset):
            host.n += 1
            rig.verify_recall(preset, deepcopy(preset))
            return next(outputs)

        host.render = render
        with patch.object(rig, "Host", return_value=host):
            native.run_native(session)
        return session

    def test_saved_preset_needs_two_matching_recalls(self):
        session = self.render_session([self.y, self.y])
        self.assertEqual(session.result["plugin_passes"], 5)
        self.assertEqual(session.result["models_checked"], 1)
        self.assertEqual(len(session.excluded), 1)
        clip = session.clips[0]
        self.assertTrue(clip["verified"])
        preset = (self.folder / clip["preset"]).read_bytes()
        self.assertEqual(hashlib.sha256(preset).hexdigest(), clip["digest"])
        self.assertEqual(ET.fromstring(preset).find("AmpA/Amp").get("ToneModelGUID"), MODEL["id"])

    def test_unstable_or_unsafe_final_leaves_no_preset(self):
        for passes in ([self.y, self.y * 0.5] * 2, [self.y, self.y * 8]):
            with self.subTest(attempts=len(passes)):
                session = self.render_session(passes)
                self.assertFalse(session.clips)
                self.assertEqual(len(session.excluded), 2)
                self.assertFalse(list(self.folder.glob("ToneLab-*")))


if __name__ == "__main__":
    unittest.main()
