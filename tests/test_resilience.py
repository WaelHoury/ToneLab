"""Regressions from independent review and input boundary testing. No installed plugins."""

import io
import json
import struct
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

import app
import assist
import audioio
import config
import desktop
import dsp
import engine
import native
import rig
from benchmark import color, echo, phrase
from config import SR, dump, read
from tests.test_rig import AMP_ONLY, MODEL, TEMPLATE


class Isolated(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for k, v in dict(
            BASE=self.root,
            DATA=self.root,
            RUNS=self.root / "sessions",
            INDEX=self.root / "index.sqlite",
            TEMPLATES=self.root / "templates",
            LIBRARY=self.root / "IK.db",
            MEDIA=self.root / "media",
        ).items():
            self.enterContext(patch.object(config, k, v))
        config.init()
        for module in (engine, app):
            self.enterContext(patch.object(module, "RUNS", config.RUNS))
        self.enterContext(patch.object(desktop, "MEDIA", config.MEDIA))
        self.enterContext(patch.object(rig, "TEMPLATES", config.TEMPLATES))
        self.enterContext(patch.object(native, "catalog", return_value=[MODEL, AMP_ONLY]))
        for key in ["native", "space"]:
            (config.TEMPLATES / (key + ".at5p")).write_text(TEMPLATE, encoding="utf-8")
        self.x = color(phrase(760, 9)) * 0.28
        self.p = self.save("Lead", self.x)

    def save(self, name, signal):
        p = self.root / (name + ".wav")
        audioio.wav(p, signal, True)
        return str(p)

    def job(self, task, seconds=6, **kw):
        f = engine.folder_new()
        return f, engine.Session(dict(task=task, seconds=seconds, **kw), f, lambda *a: None).run()


class Recordings(Isolated):
    def test_one_input_and_antiphase_preserve_recorded_gain(self):
        for j, (left, right) in enumerate(
            [(self.x, self.x * 0), (self.x * 0, self.x), (self.x, -self.x)]
        ):
            p = self.save("stereo" + str(j), np.c_[left, right])
            folder, r = self.job("profile", 9, di=p)
            actual = sf.read(folder / r["clips"][0]["file"], dtype="float32")[0]
            np.testing.assert_array_equal(actual, self.x)
            self.assertTrue(any("DI channel" in w for w in r["warnings"]))

    def test_quiet_input_and_clipping(self):
        a = self.save("quiet", self.x * 1e-4)
        b = self.save("hot", np.clip(self.x * 10, -1, 1))
        f, d = self.job("compare", wet=[a, b, self.p])
        self.assertTrue(any("quiet" in w for w in d["warnings"]))
        self.assertTrue(any("clipping" in w for w in d["warnings"]))
        self.assertLess(
            np.ptp([audioio.loudness(audioio.load(f / c["audition"])) for c in d["clips"]]), 0.02
        )
        self.assertAlmostEqual(d["clips"][0]["peak_db"] - d["clips"][2]["peak_db"], -80, places=2)

    def test_shared_duration_including_optional_di(self):
        p = self.save("short", self.x[: 5 * SR])
        _, d = self.job("compare", 8, reference=self.p, di=p, wet=[p, self.p])
        self.assertEqual({c["duration"] for c in d["clips"]}, {5})
        self.assertEqual([c["held"]["error"] for c in d["clips"][-2:]], [0, 0])
        self.assertTrue(any("Unequal lengths" in w for w in d["warnings"]))

    def test_silent_fitting_or_reserved_passage(self):
        x = self.x.copy()
        x[: 6 * SR] = 0
        y = self.x.copy()
        y[round(8 * 0.72 * SR) :] = 0
        p = self.save("late", x)
        q = self.save("short", y)
        _, d = self.job("compare", 8, reference=self.p, wet=[self.p, p, q])
        self.assertIsNone(d["clips"][2]["fit"])
        self.assertIsNone(d["clips"][3]["held"])
        self.assertEqual(d["clips"][3]["fit"]["error"], 0)
        with patch.object(rig, "Host") as fake, self.assertRaisesRegex(ValueError, "DI is silent"):
            self.job(
                "match",
                8,
                reference=self.p,
                di=p,
                mode="at5",
                allow_plugin=True,
                models=[MODEL["id"]],
            )
        fake.assert_not_called()
        self.assertEqual(config.prints(), {})

    def test_all_ir_outputs_and_match_limit_warning(self):
        takes = [self.p] * 5
        f, d = self.job("ir", 1, reference=self.p, wet=takes)
        self.assertEqual(len(list(f.glob("Filter-*.wav"))), 5)
        for strength in [0, 1.25]:
            f, d = self.job("match", 1, reference=self.p, wet=takes, strength=strength)
            self.assertEqual(len([c for c in d["clips"] if c["role"] == "baseline"]), 3)
            self.assertTrue(any("three closest" in s for s in d["warnings"]))

    def test_reel_handles_rests_and_rounded_lengths(self):
        x = self.x[: round(5.5 * SR)].copy()
        x[: 4 * SR] = 0
        p = self.save("rest", x)
        for takes, n in [
            ([p, p], 4),
            ([p, self.p], 1),
            ([self.save("499ms", self.x[:23950]), self.p], 1),
        ]:
            f, d = self.job("compare", 6, wet=takes)
            r = assist.reel(f, n)
            self.assertTrue(len(r["order"]) >= 2)
            self.assertGreater(sf.read(r["file"])[0].std(), 0.001)

    def test_invalid_options_and_names(self):
        for opts in (
            dict(channel="mid"),
            dict(wet=[None]),
            dict(budget=0.5),
            dict(amp_only="false"),
            dict(low=44),
            dict(models=[""]),
            dict(seconds=float("nan")),
            dict(wet=[self.p] * 33),
        ):
            with self.assertRaises(ValueError):
                engine.limits(dict(task="match", **opts))
        with self.assertRaises(ValueError):
            audioio.load(self.p, channel="wrong")
        with self.assertRaisesRegex(ValueError, "local"):
            audioio.load("https://example.invalid/test.wav")
        multi = self.save("surround", np.tile(self.x[:, None], (1, 6)))
        with self.assertRaisesRegex(ValueError, "stereo"):
            audioio.load(multi)

    def test_downtuned_and_high_pitches(self):
        for freq in [46.25, 55.0, 61.735, 1318.51, 1567.9, 1760]:
            phase = 2 * np.pi * np.arange(SR) * freq / SR
            x = np.tanh(0.06 * np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.28 * np.sin(3 * phase))
            hz = np.median(np.asarray(dsp.track(x, 45))[:, 1])
            self.assertLess(abs(1200 * np.log2(hz / freq)), 4)

    def test_delay_boundaries(self):
        for ms in [50, 900]:
            d = dsp.effects(echo(self.x, ms, mix=0.4))["delay"]
            self.assertTrue(d)
            self.assertLessEqual(abs(d["ms"] - ms), 1)


class Recovery(Isolated):
    def test_failed_or_cancelled_batch_commits_nothing(self):
        with self.assertRaises(ValueError):
            self.job("scan", 1, wet=[self.p, "missing.wav"], models=["a", "b"])
        self.assertEqual(config.prints(), {})
        f = engine.folder_new()

        def cancel(msg, p):
            if p > 0.94:
                raise InterruptedError()

        with self.assertRaises(InterruptedError):
            engine.Session(dict(task="scan", wet=[self.p], seconds=1), f, cancel).run()
        self.assertFalse((f / "result.json").exists())
        self.assertEqual(config.prints(), {})

    def test_corrupt_rows_and_legacy_catalog_do_not_hide_good_data(self):
        f, d = self.job("analyze", 1, reference=self.p)
        self.job("scan", 1, wet=[self.p], models=["valid"])
        config.store_prints(
            [("stale", "source", "amp", "rendered", {"metrics": {}, "spectrum": [1, 2, 3]})]
        )
        config.LIBRARY.write_bytes(b"Unsupported local database")
        self.assertEqual(
            [r["guid"] for r in assist.shortlist(f, "balanced", 5)["measured"]], ["valid"]
        )
        config.store_prints([("valid", "elsewhere", "amp", "rejected", dict(name="bad"))])
        self.assertEqual(config.prints("external")["valid"]["status"], "rejected")

    def test_invalid_history_and_missing_verified_file(self):
        good, d = self.job("analyze", 1, reference=self.p)
        broken = engine.folder_new()
        r = deepcopy(d)
        r["id"] = broken.name
        del r["reference"]["pitch"]
        dump(broken / "result.json", r)
        for v in ("null", "[]", '{"created":NaN}', "bad data"):
            (engine.folder_new() / "result.json").write_text(v, encoding="utf-8")
        self.assertEqual([c["id"] for c in app.history()], [good.name])
        d["clips"][0].update(preset="ToneLab-01.at5p", verified=True, digest="stale")
        dump(good / "result.json", d)
        c = app.report(good)["clips"][0]
        self.assertFalse(c["verified"])
        self.assertNotIn("preset", c)

    def test_worker_crash_persists_failure(self):
        folder = engine.folder_new()
        dump(folder / "state.json", dict(status="working"))
        self.assertEqual(app.state(folder, SimpleNamespace(poll=lambda: 1))["status"], "failed")
        self.assertEqual(read(folder / "state.json")["status"], "failed")

    def test_stdin_bom(self):
        sample = "\ufeff" + json.dumps({"task": "profile", "title": "音色"})
        with (
            patch.object(app, "init"),
            patch.object(sys, "argv", ["app.py", "run", "-"]),
            patch.object(sys, "stdin", io.StringIO(sample)),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(app, "run_cli", return_value={}) as run,
        ):
            app.main()
            run.assert_called_once_with({"task": "profile", "title": "音色"})


class Rendering(Isolated):
    def test_wrong_chain_bypass_and_inverted_or_swapped_channels(self):
        preset = rig.build(MODEL, dict(gain=4))
        for path, key, val in [
            ("Chain", "Preset", "Chain12"),
            ("AmpA", "Mute", "1"),
            ("AmpA", "Bypass", "1"),
        ]:
            altered = deepcopy(preset)
            altered.find(path).set(key, val)
            with self.assertRaises(rig.Rejected):
                rig.verify_recall(preset, altered)
        a = self.x[:SR]
        stereo = np.c_[a, a]
        for x, y in [(stereo, -stereo), (stereo, np.c_[a, -a]), (np.c_[a, 0 * a], np.c_[0 * a, a])]:
            self.assertFalse(rig.repeatable(x, y, True))
        for y in (np.c_[a, a * 0], np.c_[-a, -a]):
            with self.assertRaises(rig.Rejected):
                rig.check_audio(a, y)

    def test_scan_active_tail_and_full_profile_identity(self):
        x = self.x.copy()
        x[: 6 * SR] = 0
        p = self.save("late", x)
        prof, _ = self.job("profile", 8.9, di=p)
        analysis, _ = self.job("analyze", 6, reference=self.p)

        class Host:
            n = 0

            def stable(self, di, preset):
                if di.std() < 1e-6:
                    raise AssertionError("Silent probe")
                return np.column_stack([np.tanh(3 * di)] * 2)

        with patch.object(rig, "Host", Host):
            _, d = self.job(
                "scan",
                8.9,
                mode="at5",
                allow_plugin=True,
                di=str(prof / "Take-01.wav"),
                models=[MODEL["id"]],
            )
        self.assertAlmostEqual(d["model_window"]["start_s"], 2.9)
        self.assertTrue(
            assist.shortlist(analysis, "balanced", 5, profile=prof)["measured"][0]["same_di"]
        )

    def test_native_final_failure_keeps_successful_base(self):
        class Host:
            n = 0

            def render(self, di, preset):
                return np.column_stack([np.tanh(di * 2)] * 2)

            def stable(self, di, preset, ceiling=None):
                if ceiling is not None:
                    raise rig.Rejected("Headroom")
                return self.render(di, preset)

        with patch.object(rig, "Host", Host):
            _, d = self.job(
                "reamp", 2, di=self.p, mode="at5", models=[MODEL["id"]], allow_plugin=True
            )
        self.assertEqual(d["verified_presets"], 0)
        self.assertEqual(d["excluded"][0]["stage"], "preset")
        self.assertEqual(config.prints()[MODEL["id"]]["status"], "rendered")

    def test_open_progress_reader_does_not_block_replacement(self):
        state = self.root / "state.json"
        dump(state, {"status": "working"})
        opener = (
            config._shared_reader
            if sys.platform == "win32" and sys.implementation.name == "cpython"
            else None
        )
        with open(state, encoding="utf-8", opener=opener) as stream:
            dump(state, {"status": "done"})
            self.assertEqual(json.load(stream)["status"], "working")
            self.assertEqual(read(state)["status"], "done")

    def test_permanent_status_lock_keeps_previous_file_and_cleans_up(self):
        state = self.root / "state.json"
        dump(state, {"status": "working"})
        with (
            patch("config._replace", side_effect=PermissionError()),
            patch("config.time.sleep"),
            self.assertRaises(PermissionError),
        ):
            dump(state, {"status": "done"})
        self.assertEqual(read(state)["status"], "working")
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_state_reader_survives_windows_file_replacement(self):
        proc = Mock()
        proc.poll.return_value = 0
        with (
            patch.object(
                config,
                "_read_text",
                side_effect=[PermissionError(), PermissionError(), '{"status":"done"}'],
            ),
            patch("config.time.sleep") as wait,
        ):
            self.assertEqual(app.state(self.root, proc)["status"], "done")
            self.assertEqual(wait.call_count, 2)
        with (
            patch.object(config, "_read_text", return_value="bad") as reader,
            self.assertRaises(ValueError),
        ):
            app.state(self.root, proc)
        reader.assert_called_once()

    def test_wait_for_progress_name_only_during_windows_replacement(self):
        state = self.root / "state.json"
        result = self.root / "result.json"
        with (
            patch("config.os.name", "nt"),
            patch("config.time.sleep") as wait,
            patch(
                "config._read_text",
                side_effect=[FileNotFoundError(), '{"status":"done"}', FileNotFoundError()],
            ),
        ):
            self.assertEqual(read(state)["status"], "done")
            with self.assertRaises(FileNotFoundError):
                read(result)
            wait.assert_called_once()

    def test_state_waits_for_worker_and_requires_the_final_status(self):
        proc = Mock()
        proc.poll.return_value = None
        with patch("app.read", side_effect=PermissionError()):
            self.assertEqual(app.state(self.root, proc)["status"], "working")
            proc.poll.return_value = 0
            with self.assertRaises(PermissionError):
                app.state(self.root, proc)

    def test_state_rechecks_if_worker_exits_during_a_file_lock(self):
        proc = Mock()
        proc.poll.side_effect = [None, 0, 0]
        with patch("app.read", side_effect=[PermissionError(), {"status": "done"}]):
            self.assertEqual(app.state(self.root, proc)["status"], "done")

    def test_corrupt_batch_never_opens_plugin(self):
        broken = self.root / "bad.vstpreset"
        host = Mock()
        with (
            patch.dict(sys.modules, {"pedalboard": SimpleNamespace(load_plugin=host)}),
            patch("config.ik_idle") as idle,
        ):
            for blob in (
                b"VST3",
                struct.pack(
                    "<4sI32sQB4sI4sQQ", b"VST3", 1, b"A" * 32, 49, 7, b"List", 1, b"Comp", 48, 2
                ),
            ):
                broken.write_bytes(blob)
                with self.assertRaisesRegex(ValueError, "No valid VST3"):
                    list(rig.standard_batch("tonex", [broken], self.x, Mock()))
            idle.assert_not_called()
            host.assert_not_called()

    def test_recall_rechecks_files_and_isolates_bad_presets(self):
        def fixture(number, uid=b"A"):
            return struct.pack(
                "<4sI32sQB4sI4sQQ", b"VST3", 1, uid * 32, 49, number, b"List", 1, b"Comp", 48, 1
            )

        paths = [self.root / f"model{i}.vstpreset" for i in range(5)]
        for i, p in enumerate(paths):
            p.write_bytes(fixture(i))
        paths[0].write_bytes(fixture(0, b"B"))
        paths[1].write_bytes(b"Truncated")
        loaded = []

        class Fake:
            @property
            def preset_data(self):
                return fixture(5)

            @preset_data.setter
            def preset_data(self, value):
                loaded.append(value[48])
                if value[48] == 3:
                    raise RuntimeError("Host rejected preset")

            def process(self, x, *args, **kwargs):
                return np.tanh(x * 2)

        def load(*_):
            paths[2].write_bytes(fixture(2, b"B"))
            return Fake()

        rejected = {}
        with (
            patch.dict(sys.modules, {"pedalboard": SimpleNamespace(load_plugin=load)}),
            patch("config.ik_idle"),
            patch("config.vst_location"),
        ):
            renders = list(
                rig.standard_batch("amplitube", paths, self.x, Mock(), rejected.__setitem__)
            )
        self.assertEqual(loaded, [3, 4])
        self.assertEqual(set(rejected), {0, 1, 2, 3})
        self.assertIn("another VST3 plugin", rejected[0])
        self.assertIn("changed", rejected[2])
        self.assertIn("Host rejected", rejected[3])
        self.assertTrue(all(y is None for name, y, digest in renders[:-1]))
        self.assertIsNotNone(renders[-1][1])

    def test_stable_batch_and_preset_identity(self):
        paths = []
        for i in range(3):
            p = self.root / f"{i}.vstpreset"
            p.write_bytes(
                struct.pack(
                    "<4sI32sQB4sI4sQQ", b"VST3", 1, b"A" * 32, 49, i, b"List", 1, b"Comp", 48, 1
                )
            )
            paths.append(str(p))

        class Fake:
            preset_data = Path(paths[0]).read_bytes()

            def process(self, x, *args, **kw):
                return np.tanh(x * 2) if self.preset_data[48] != 1 else x * 0.0

        host = Mock(return_value=Fake())
        fake = SimpleNamespace(load_plugin=host)
        with (
            patch.dict(sys.modules, {"pedalboard": fake}),
            patch("config.ik_idle"),
            patch("config.vst_location"),
        ):

            def cancel(*args):
                raise InterruptedError()

            with self.assertRaises(InterruptedError):
                list(rig.standard_batch("tonex", paths, self.x, cancel))
            host.assert_not_called()
            _, d = self.job(
                "scan",
                2,
                di=self.p,
                presets=paths,
                mode="tonex",
                allow_plugin=True,
                take_labels=["first", "broken", "third"],
            )
        self.assertEqual(d["excluded"][0]["name"], "broken")
        self.assertEqual([c["name"] for c in d["clips"][1:]], ["first", "third"])
        self.assertTrue(any("identical audio" in msg for msg in d["warnings"]))
        self.assertEqual(len(config.prints()), 2)
