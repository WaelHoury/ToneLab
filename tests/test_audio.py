"""Exercise the same jobs used by the local studio. No user recordings or vendor software."""

import hashlib
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy import signal

import app
import assist
import config
import desktop
import engine
from audioio import load, loudness, wav
from benchmark import color, phrase
from config import SR, dump, read
from dsp import matched_events


class Portable(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for k, v in dict(
            DATA=self.root,
            RUNS=self.root / "runs",
            BASE=self.root,
            MEDIA=self.root / "audio",
            TEMPLATES=self.root / "templates",
            INDEX=self.root / "index.sqlite",
            LIBRARY=self.root / "missing.db",
        ).items():
            self.enterContext(patch.object(config, k, v))
        config.init()
        for module in (app, engine):
            self.enterContext(patch.object(module, "RUNS", config.RUNS))
        self.di = phrase(193, 6)
        self.ref = color(self.di)
        self.wet = color(self.di, 170, 2850)
        self.files = [str(self.root / (name + ".wav")) for name in ["di", "reference", "take"]]
        for path, x in zip(self.files, (self.di, self.ref, self.wet), strict=True):
            wav(path, x, True)
        self.a, self.b, self.c = self.files

    def job(self, task, **kwargs):
        folder = engine.folder_new()
        s = engine.Session(dict(task=task, seconds=6, **kwargs), folder, lambda *a: None)
        s.run()
        return folder, read(folder / "result.json")

    def test_profile_raw_and_audition_separate(self):
        path, r = self.job("profile", di=self.a, pickup="Bridge", volume=7, tone=8)
        self.assertEqual(len(r["profile"]["groups"]), 3)
        self.assertEqual(r["profile"]["pickup"], "Bridge")
        self.assertEqual(r["profile"]["tone"], 8)
        c = r["clips"][0]
        np.testing.assert_array_equal(load(path / c["file"])[:, 0], self.di)
        matched = load(path / c["audition"])
        self.assertAlmostEqual(loudness(matched), c["audition_lufs"], places=2)
        self.assertLess(float(np.max(abs(matched))), 0.8)

    def test_resample_channels_and_reject_bad_inputs(self):
        y = signal.resample_poly(self.di, 147, 160)
        sf.write(self.a, np.stack([y, -y], axis=1), 44100, subtype="FLOAT")
        self.assertEqual(len(load(self.a, 1, 2, "side")), 2 * SR)
        with self.assertRaises(ValueError):
            load(self.a, channel="center")
        with self.assertRaises(ValueError):
            load(self.b, channel="right")
        with self.assertRaises(ValueError):
            load(self.a, 9, 2)
        for x in (np.zeros(SR), np.full(SR, np.nan)):
            sf.write(self.a, x, SR, subtype="FLOAT")
            with self.assertRaises(ValueError):
                load(self.a)
        wav(self.a, self.di / max(abs(self.di)), True)
        self.assertTrue(
            any(
                "clipping" in warning
                for warning in self.job("analyze", reference=self.a)[1]["warnings"]
            )
        )

    def test_holdout_changes_scores_but_does_not_change_filter(self):
        a, r = self.job("match", reference=self.b, wet=[self.c])
        y = self.ref.copy()
        k = round(0.72 * len(y))
        y[k:] = self.wet[k:]
        wav(self.b, y, True)
        b, s = self.job("match", reference=self.b, wet=[self.c])
        self.assertEqual(r["validation"]["reserved_seconds"], 1.68)
        self.assertEqual(s["trials"], r["trials"])
        self.assertNotEqual(s["clips"][-1]["held"], r["clips"][-1]["held"])
        self.assertLess(r["clips"][-1]["held"]["error"], r["clips"][-2]["held"]["error"])
        # A floating-point WAV may include a time-stamped PEAK chunk.
        # Require bit-identical float samples across the two fits.
        for path in (a, b):
            self.assertEqual(sf.info(path / "Filter-1.wav").subtype, "FLOAT")
        np.testing.assert_array_equal(
            sf.read(a / "Filter-1.wav", dtype="float32")[0],
            sf.read(b / "Filter-1.wav", dtype="float32")[0],
        )
        self.assertEqual(sf.info(a / "Filter-1.wav").frames, 2048)
        self.assertEqual(sf.info(a / "Filter-1.wav").samplerate, 48000)

    def test_short_match_and_post_cabinet(self):
        wav(self.b, self.ref[: 2 * SR], True)
        wav(self.c, self.wet[: 2 * SR], True)
        f, d = self.job("ir", reference=self.b, wet=[self.c])
        self.assertEqual(d["validation"]["reserved_seconds"], 0)
        self.assertIsNone(d["clips"][-1]["held"])
        self.assertEqual(d["clips"][-1]["kind"], "Post EQ")
        _, d = self.job("ir", reference=self.b, wet=[self.c], amp_only=True)
        self.assertEqual(d["clips"][-1]["kind"], "Cabinet")

    def test_compare_latency_and_reel(self):
        delayed = np.pad(self.ref, (round(0.047 * SR), 0))[: len(self.ref)]
        self.assertLessEqual(abs(matched_events(self.ref, delayed)["lag_ms"] - 47), 2)
        self.assertLessEqual(abs(matched_events(delayed, self.ref)["lag_ms"] + 47), 2)
        wav(self.a, 0.04 * self.ref, True)
        p, d = self.job("compare", reference=self.b, wet=[self.c, self.a])
        self.assertLess(d["clips"][2]["held"]["error"], d["clips"][1]["held"]["error"])
        self.assertLess(np.ptp([loudness(load(p / c["audition"])) for c in d["clips"]]), 0.01)
        reel = assist.reel(p, 1)
        self.assertEqual(len(reel["order"]), 6)
        self.assertNotIn("Reference", [cue["take"] for cue in reel["order"]])
        with self.assertRaises(ValueError):
            app.choose(p.name, "Take-01.wav")
        app.choose(p.name, "Take-03.wav")
        self.assertEqual(read(p / "preference.json")["file"], "Take-03.wav")
        self.assertEqual(desktop.allowed_file(p.name, "Take-03.wav"), p / "Take-03.wav")
        with self.assertRaises(ValueError):
            desktop.allowed_file(p.name, "../index.sqlite")

    def test_survey_index_and_shortlist(self):
        wav(self.a, np.stack([self.ref, self.wet], axis=1), True)
        out = assist.survey(self.a, "0:00", 6, 69, self.root / "survey")
        self.assertEqual(len(out["channels"]), 5)
        self.assertTrue(all(Path(c["preview"]).is_file() for c in out["channels"]))
        profile, _ = self.job("profile", di=self.a)
        self.job("scan", di=self.a, wet=[self.c, self.b], models=["A", "B"])
        analysis, _ = self.job("analyze", reference=self.b)
        picks = assist.shortlist(analysis, "balanced", 5, profile=profile)
        self.assertEqual(picks["measured"][0]["guid"], "B")
        self.assertTrue(picks["measured"][0]["same_di"])

    def test_plugin_opt_in_and_limits(self):
        with patch.object(app, "dispatch") as launch:
            with self.assertRaises(ValueError):
                app.run_cli(dict(task="scan", mode="at5"))
            with self.assertRaises(ValueError):
                desktop.submit(dict(task="reamp", mode="tonex", allow_plugin="true"))
            launch.assert_not_called()
        for opts in (dict(seconds=181), dict(budget=121), dict(low=-3), dict(tilt=float("nan"))):
            with self.assertRaises(ValueError):
                engine.limits(dict(task="match", **opts))
        with patch("engine.render_lock") as lock:
            with self.assertRaises(ValueError):
                self.job("reamp", mode="at5", di=self.a)
            lock.assert_not_called()

    def test_install_checks_identity_and_never_replaces_files(self):
        # A fake verified artifact and a temporary destination. No vendor calls.
        p = engine.folder_new()
        target = self.root / "destination"
        target.mkdir()
        data = b"synthetic fixture"
        f = p / "ToneLab-01.at5p"
        name = "Take-04.wav"
        (p / name).write_bytes(b"fixture")
        (p / "Listen-04.wav").write_bytes(b"fixture")
        dump(
            p / "result.json",
            dict(
                id=p.name,
                mode="at5",
                task="match",
                created=1,
                time={},
                trials=[],
                warnings=[],
                excluded=[],
                artifacts=[f.name],
                title="test",
                clips=[
                    dict(
                        audition="Listen-04.wav",
                        wave=[0],
                        duration=1,
                        role="take",
                        file=name,
                        preset=f.name,
                        verified=True,
                        digest=hashlib.sha256(data).hexdigest(),
                    )
                ],
            ),
        )
        with (
            patch.object(app, "PRESETS", target),
            patch.object(app, "ik_idle"),
            patch.object(app, "render_lock", return_value=nullcontext()),
            patch.object(app, "vst_version", return_value="5.10.8"),
        ):
            f.write_bytes(data + b"changed")
            with self.assertRaises(ValueError):
                app.choose(p.name, name, True)
            self.assertFalse(list(target.iterdir()))
            f.write_bytes(data)
            out = Path(app.choose(p.name, name, True)["installed"])
            self.assertEqual(out.parent, target)
            out.write_bytes(b"edited")
            with self.assertRaises(FileExistsError):
                app.choose(p.name, name, True)
            self.assertEqual(out.read_bytes(), b"edited")


if __name__ == "__main__":
    unittest.main()
