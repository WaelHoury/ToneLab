"""Exercise the actual local HTTP handler and child worker with a private temporary data directory."""

import http.client
import json
import os
import threading
from unittest.mock import patch

import app
import config
import desktop
from tests.test_resilience import Isolated


class LocalServer(Isolated):
    def test_studio_demo_library_and_bookmarks(self):
        j = self.call("demo", {})
        desktop.jobs[j["id"]].wait(timeout=45)
        outcome = self.call("result", j)
        self.assertIn("Notes.csv", outcome["artifacts"])
        self.assertTrue(outcome["clips"][1]["alignment"]["reliable"])
        self.assertEqual(self.call("library", dict(reference=j["id"]))["count"], 0)
        self.assertEqual(
            self.call("song", dict(url="https://youtu.be/abcd1234XYZ?t=1m45s"))["start_s"], 105
        )
        self.assertEqual(
            self.call("tuning", dict(direction="less fizz"))["direction"]["changes"][0]["amount"],
            -1,
        )
        self.call("song", dict(url="https://example.invalid"), 400)

    def test_browser_match_and_recipe_export(self):
        key = self.upload()
        item = dict(key=key, name="studio")
        req = dict(
            task="match", reference=item, wet=[item], retouch=True, direction="less fizz", seconds=4
        )
        job = self.call("submit", req)
        desktop.jobs[job["id"]].wait(timeout=45)
        d = self.call("result", job)
        self.assertTrue(d["retouch"])
        recipe = d["clips"][-1]["recipe_file"]
        self.assertTrue(desktop.allowed_file(job["id"], recipe).is_file())
        with self.assertRaises(ValueError):
            desktop.allowed_file(job["id"], "job.json")

    def test_preset_introspection_uses_local_upload_without_loading_a_plugin(self):
        from tests import synthetic

        raw = synthetic.template().encode()
        key = self.call("upload?ext=.at5p", raw)["key"]
        values = self.call("controls", dict(key=key))
        self.assertIn("RackMaster/Slot1.DelayTime", values)
        self.assertNotIn("AmpA/Amp.ToneModelGUID", values)
        self.call("controls", dict(key=self.upload()), 400)
        self.assertFalse(desktop.jobs)

    def test_new_tools_run_from_the_browser(self):
        self.assertEqual(self.call("host", {}), dict(running=False))
        self.assertEqual(self.call("host", dict(action="stop"))["running"], False)
        self.assertEqual(self.call("home", {})["host"], dict(running=False))
        item = dict(key=self.upload(), name="studio")
        job = self.call("submit", dict(task="pitch", wet=[item], semitones=-2, seconds=3))
        desktop.jobs[job["id"]].wait(timeout=45)
        d = self.call("result", job)
        self.assertEqual(d["pitch"]["takes"][0]["semitones"], -2)
        job = self.call("submit", dict(task="mono", wet=[item], mono_safe=True, seconds=3))
        desktop.jobs[job["id"]].wait(timeout=45)
        self.assertTrue(self.call("result", job)["mono"]["safe"])
        error = self.call("submit", dict(task="mono", wet=[item], mono_saef=True), 400)
        self.assertIn("Did you mean mono_safe", error["error"])

    def test_devices_come_from_saved_presets_only(self):
        from tests import synthetic

        with patch.object(app, "PRESETS", self.root / "Presets"):
            synthetic.install(config.TEMPLATES, self.root / "Presets")
            d = self.call("devices", {})
        self.assertTrue(d["support"]["dual"]["available"])
        self.assertIn("TestClean", d["amps"])
        with patch.dict(os.environ, TONELAB_AUDIO_ONLY="1"):
            self.assertIn("audio-only", self.call("devices", {}, 400)["error"])

    def setUp(self):
        super().setUp()
        self.enterContext(
            patch.dict(
                os.environ,
                TONELAB_HOME=str(config.BASE),
                TONELAB_DATA=str(config.DATA),
                TONELAB_IK=str(self.root / "No-IK"),
            )
        )
        self.enterContext(patch.object(desktop, "jobs", {}))
        server = self.enterContext(desktop.ThreadingHTTPServer(("127.0.0.1", 0), desktop.Handler))
        server.info = {}
        self.port = server.server_port
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.addCleanup(t.join, 3)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.finish_workers)

    @staticmethod
    def finish_workers():
        for proc in desktop.jobs.values():
            proc.wait(timeout=30)

    def call(self, path, body, status=200, **headers):
        auth = {"Origin": f"http://127.0.0.1:{self.port}", "X-ToneLab": desktop.TOKEN, **headers}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=12)
        try:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            conn.request("POST", "/" + path, data, auth)
            res = conn.getresponse()
            result = json.loads(res.read())
            self.assertEqual(res.status, status, result)
            return result
        finally:
            conn.close()

    def upload(self):
        with open(self.p, "rb") as f:
            return self.call("upload?ext=.wav", f.read())["key"]

    def test_api_guards_no_plugin_or_external_requests(self):
        self.call("home", {}, 403, Origin="https://invalid.example")
        self.call("home", {}, 403, **{"X-ToneLab": "incorrect"})
        self.call("upload?ext=.txt", b"data", 400)
        self.call("submit", {"task": "reamp", "mode": "at5"}, 400)
        self.call(
            "submit", {"task": "match", "reference": {"key": "invalid", "name": "wrong"}}, 400
        )
        self.assertFalse(desktop.jobs)

    def test_real_worker_and_identical_file_labels(self):
        key = self.upload()
        self.assertEqual(self.upload(), key)
        req = dict(
            task="compare", seconds=1, wet=[dict(key=key, name=title) for title in ("A", "B")]
        )
        sid = self.call("submit", req)["id"]
        user_job = dict(id=sid)
        self.call("submit", req, 400)
        self.assertEqual(self.call("home", {})["active"], sid)
        desktop.jobs[sid].wait(timeout=30)
        self.assertEqual(self.call("state", user_job)["status"], "done")
        d = self.call("result", user_job)
        self.assertEqual([c["name"] for c in d["clips"]], ["A", "B"])
        self.call("cancel", user_job, 400)
        self.assertFalse((app.session(sid) / "cancel").exists())
        self.assertEqual(self.call("prefer", dict(id=sid, file="Take-02.wav"))["name"], "B")
        self.assertEqual(self.call("result", user_job)["favorite"]["name"], "B")
        self.call("install", dict(id=sid, file="Take-02.wav", confirm=1), 400)
        self.call("install", dict(id=sid, file="Take-02.wav", confirm=True), 400)

    def test_cancel_before_analysis_leaves_no_visible_result(self):
        key = self.upload()
        sid = self.call("submit", dict(task="scan", seconds=8, wet=[dict(key=key, name="A")] * 8))[
            "id"
        ]
        self.call("cancel", dict(id=sid))
        desktop.jobs[sid].wait(timeout=30)
        d = self.call("state", dict(id=sid))
        self.assertEqual(d["status"], "failed")
        self.assertIn("Cancel", d["message"])
        self.assertEqual(self.call("home", {})["history"], [])
        self.assertEqual(config.prints(), {})
