"""The warm render host as a real process, with a synthetic plugin. No vendor code is opened."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import app
import audioio
import config
import engine
import renderhost
import rig
from tests import synthetic as syn
from tests.test_rig import MODEL, TEMPLATE

CHILD = '''
import atexit, ctypes, os, sqlite3, sys, time
sys.path.insert(0, sys.argv[1])
import config, renderhost, rig

def closed():
    if (config.BASE / "standalone").exists():
        raise RuntimeError("Close the standalone AmpliTube and TONEX apps.")

config.standalones_closed = closed
renderhost.WATCH, renderhost.RENDER_LIMIT, renderhost.LOAD_LIMIT = 0.3, 0.8, 6

def freeze(seconds):
    """Block like a native call that never releases Python's global lock."""
    if os.name == "nt":
        ctypes.PyDLL("kernel32").Sleep(int(1000 * seconds))
    else:
        ctypes.PyDLL(None).usleep(int(1e6 * seconds))

class Plugin:
    n = 0
    cold = True
    def __init__(self):
        with (config.BASE / "loads").open("a") as f:
            f.write("x")
        if (config.BASE / "broken").exists():
            raise RuntimeError("Synthetic load failure")
        if (config.BASE / "slow-load").exists():
            time.sleep(1.5)
        # Like the real plugin, keep a journal open on the library for life.
        self.db = sqlite3.connect(config.LIBRARY, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("INSERT INTO Usage VALUES(1)")
        self.db.commit()
        if (config.BASE / "slow-exit").exists():
            atexit.register(time.sleep, 1.5)
    def render(self, x, r):
        self.n += 1
        song = r.find("MetaInfo").get("Song")
        heard = r.find("AmpA").get("Bypass") != "1"
        if self.cold and heard and r.find("AmpA/Amp").get("ToneModelGUID"):
            self.cold = False
            if (config.BASE / "slow-tonex").exists():
                time.sleep(2)
            if (config.BASE / "frozen-tonex").exists():
                freeze(2)
        if song == "crash": os._exit(9)
        if song.startswith("freeze "): freeze(float(song.split()[1]))
        if song == "hang": time.sleep(60)
        if song == "slow": time.sleep(0.6)
        if song == "reject": raise rig.Rejected("Synthetic rejection")
        if song == "error": raise OSError("Synthetic failure")
        if (config.BASE / "full-chain").exists():
            from tests.synthetic import simulate
            y = simulate(x, r)
            rig.verify_recall(r, r)
            return y
        import numpy as np
        g = float(r.find("AmpA/Amp").get("Gain"))
        return np.tanh(np.column_stack((x, 0.9 * x)) * g).astype("float32")

sys.exit(renderhost.Server(Plugin, float(sys.argv[2])).run())
'''


class Hosted(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        ik = self.root / "IK"
        library = ik / "TONEX" / "Library.db"
        library.parent.mkdir(parents=True)
        for k, v in dict(
            BASE=self.root,
            DATA=self.root,
            RUNS=self.root / "sessions",
            INDEX=self.root / "index.sqlite",
            TEMPLATES=self.root / "templates",
            MEDIA=self.root / "media",
            LIBRARY=library,
        ).items():
            self.enterContext(patch.object(config, k, v))
        config.init()
        self.enterContext(patch.object(rig, "TEMPLATES", config.TEMPLATES))
        for key in ("native", "space"):
            (config.TEMPLATES / (key + ".at5p")).write_text(TEMPLATE, encoding="utf-8")
        with closing(sqlite3.connect(library)) as db:
            db.execute(
                "CREATE TABLE ToneModels(GUID, Tag_ModelName, Target, Tag_AmpName, Tag_CabName,"
                "Tag_ModelCategory, Tag_StompName, Favorite)"
            )
            db.execute("CREATE TABLE Usage(n)")
            db.execute(
                "INSERT INTO ToneModels VALUES(?,?,?,?,?,?,?,?)",
                (MODEL["id"], MODEL["name"], 3, "", "", "CLEAN", "", 0),
            )
            db.commit()
        self.enterContext(
            patch.dict(
                os.environ,
                TONELAB_HOME=str(self.root),
                TONELAB_DATA=str(self.root),
                TONELAB_IK=str(ik),
            )
        )
        child = self.root / "child.py"
        child.write_text(CHILD, encoding="utf-8")
        self.enterContext(
            patch.object(
                renderhost, "COMMAND", [sys.executable, "-B", str(child), str(config.ROOT)]
            )
        )
        self.enterContext(patch.object(config, "standalones_closed"))
        self.addCleanup(self.end)
        t = np.arange(config.SR // 2) / config.SR
        self.x = (0.2 * np.sin(2 * np.pi * 220 * t)).astype("float32")
        ir = np.zeros(2048, np.float32)
        ir[0] = 0.5
        self.r = rig.build(MODEL, dict(gain=3), ir)

    def end(self):
        d = config.host_record()
        if d:
            (config.host_folder() / f"stop-{d['pid']}").touch()
            self.gone(d["pid"])

    def gone(self, pid, wait=12):
        end = time.monotonic() + wait
        while config.alive(pid) and time.monotonic() < end:
            time.sleep(0.05)
        renderhost._reap(leaving=False)
        self.assertFalse(config.alive(pid), "The host did not close.")

    def loads(self):
        return len((self.root / "loads").read_text())

    def rigged(self, song):
        r = deepcopy(self.r)
        r.find("MetaInfo").set("Song", song)
        return r

    def client(self, **kw):
        c = renderhost.Client(**kw)
        self.addCleanup(c.close)
        return c


class WarmHost(Hosted):
    def test_one_load_serves_later_jobs_without_blocking_itself(self):
        first = self.client()
        y = first.render(self.x, self.r)
        np.testing.assert_allclose(y[:, 0], np.tanh(self.x * 3), atol=1e-6)
        first.close()
        pid = config.host_record()["pid"]
        # The loaded plugin holds the library journal, exactly like the reported failure.
        self.assertGreater(config._wal_bytes(), 32)
        with self.assertRaisesRegex(RuntimeError, "busy"):
            config.ik_idle()
        config.still_safe(own=pid)
        self.assertEqual([m["id"] for m in config.catalog()], [MODEL["id"]])
        second = self.client()
        self.assertTrue(second.reused)
        np.testing.assert_array_equal(second.render(self.x, self.r), y)
        np.testing.assert_array_equal(second.stable(self.x, self.r), y)
        self.assertEqual(self.loads(), 1)
        self.assertEqual(second.n, 3)
        with self.assertRaisesRegex(RuntimeError, "Another ToneLab batch"), config.render_lock():
            pass
        public = renderhost.status()
        self.assertTrue(public["running"] and public["current"])
        self.assertFalse({"token", "address"} & set(public))
        self.assertNotIn(config.host_record()["token"], json.dumps(public))

    def test_one_job_at_a_time_and_clean_stop(self):
        self.enterContext(patch.object(renderhost, "SETTLE", 0.3))
        first = self.client()
        pid = config.host_record()["pid"]
        with self.assertRaisesRegex(RuntimeError, "Another ToneLab job"):
            self.client()
        with self.assertRaisesRegex(RuntimeError, "Cancel it"):
            renderhost.stop()
        with self.assertRaisesRegex(RuntimeError, "using AmpliTube"), renderhost.exclusive():
            pass
        first.close()
        # An idle host lends its place to a preset install without unloading.
        time.sleep(0.2)
        with renderhost.exclusive() as owner:
            self.assertEqual(owner, pid)
            with self.assertRaisesRegex(RuntimeError, "Another ToneLab job"):
                self.client()
        time.sleep(0.2)
        self.assertTrue(renderhost.stop()["stopped"])
        self.gone(pid)
        self.assertFalse(renderhost.status()["running"])
        with renderhost.exclusive() as owner:
            self.assertIsNone(owner)
            with self.assertRaises(RuntimeError), config.render_lock():
                pass

    def test_wrong_token_cannot_connect_or_disturb_the_host(self):
        c = self.client()
        with self.assertRaises(renderhost.HostLost):
            renderhost._dial(dict(config.host_record(), token="00" * 32))
        self.assertEqual(c.render(self.x, self.r).shape, (len(self.x), 2))

    def test_changed_code_replaces_an_idle_host(self):
        self.client().close()
        old = config.host_record()["pid"]
        time.sleep(0.2)
        with patch.object(renderhost, "_fingerprint", return_value="another build"):
            # The child reports its own fingerprint, so any difference is visible here.
            self.client().close()
        self.gone(old)
        self.assertEqual(self.loads(), 2)


class HostFailures(Hosted):
    def test_rejections_keep_the_host_and_crashes_restart_it_once(self):
        c = self.client()
        with self.assertRaisesRegex(rig.Rejected, "Synthetic rejection"):
            c.render(self.x, self.rigged("reject"))
        self.assertEqual(self.loads(), 1)
        with self.assertRaisesRegex(rig.Rejected, "excluded"):
            c.render(self.x, self.rigged("crash"))
        # A killed host leaves its journal. It is ours and nobody has it open.
        c.render(self.x, self.r)
        self.assertEqual(self.loads(), 2)
        with self.assertRaisesRegex(RuntimeError, "stopped twice"):
            c.render(self.x, self.rigged("crash"))

    def test_hung_render_is_ended_by_the_watchdog(self):
        c = self.client()
        pid = config.host_record()["pid"]
        c.render(self.x, self.r)  # Later TONEX renders have the short limit.
        start = time.monotonic()
        with self.assertRaisesRegex(rig.Rejected, "excluded"):
            c.render(self.x, self.rigged("hang"))
        self.assertLess(time.monotonic() - start, 15)
        self.assertLess(time.monotonic() - start, 5)
        self.gone(pid)
        c.render(self.x, self.r)

    def test_load_failure_is_reported_and_leaves_no_process(self):
        (self.root / "broken").touch()
        with self.assertRaisesRegex(RuntimeError, "Synthetic load failure"):
            self.client()
        self.assertFalse(renderhost.status()["running"])
        with config.render_lock():
            pass

    def test_plugin_errors_are_reported_and_the_host_closes(self):
        c = self.client()
        pid = config.host_record()["pid"]
        with self.assertRaisesRegex(RuntimeError, "Synthetic failure"):
            c.render(self.x, self.rigged("error"))
        self.gone(pid)


class FirstTonex(Hosted):
    """The first TONEX amp in a process loads the TONEX engine, which can take minutes."""

    def native(self, song="plain"):
        r = self.rigged(song)
        del r.find("AmpA/Amp").attrib["ToneModelGUID"]
        return r

    def test_only_the_first_tonex_amp_gets_the_long_limit(self):
        (self.root / "slow-tonex").touch()
        notes = []
        c = self.client(note=lambda text, *_: notes.append(text))
        pid = config.host_record()["pid"]
        # Another amp type neither needs the long limit nor uses it up.
        c.render(self.x, self.native())
        self.assertFalse(c.tonex)
        y = c.render(self.x, self.r)  # 2 s, well past the usual 0.8 s limit
        self.assertEqual(y.shape, (len(self.x), 2))
        self.assertTrue(c.tonex)
        self.assertTrue(any("first TONEX amp" in v for v in notes))
        self.assertEqual(config.host_record()["message"], "In use")
        c.close()
        # The next job learns that the engine is loaded, so a hang still ends quickly.
        second = self.client()
        self.assertTrue(second.tonex)
        start = time.monotonic()
        with self.assertRaisesRegex(rig.Rejected, "excluded"):
            second.render(self.x, self.rigged("hang"))
        self.gone(pid)
        self.assertLess(time.monotonic() - start, 5)
        # A new process has to load the engine again.
        self.assertFalse(second.tonex)
        second.render(self.x, self.r)
        self.assertEqual(self.loads(), 2)

    def test_a_hanging_native_amp_keeps_the_short_limit(self):
        c = self.client()
        start = time.monotonic()
        with self.assertRaisesRegex(rig.Rejected, "excluded"):
            c.render(self.x, self.native("hang"))
        self.assertLess(time.monotonic() - start, 5)

    def test_a_rejected_first_amp_still_counts_as_loaded(self):
        c = self.client()
        with self.assertRaisesRegex(rig.Rejected, "Synthetic rejection"):
            c.render(self.x, self.rigged("reject"))
        self.assertTrue(c.tonex)

    def test_limits_follow_the_active_amps(self):
        r = deepcopy(self.r)
        long, short = renderhost.LOAD_LIMIT, renderhost.RENDER_LIMIT + 5
        self.assertEqual(renderhost._limit(r, config.SR, False), long)
        self.assertEqual(renderhost._limit(r, config.SR, True), short)
        r.find("AmpA").set("Bypass", "1")
        self.assertEqual(renderhost._limit(r, config.SR, False), short)
        b = deepcopy(r.find("AmpA"))
        b.tag = "AmpB"
        b.set("Bypass", "0")
        for old in r.findall("AmpB"):
            r.remove(old)
        r.append(b)
        self.assertEqual(renderhost._limit(r, config.SR, False), short)
        r.find("Chain").set("Preset", "Chain12")
        self.assertEqual(renderhost._limit(r, config.SR, False), long)


class BlockedHost(Hosted):
    """A plugin call that holds the global lock stops the watchdog and every reply."""

    def setUp(self):
        super().setUp()
        for k, v in dict(RENDER_LIMIT=0.8, LOAD_LIMIT=6, MARGIN=0.7, ANSWER=0.7).items():
            self.enterContext(patch.object(renderhost, k, v))

    def test_a_frozen_first_tonex_load_is_waited_for(self):
        (self.root / "frozen-tonex").touch()
        c = self.client()
        self.assertEqual(c.render(self.x, self.r).shape, (len(self.x), 2))
        self.assertEqual(self.loads(), 1)

    def test_clients_give_up_without_killing_or_replacing_the_host(self):
        c = self.client()
        c.render(self.x, self.r)
        pid = config.host_record()["pid"]
        start = time.monotonic()
        with self.assertRaisesRegex(renderhost.HostStuck, f"process {pid}"):
            c.render(self.x, self.rigged("freeze 9"))
        self.assertLess(time.monotonic() - start, 5)
        # Nobody ends it, opens a second one or waits for it without a limit.
        self.assertTrue(config.alive(pid))
        for action in (
            lambda: c.render(self.x, self.r),
            renderhost.Client,
            lambda: renderhost.stop(wait=0.2),
            lambda: renderhost.exclusive(replace=True).__enter__(),
        ):
            with self.assertRaises(renderhost.HostStuck):
                action()
        self.assertLess(time.monotonic() - start, 8)
        with self.assertRaisesRegex(RuntimeError, "Another ToneLab batch"), config.render_lock():
            pass
        self.assertTrue(config.alive(pid))
        self.assertEqual(self.loads(), 1)
        # Once the call returns, the late plugin is retired and a new job starts clean.
        self.gone(pid)
        self.assertEqual(self.client().render(self.x, self.r).shape, (len(self.x), 2))
        self.assertEqual(self.loads(), 2)

    def test_cancel_works_while_the_host_is_silent(self):
        stop_at = [None]

        def check():
            if stop_at[0] and time.monotonic() > stop_at[0]:
                raise InterruptedError("Cancelled")

        c = self.client(check_cancel=check)
        c.render(self.x, self.r)
        stop_at[0] = time.monotonic() + 0.3
        with patch.object(c, "open") as again, self.assertRaises(InterruptedError):
            c.render(self.x, self.rigged("freeze 0.7"))
        again.assert_not_called()


class Handles(unittest.TestCase):
    def test_finished_and_detached_hosts_leave_no_warning(self):
        done = subprocess.Popen([sys.executable, "-c", ""])
        alive = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
        )
        self.addCleanup(alive.stdin.close)
        while done.poll() is None:
            time.sleep(0.02)
        done.returncode = None  # As if nobody had looked yet.
        with patch.object(renderhost, "_spawned", [done, alive]):
            renderhost._reap(leaving=False)
            self.assertEqual(renderhost._spawned, [alive])
            self.assertIsNone(alive.returncode)
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                renderhost._reap()
                renderhost._spawned.clear()
                del alive, done
            self.assertEqual([w for w in seen if w.category is ResourceWarning], [])


class HostLifetime(Hosted):
    def test_cancel_while_loading_closes_after_the_load(self):
        (self.root / "slow-load").touch()
        seen = []

        def check():
            if (config.host_record() or {}).get("state") == "loading":
                raise InterruptedError("Cancelled")

        with self.assertRaises(InterruptedError):
            self.client(note=lambda *a: seen.append(a), check_cancel=check)
        self.assertTrue(seen)
        self.gone(config.host_record()["pid"])
        self.assertEqual(self.loads(), 1)

    def test_cancelled_render_leaves_a_usable_host(self):
        ready = [False]

        def check():
            if ready[0] and time.monotonic() > ready[0]:
                raise InterruptedError("Cancelled")

        c = self.client(check_cancel=check)
        ready[0] = time.monotonic() + 0.2
        with self.assertRaises(InterruptedError):
            c.render(self.x, self.rigged("slow"))
        # Starting again at once waits for the abandoned pass instead of failing.
        self.client().render(self.x, self.r)
        self.assertEqual(self.loads(), 1)

    def test_idle_host_closes_itself(self):
        c = self.client(idle_minutes=0.015)
        pid = config.host_record()["pid"]
        c.close()
        self.gone(pid)
        config.ik_idle()

    def test_zero_idle_minutes_closes_with_the_job(self):
        c = self.client(idle_minutes=0)
        pid = config.host_record()["pid"]
        c.close()
        self.gone(pid)

    def test_host_yields_when_an_ik_application_opens(self):
        self.client().close()
        pid = config.host_record()["pid"]
        (self.root / "standalone").touch()
        self.gone(pid)

    @unittest.skipUnless(os.name == "nt", "Uses the Windows Restart Manager")
    def test_another_library_user_is_detected_but_our_own_is_not(self):
        c = self.client()
        c.render(self.x, self.r)
        pid = config.host_record()["pid"]
        self.assertEqual(config.library_users(), {pid})
        with closing(sqlite3.connect(config.LIBRARY)) as db:
            db.execute("SELECT count(*) FROM ToneModels").fetchone()
            with self.assertRaisesRegex(RuntimeError, "Another application"):
                config.still_safe(own=pid)
        config.still_safe(own=pid)

    def test_a_private_render_blocks_a_new_host(self):
        with config.render_lock(), self.assertRaisesRegex(RuntimeError, "Another ToneLab batch"):
            self.client()


class LibraryOwner(Hosted):
    """Another program can own the library long before its journal has any data."""

    @contextmanager
    def program(self):
        """A separate process that keeps the library open, like a DAW with the plugin."""
        code = (
            "import sqlite3, sys\n"
            "db = sqlite3.connect(sys.argv[1])\n"
            "db.execute('SELECT count(*) FROM ToneModels').fetchone()\n"
            "print('open', flush=True)\n"
            "sys.stdin.read()\n"
        )
        p = subprocess.Popen(
            [sys.executable, "-c", code, str(config.LIBRARY)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        with p:
            self.assertEqual(p.stdout.readline().strip(), b"open")
            yield p

    @unittest.skipUnless(os.name == "nt", "Uses the Windows Restart Manager")
    def test_a_foreign_owner_blocks_the_first_load_and_installs(self):
        wal = Path(str(config.LIBRARY) + "-wal")
        with self.program() as other:
            (pid,) = config.library_users()  # A venv launcher can have a different PID.
            for journal in ("absent", "empty"):
                if journal == "empty":
                    wal.touch()
                self.assertEqual((wal.exists(), config._wal_bytes()), (journal == "empty", 0))
                message = f"Another application has the IK library open .process {pid}."
                with self.subTest(journal=journal):
                    with self.assertRaisesRegex(RuntimeError, message):
                        config.ik_idle()
                    with self.assertRaisesRegex(RuntimeError, message), app.preset_access():
                        self.fail("A preset could be installed.")
                    with self.assertRaisesRegex(RuntimeError, message):
                        self.client()
            # No plugin was opened, and the other program was left alone.
            self.assertFalse((self.root / "loads").exists())
            self.assertIsNone(other.poll())
            other.stdin.close()
        wal.unlink(missing_ok=True)
        with app.preset_access():
            pass
        self.client().render(self.x, self.r)
        self.assertEqual(self.loads(), 1)

    def test_our_own_loaded_plugin_is_never_foreign(self):
        first = self.client()
        y = first.render(self.x, self.r)
        first.close()
        pid = config.host_record()["pid"]
        # The journal of our own plugin can be empty too.
        with patch.object(config, "_wal_bytes", return_value=0):
            second = self.client()
            self.assertTrue(second.reused)
            np.testing.assert_array_equal(second.render(self.x, self.r), y)
            second.close()
            time.sleep(0.2)
            with app.preset_access():
                self.assertTrue(config.alive(pid))
            time.sleep(0.2)
            with renderhost.exclusive(replace=True):
                config.ik_idle()
        self.assertEqual(self.loads(), 1)

    def test_a_new_job_waits_for_our_closing_host(self):
        (self.root / "slow-exit").touch()
        self.client(idle_minutes=0).close()
        old = config.host_record()["pid"]
        end = time.monotonic() + 5
        while (config.host_record() or {}).get("state") != "closed" and time.monotonic() < end:
            time.sleep(0.02)
        self.assertTrue(config.alive(old), "The old host has to be on its way out.")
        # It no longer has the lock but still has the library.
        self.client().render(self.x, self.r)
        self.assertNotEqual(config.host_record()["pid"], old)
        self.assertEqual(self.loads(), 2)

    def test_the_decision_for_every_kind_of_answer(self):
        me, other = os.getpid(), 4_000_000_000
        for journal, answers, message in (
            (0, [{other}], f"process {other}"),
            (0, [{me, other}], f"process {other}"),
            (32, [{other}], f"process {other}"),  # Only a header, no data.
            (0, [set()], None),
            (0, [{me}], None),
            (0, [{other}, {other}, set()], None),  # A short visit.
            (0, [None], None),  # No way to ask on this system: the journal decides alone.
            (4096, [None], "library is busy"),
            (4096, [set()], "library is busy"),
            (4096, [{other}], "library is busy"),
        ):
            replies = iter(answers)
            last = answers[-1]
            with (
                self.subTest(journal=journal, answers=answers),
                patch.object(config, "_wal_bytes", return_value=journal),
                patch.object(config, "library_users", side_effect=lambda: next(replies, last)),
                patch.object(config.time, "sleep"),
            ):
                if message:
                    with self.assertRaisesRegex(RuntimeError, message):
                        config.ik_idle()
                else:
                    config.ik_idle()

    def test_private_hosts_never_open_a_plugin_beside_a_foreign_owner(self):
        preset = self.root / "A.vstpreset"
        preset.write_bytes(b"synthetic")
        fake = SimpleNamespace(load_plugin=Mock())
        batch = rig.standard_batch("tonex", [preset], self.x, lambda *a: None)
        with (
            patch.dict(sys.modules, {"pedalboard": fake}),
            patch.object(rig, "preset_class", return_value=b"A" * 32),
            patch.object(config, "vst_location"),
            patch.object(config, "vst_version", return_value="5.10.8"),
            patch.object(config, "library_users", return_value={4_000_000_000}),
        ):
            for load in (rig.Host, lambda: next(batch)):
                with self.assertRaisesRegex(RuntimeError, "has the IK library open"):
                    load()
        fake.load_plugin.assert_not_called()


class HostedJobs(Hosted):
    """The same worker path as the app: request file, warm host, verified preset."""

    def setUp(self):
        super().setUp()
        for module in (engine, app):
            self.enterContext(patch.object(module, "RUNS", config.RUNS))
        self.presets = self.root / "Presets"
        for module in (config, app):
            self.enterContext(patch.object(module, "PRESETS", self.presets))
        syn.install(config.TEMPLATES, self.presets)
        (self.root / "full-chain").touch()
        # The library knows one cabless amp the synthetic plugin can play.
        with closing(sqlite3.connect(config.LIBRARY)) as db:
            db.execute("UPDATE ToneModels SET GUID='clean', Target=1")
            db.commit()
        di, _ = syn.arpeggio(18, 0.27, 1)
        ref = syn._shape(np.tanh(di * 3), [(80, 3), (800, 0), (3000, 2), (8000, -12)])
        for name, x in (("di", di), ("ref", ref)):
            audioio.wav(self.root / (name + ".wav"), x, True)
        self.req = dict(
            task="match",
            mode="at5",
            allow_plugin=True,
            reference=str(self.root / "ref.wav"),
            di=str(self.root / "di.wav"),
            models=["clean"],
            seconds=5,
            budget=6,
        )

    def work(self, **changes):
        folder = engine.folder_new()
        config.dump(folder / "job.json", dict(self.req, **changes))
        code = app.worker(folder)
        state = config.read(folder / "state.json")
        self.assertEqual((code, state["status"]), (0, "done"), state["message"])
        return folder, app.report(folder)

    def test_second_job_reuses_the_plugin_and_presets_install_beside_it(self):
        first, a = self.work()
        self.assertFalse(a["render_host"]["reused"])
        self.assertEqual(a["verified_presets"], 1)
        # The first plugin now blocks the catalog and the full idle check. Both still work.
        second, b = self.work(chain="single", pedals=["eq"])
        self.assertTrue(b["render_host"]["reused"])
        self.assertEqual(self.loads(), 1)
        self.assertEqual(b["verified_presets"], 1)
        self.assertLess(b["time"]["plugin_init_s"], 1)
        clip = next(c for c in b["clips"] if c.get("preset"))
        with patch.object(app, "vst_version", return_value="5.10.8"):
            d = app.choose(second.name, clip["file"], install=True)
        self.assertEqual(Path(d["installed"]).read_bytes(), (second / clip["preset"]).read_bytes())
        self.assertEqual(self.loads(), 1)
        # Another plugin mode must not run beside it.
        with renderhost.exclusive(replace=True) as owner:
            self.assertIsNone(owner)
        self.assertFalse(renderhost.status()["running"])

    def test_worker_cancel_keeps_the_host_for_the_next_job(self):
        self.work()
        folder = engine.folder_new()
        config.dump(folder / "job.json", self.req)
        (folder / "cancel").touch()
        self.assertEqual(app.worker(folder), 1)
        self.assertIn("Cancelled", config.read(folder / "state.json")["message"])
        self.assertTrue(renderhost.status()["running"])


if __name__ == "__main__":
    unittest.main()
