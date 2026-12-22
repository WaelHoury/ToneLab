"""One warm, offline AmpliTube process shared by consecutive ToneLab jobs.

Loading the plugin can take minutes. A render takes a second or two. This host loads it
once after the full vendor checks, keeps the render lock for as long as it lives, and
serves one job at a time over an authenticated local pipe. Messages are JSON and raw
float samples only. It closes itself when idle, when asked, or when another IK
application appears. It opens no audio device.
"""

import atexit
import hashlib
import json
import os
import queue
import secrets
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client as _connect
from multiprocessing.connection import Listener
from xml.etree import ElementTree as ET

import numpy as np

import config
import rig

IDLE_MINUTES = 20
LOAD_LIMIT = 900  # seconds, for opening the plugin and for its first TONEX amp
RENDER_LIMIT = 120  # seconds, plus five per second of audio
MARGIN = 30  # seconds a client waits beyond the limit before it calls the host stuck
ANSWER = 15  # seconds for a short question, such as opening a session
WATCH = 15  # seconds between idle checks for other IK applications
SETTLE = 12  # seconds a new job waits for a cancelled render to finish
CHUNK = 4 * 1024 * 1024
_spawned = []  # Processes started here. A warm host outlives the job that opened it.
COMMAND = None  # Tests replace the child command. No other override exists.


class HostLost(RuntimeError):
    """The host is gone. A new one may be started."""


class HostStuck(RuntimeError):
    """The host is alive but silent. It still owns the plugin, so nothing may replace it."""


@atexit.register
def _reap(leaving=True):
    """Collect finished hosts. At exit, let go of one that stays loaded on purpose."""
    _spawned[:] = [p for p in _spawned if p.poll() is None]
    if leaving:
        for p in _spawned:
            # Nobody will wait for it here. Python would report that as a leak.
            p.returncode = 0


def _tonex(r):
    """Does this preset play a TONEX amp? Path B only counts in the two-amp layout."""
    layout = r.find("Chain")
    dual = layout is not None and layout.get("Preset") == "Chain12"
    for path in "AB" if dual else "A":
        node = r.find("Amp" + path)
        amp = node.find("Amp") if node is not None else None
        if amp is not None and node.get("Bypass") != "1" and amp.get("ToneModelGUID"):
            return True
    return False


def _limit(r, frames, warm):
    """Seconds one render may take. The first TONEX amp in a process loads the TONEX engine."""
    usual = RENDER_LIMIT + 5 * frames / config.SR
    return max(usual, LOAD_LIMIT) if _tonex(r) and not warm else usual


def _patience(seconds, text, check=None):
    """A callback for _receive that gives up without touching the host process."""
    end = time.monotonic() + seconds

    def waiting():
        if check:
            check()
        if time.monotonic() > end:
            raise HostStuck(text)

    return waiting


def _silent(record):
    pid = record.get("pid")
    return (
        f"AmpliTube is busy and does not answer{f' (process {pid})' if pid else ''}. "
        "ToneLab did not end it or open a second copy. Wait for it to finish, then try again. "
        "If it never recovers, end that process yourself."
    )


def _fingerprint():
    """Never reuse a host started from different code or a different plugin build."""
    h = hashlib.sha256(config.VERSION.encode())
    for name in ("renderhost.py", "rig.py", "chain.py", "config.py"):
        path = config.ROOT / name
        if path.is_file():
            h.update(path.read_bytes())
    try:
        info = config.VST.stat()
        h.update(f"{config.VST}|{info.st_size}|{info.st_mtime_ns}".encode())
    except OSError:
        pass
    return h.hexdigest()[:24]


def _send(conn, header, samples=None):
    data = b"" if samples is None else np.ascontiguousarray(samples, "<f4").tobytes()
    header = dict(header, bytes=len(data), shape=None if samples is None else samples.shape)
    conn.send_bytes(json.dumps(header, allow_nan=False).encode())
    for i in range(0, len(data), CHUNK):
        conn.send_bytes(data[i : i + CHUNK])


def _receive(conn, waiting=None):
    def part():
        while waiting is not None and not conn.poll(0.2):
            waiting()
        return conn.recv_bytes(CHUNK + 1024)

    header = json.loads(part())
    if not isinstance(header, dict) or not 0 <= header.get("bytes", 0) <= 512 * 1024**2:
        raise ValueError("Invalid render message.")
    data = bytearray()
    while len(data) < header["bytes"]:
        data += part()
    samples = None
    if header.get("shape") is not None:
        samples = np.frombuffer(bytes(data), "<f4").reshape(header["shape"]).astype(np.float32)
    return header, samples


class Server:
    def __init__(self, factory=None, idle_minutes=None):
        self.factory = factory or rig.Host
        minutes = IDLE_MINUTES if idle_minutes is None else float(idle_minutes)
        self.idle = 60 * minutes
        self.folder = config.host_folder()
        self.tasks = queue.Queue()
        self.session = threading.Lock()
        self.saving = threading.Lock()
        self.closing = threading.Event()
        self.deadline = None
        self.tonex = False  # Has a TONEX amp played in this process?
        self.active = time.monotonic()
        self.checked = 0.0
        self.audio = {}
        self.token = secrets.token_bytes(32)
        name = "tonelab-" + secrets.token_hex(12)
        self.address = (
            r"\\.\pipe" + "\\" + name if os.name == "nt" else str(self.folder / (name + ".sock"))
        )
        self.record = dict(
            pid=os.getpid(),
            state="starting",
            address=self.address,
            token=self.token.hex(),
            version=config.VERSION,
            code=_fingerprint(),
            started_at=time.time(),
            seen_at=time.time(),
            loaded_at=None,
            init_s=None,
            renders=0,
            idle_minutes=minutes,
            message="Starting",
        )

    def save(self, **changes):
        with self.saving:
            self.record.update(changes, seen_at=time.time())
            config.dump(self.folder / "host.json", self.record)

    def _watch(self):
        """The plugin runs on the main thread. End the process if it stops responding.

        A plugin call can also hold Python's global lock, which stops this thread and every
        reply. Clients have their own time limit for that case.
        """
        while True:
            time.sleep(0.5)
            limit = self.deadline
            if limit is not None and time.monotonic() > limit:
                try:
                    self.save(
                        state="failed",
                        message="The plugin stopped responding. ToneLab closed its render host.",
                    )
                finally:
                    os._exit(3)

    def _accept(self, listener):
        while True:
            try:
                conn = listener.accept()
            except (AuthenticationError, EOFError, ConnectionError):
                continue
            except OSError:
                if self.closing.is_set():
                    return
                time.sleep(0.05)
                continue
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn):
        owner = False
        finish = False
        try:
            while True:
                header, samples = _receive(conn)
                op = header.get("op")
                if op == "status":
                    _send(conn, dict(ok=True))
                elif op == "stop":
                    busy = self.session.locked() and not owner
                    if not busy:
                        self.closing.set()
                    _send(conn, dict(ok=not busy, busy=busy))
                elif op == "hello":
                    owner = owner or self.session.acquire(blocking=False)
                    if owner:
                        finish = bool(header.get("close_after"))
                        self.idle = 60 * float(header.get("idle_minutes", self.idle / 60))
                        self.active = time.monotonic()
                        self.save(state="busy", message="In use", idle_minutes=self.idle / 60)
                    _send(
                        conn,
                        dict(
                            ok=owner,
                            busy=not owner,
                            renders=self.record["renders"],
                            tonex=self.tonex,
                        ),
                    )
                elif not owner:
                    _send(conn, dict(ok=False, error="Open a session first."))
                elif op == "audio":
                    if samples is None or samples.ndim != 1:
                        raise ValueError("Expected a mono DI.")
                    while len(self.audio) >= 4:
                        self.audio.pop(next(iter(self.audio)))
                    self.audio[header["key"]] = samples
                    _send(conn, dict(ok=True))
                elif op == "render":
                    done = threading.Event()
                    task = dict(header, done=done)
                    self.tasks.put(task)
                    done.wait()
                    _send(conn, dict(task["reply"], tonex=self.tonex), task.get("samples"))
                else:
                    _send(conn, dict(ok=False, error="Unknown request."))
        except (EOFError, OSError, ValueError, KeyError, TypeError):
            pass
        finally:
            conn.close()
            if owner:
                self.active = time.monotonic()
                if finish:
                    self.closing.set()
                if not self.closing.is_set():
                    self.save(state="ready", message="Ready")
                self.session.release()

    def _tell(self, message):
        """Progress for other programs. Never worth losing a render."""
        try:
            self.save(message=message)
        except OSError:
            pass

    def _run(self, host, task):
        first = False
        try:
            if time.monotonic() - self.checked > 5:
                try:
                    config.still_safe()
                except (RuntimeError, ValueError) as exc:
                    # The plugin itself is fine. The idle check closes the host soon after.
                    task["reply"] = dict(ok=False, error=str(exc))
                    return True
                self.checked = time.monotonic()
            x = self.audio.get(task.get("key"))
            if x is None:
                task["reply"] = dict(ok=False, error="The DI is missing from the render host.")
                return True
            r = ET.fromstring(task["xml"])
            limit = _limit(r, len(x), self.tonex)
            plays = _tonex(r)
            first = plays and not self.tonex
            if first:
                self._tell("Loading the first TONEX amp")
            end = self.deadline = time.monotonic() + limit
            y = refused = None
            try:
                y = host.render(x, r)
            except rig.Rejected as exc:
                refused = exc
            self.deadline = None
            late = time.monotonic() > end
            # Either way the plugin answered, so the TONEX engine is loaded from here on.
            self.tonex = self.tonex or plays
            if late:
                # The watchdog was blocked. Its verdict still counts: do not reuse this plugin.
                task["reply"] = dict(
                    ok=False, error="The plugin answered too late. ToneLab closed its render host."
                )
                return False
            if refused:
                raise refused
            self.record["renders"] += 1
            task["reply"], task["samples"] = dict(ok=True), y
        except rig.Rejected as exc:
            task["reply"] = dict(ok=False, rejected=str(exc))
        except (ValueError, ET.ParseError) as exc:
            task["reply"] = dict(ok=False, invalid=str(exc) or type(exc).__name__)
        except Exception as exc:
            # Unknown plugin state. Report it, then start fresh next time.
            traceback.print_exc()
            task["reply"] = dict(ok=False, error=str(exc) or type(exc).__name__)
            return False
        finally:
            self.deadline = None
            self.active = time.monotonic()
            if first:
                self._tell("In use")
            task["done"].set()
        return True

    def run(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        with config.render_lock():
            try:
                previous = config.read(self.folder / "host.json")
                if previous.get("loaded_at"):
                    config.dump(
                        self.folder / "last.json",
                        {k: previous[k] for k in ("pid", "loaded_at", "seen_at")},
                    )
            except (OSError, ValueError, KeyError, AttributeError):
                pass
            self.save()
            threading.Thread(target=self._watch, daemon=True).start()
            listener = None
            try:
                # Full check, then a library snapshot, both before any vendor code opens.
                config.ik_idle()
                try:
                    rows = config._read_catalog() if config.LIBRARY.exists() else []
                    config.dump(
                        self.folder / "catalog.json",
                        dict(library=str(config.LIBRARY), read_at=time.time(), rows=rows),
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    print("Catalog snapshot unavailable:", exc, flush=True)
                start = time.perf_counter()
                self.save(state="loading", message="Opening AmpliTube", loaded_at=time.time())
                self.deadline = time.monotonic() + LOAD_LIMIT
                host = self.factory()
                self.deadline = None
                listener = Listener(self.address, authkey=self.token)
                threading.Thread(target=self._accept, args=(listener,), daemon=True).start()
                self.active = time.monotonic()
                self.save(
                    state="ready",
                    message="Ready",
                    loaded_at=time.time(),
                    init_s=round(time.perf_counter() - start, 2),
                )
                print("ready", self.record["init_s"], flush=True)
                self._serve(host)
                self.save(state="closed", message="Closed")
                return 0
            except Exception as exc:
                self.deadline = None
                traceback.print_exc()
                self.save(state="failed", message=str(exc) or type(exc).__name__)
                return 2
            finally:
                self.closing.set()
                if listener is not None:
                    listener.close()

    def _serve(self, host):
        watched = time.monotonic()
        while not self.closing.is_set():
            if (self.folder / f"stop-{os.getpid()}").exists():
                (self.folder / f"stop-{os.getpid()}").unlink(missing_ok=True)
                return
            try:
                task = self.tasks.get(timeout=0.5)
            except queue.Empty:
                now = time.monotonic()
                quiet = now - self.active
                if not self.session.locked():
                    if quiet > self.idle:
                        return
                    if now - watched > WATCH:
                        watched = now
                        self.save()
                        try:
                            config.still_safe()
                        except (RuntimeError, ValueError) as exc:
                            # Hand the library back as soon as the user opens an IK app.
                            print("Closing:", exc, flush=True)
                            return
                elif quiet > max(self.idle, 3600):
                    return
                continue
            if not self._run(host, task):
                self.closing.set()
        # Release anyone who queued work while the host was closing.
        while not self.tasks.empty():
            task = self.tasks.get_nowait()
            task["reply"] = dict(ok=False, error="The render host is closing.")
            task["done"].set()
        time.sleep(0.2)


def status():
    """Public view. The pipe address and token stay in the private folder."""
    d = config.host_record()
    if not d or d.get("state") in ("closed", "failed"):
        return dict(running=False)
    now = time.time()
    return dict(
        running=True,
        state=d.get("state"),
        message=d.get("message"),
        pid=d.get("pid"),
        init_s=d.get("init_s"),
        renders=d.get("renders"),
        idle_minutes=d.get("idle_minutes"),
        up_minutes=round((now - d.get("started_at", now)) / 60, 1),
        current=d.get("code") == _fingerprint(),
    )


def _dial(record):
    """Connect within a bounded time. Authentication has no time limit of its own."""
    box = queue.Queue()
    given_up = threading.Event()

    def connect():
        try:
            box.put(_connect(record["address"], authkey=bytes.fromhex(record["token"])))
        except Exception as exc:
            box.put(exc)
        if given_up.is_set():
            late = box.get()
            if not isinstance(late, Exception):
                late.close()

    threading.Thread(target=connect, daemon=True).start()
    try:
        conn = box.get(timeout=ANSWER)
    except queue.Empty:
        given_up.set()
        raise HostStuck(_silent(record)) from None
    if isinstance(conn, (OSError, EOFError, AuthenticationError, KeyError, ValueError)):
        raise HostLost("The render host is not answering.") from conn
    if isinstance(conn, Exception):
        raise conn
    return conn


def _ask(conn, header, samples=None, waiting=None):
    waiting = waiting or _patience(ANSWER, _silent(config.host_record() or {}))
    try:
        _send(conn, header, samples)
        return _receive(conn, waiting)
    except InterruptedError:
        # A cancelled job. This is an OSError as well, but the host is fine.
        raise
    except (EOFError, OSError) as exc:
        raise HostLost("The render host stopped.") from exc


def stop(wait=90, check=None):
    """Close an idle host. Never interrupts a render or another job."""
    d = config.host_record()
    if not d or d.get("state") in ("closed", "failed"):
        return dict(running=False, stopped=False)
    if d.get("state") in ("starting", "loading"):
        # Never cut a plugin off while it opens its library. It exits right after.
        (config.host_folder() / f"stop-{d['pid']}").touch()
    else:
        conn = _dial(d)
        try:
            reply, _ = _ask(conn, dict(op="stop"))
        finally:
            conn.close()
        if reply.get("busy"):
            raise RuntimeError("A ToneLab job is using AmpliTube. Cancel it or let it finish.")
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if not config.alive(d["pid"]):
            _reap(leaving=False)
            return dict(running=False, stopped=True)
        if check:
            check()
        time.sleep(0.15)
    return dict(running=True, stopped=False, message="It will close after its current step.")


@contextmanager
def _starting():
    """Only one process may launch a host. The lock file is released on exit."""
    folder = config.host_folder()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "start.lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another ToneLab job is already opening AmpliTube.") from exc
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def launch(note=None, check=None, idle_minutes=IDLE_MINUTES):
    """Return a ready host record, starting the process only when none is usable."""
    note = note or (lambda *a: None)
    check = check or (lambda: None)
    _reap(leaving=False)
    with _starting():
        d = config.host_record()
        if d and d.get("state") not in ("closed", "failed") and d.get("code") != _fingerprint():
            note("Closing a render host from an earlier version")
            stop(check=check)
            d = config.host_record()
        proc = None
        spawned = time.time()
        if not d or d.get("state") in ("closed", "failed"):
            config.standalones_closed()
            # Fail here with a clear reason if a private render still owns the plugin.
            with config.render_lock():
                pass
            folder = config.host_folder()
            for old in folder.glob("stop-*"):
                old.unlink(missing_ok=True)
            command = COMMAND or [sys.executable, "-B", str(config.ROOT / "app.py"), "_host"]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
            with (folder / "host.log").open("wb") as log:
                proc = subprocess.Popen(
                    [*command, str(idle_minutes)],
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    creationflags=flags,
                    start_new_session=os.name != "nt",
                )
            _spawned.append(proc)
        pid = proc.pid if proc else d["pid"]
        began = time.monotonic()
        while True:
            try:
                d = config.read(config.host_folder() / "host.json")
            except (OSError, ValueError):
                d = {}
            # A venv launcher can report a different PID than the interpreter it starts.
            mine = d.get("pid") == pid or (proc and d.get("started_at", 0) >= spawned - 1)
            if mine and d.get("state") in ("ready", "busy") and config.alive(d["pid"]):
                return d
            if proc and proc.poll() is not None:
                reason = d.get("message") if mine and d.get("state") == "failed" else None
                raise RuntimeError(
                    reason or "The render host closed during startup. See render-host/host.log."
                )
            if not proc and not config.alive(pid):
                raise RuntimeError("The render host closed during startup. Run the job again.")
            waited = time.monotonic() - began
            if waited > LOAD_LIMIT + 30:
                raise RuntimeError("AmpliTube did not finish loading in time.")
            try:
                note(f"Opening AmpliTube offline · {int(waited)} s. Later jobs reuse it.")
                check()
            except InterruptedError:
                if mine and d.get("pid"):
                    (config.host_folder() / f"stop-{d['pid']}").touch()
                raise
            time.sleep(0.4)


class Client:
    """Drop-in for rig.Host that keeps the plugin loaded after the job ends."""

    persistent = True
    stable = rig.Host.stable

    def __init__(self, note=None, check_cancel=None, idle_minutes=IDLE_MINUTES):
        self.note = note or (lambda *a: None)
        self.check_cancel = check_cancel or (lambda: None)
        self.minutes = idle_minutes
        self.n = 0
        self.restarts = 0
        self.stuck = None
        self.tonex = False
        self.conn = None
        self.reused = config.host_record() is not None
        self.open()

    def open(self):
        for attempt in range(2):
            record = launch(self.note, self.check_cancel, self.minutes)
            try:
                self.conn = _dial(record)
                hello = dict(
                    op="hello", idle_minutes=self.minutes, close_after=self.minutes == 0
                )
                reply, _ = _ask(self.conn, hello)
                end = time.monotonic() + SETTLE
                while reply.get("busy") and time.monotonic() < end:
                    self.note("Waiting for the previous render to finish")
                    self.check_cancel()
                    time.sleep(0.25)
                    reply, _ = _ask(self.conn, hello)
            except HostLost:
                # It may have closed itself between the status check and the connection.
                self.close()
                if attempt:
                    raise
                time.sleep(0.5)
                continue
            if reply.get("busy"):
                self.close()
                step = (config.host_record() or {}).get("message") or "In use"
                raise RuntimeError(
                    "Another ToneLab job is using AmpliTube. Wait or cancel it."
                    + ("" if step == "In use" else f" Current step: {step}.")
                )
            self.tonex = bool(reply.get("tonex"))
            self.sent = set()
            self.record = record
            return

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    __enter__ = lambda self: self

    def __exit__(self, *_):
        self.close()

    def _waiting(self, r, frames):
        """Cancel, progress and the client's own time limit while the plugin works."""
        limit = _limit(r, frames, self.tonex)
        first = _tonex(r) and not self.tonex
        began = time.monotonic()
        shown = -10.0
        give_up = _patience(
            limit + MARGIN,
            f"No answer for {(limit + MARGIN) / 60:.0f} minutes. " + _silent(self.record),
            self.check_cancel,
        )

        def waiting():
            nonlocal shown
            give_up()
            waited = time.monotonic() - began
            if first and waited - shown >= 5:
                shown = waited
                self.note(f"Loading the first TONEX amp · {int(waited)} s. Later ones are quick.")

        return waiting

    def render(self, di, r):
        self.check_cancel()
        if self.stuck:
            raise HostStuck(self.stuck)
        x = np.ascontiguousarray(di, dtype=np.float32)
        key = hashlib.sha256(x.tobytes()).hexdigest()
        self.n += 1
        try:
            if self.conn is None:
                raise HostLost("The render host is closed.")
            if key not in self.sent:
                if len(self.sent) >= 4:
                    self.sent.clear()
                _ask(self.conn, dict(op="audio", key=key), x)
                self.sent.add(key)
            xml = ET.tostring(r, encoding="unicode")
            request = dict(op="render", key=key, xml=xml)
            reply, y = _ask(self.conn, request, waiting=self._waiting(r, len(x)))
            if "missing" in str(reply.get("error", "")):
                _ask(self.conn, dict(op="audio", key=key), x)
                reply, y = _ask(self.conn, request, waiting=self._waiting(r, len(x)))
            self.tonex = bool(reply.get("tonex", self.tonex))
        except HostStuck as exc:
            # It still holds the plugin and the library. Never replace or reuse it from here.
            self.stuck = str(exc)
            self.close()
            raise
        except InterruptedError:
            # The current plugin call finishes in the host. Its result is dropped.
            self.close()
            raise
        except HostLost as exc:
            self.close()
            if self.restarts:
                raise RuntimeError(
                    "The render host stopped twice. Check render-host/host.log."
                ) from exc
            self.restarts += 1
            self.note("The plugin host stopped. Opening it once more")
            self.open()
            raise rig.Rejected(
                "The plugin stopped while testing this setting. It was excluded."
            ) from exc
        if reply.get("ok"):
            rig.check_audio(x, y)
            return y
        if "rejected" in reply:
            raise rig.Rejected(reply["rejected"])
        if "invalid" in reply:
            raise ValueError(reply["invalid"])
        raise RuntimeError(reply.get("error", "The render host refused this request."))


@contextmanager
def exclusive(replace=False):
    """Keep every other plugin user out while working next to our own host.

    Yields the PID of an idle host that stays loaded, or None with the lock held here.
    replace=True closes the host first, for work that loads a different plugin.
    """
    d = config.host_record()
    if d and d.get("state") in ("starting", "loading"):
        raise RuntimeError("AmpliTube is still opening for another ToneLab job. Try again soon.")
    if d and d.get("state") in ("ready", "busy"):
        if replace:
            stop()
        else:
            conn = _dial(d)
            try:
                hello = dict(op="hello", idle_minutes=d.get("idle_minutes", IDLE_MINUTES))
                if _ask(conn, hello)[0].get("busy"):
                    raise RuntimeError(
                        "A ToneLab job is using AmpliTube. Wait for it or cancel that batch."
                    )
                yield d["pid"]
            finally:
                conn.close()
            return
    with config.render_lock():
        yield None


def main(minutes=IDLE_MINUTES):
    return Server(idle_minutes=minutes).run()
