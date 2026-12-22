"""Per-user storage and read-only IK catalog. Nothing here opens an audio device."""

import json
import os
import re
import sqlite3
import sys
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = Path(
    os.getenv(
        "TONELAB_HOME",
        Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "ToneLab",
    )
).resolve()
DATA = Path(os.getenv("TONELAB_DATA", BASE)).resolve()
DOC = Path.home() / "Documents"
IK = Path(os.getenv("TONELAB_IK", DOC / "IK Multimedia")).expanduser().resolve()
PRESETS = IK / "AmpliTube 5" / "Presets"
LIBRARY = IK / "TONEX" / "Library.db"
VST = (
    Path(os.environ.get("CommonProgramFiles", r"C:\Program Files\Common Files"))
    / "VST3"
    / "IK Multimedia"
    / "AmpliTube 5.vst3"
)
if VST.is_dir():
    VST = VST / "Contents" / "x86_64-win" / VST.name
DEMUCS = Path(os.getenv("TONELAB_DEMUCS", sys.executable))
personal = BASE / "local.json"
CONFIG_WARNING = ""
if not os.environ.get("TONELAB_DEMUCS") and personal.exists():
    try:
        DEMUCS = Path(
            json.loads(personal.read_text(encoding="utf-8-sig")).get("demucs", sys.executable)
        )
    except (OSError, ValueError, TypeError, AttributeError):
        CONFIG_WARNING = "Invalid local.json ignored. Check the optional Demucs configuration."
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/5c90dfd2-34c22ccb.th"
RUNS = DATA / "sessions"
MEDIA = DATA / "audio"
TEMPLATES = BASE / "templates"
INDEX = DATA / "index.sqlite"
SR = 48000
ANALYSIS_VERSION = 2
VERSION = "2.1.0"


def audio_only():
    return os.environ.get("TONELAB_AUDIO_ONLY") == "1"


TASKS = {
    "analyze",
    "profile",
    "scan",
    "reamp",
    "match",
    "ir",
    "effects",
    "compare",
    "pitch",
    "mono",
}
FORMATS = {
    ".wav",
    ".wave",
    ".mp3",
    ".ogg",
    ".flac",
    ".aif",
    ".aiff",
    ".opus",
    ".m4a",
    ".mp4",
    ".webm",
}
sys.path.insert(0, str(BASE / "python"))


def init():
    for path in (DATA, RUNS, MEDIA, TEMPLATES):
        path.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(INDEX, timeout=12)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS prints (
            guid text, source text, rig text, status text, features text, updated real,
            PRIMARY KEY(guid,source,rig))""")
        db.commit()


def safe(text, maxlen=70):
    return re.sub(r"[^\w .()+-]", "", str(text)).strip(". ")[:maxlen].strip(". ") or "Untitled"


def _replace(tmp, path):
    try:
        os.replace(tmp, path)
    except PermissionError:
        if os.name != "nt" or path.name != "state.json":
            raise
        # Windows MoveFileEx (os.replace) can reject an open destination
        # even with delete sharing. ReplaceFileW supports that case.
        import ctypes

        swap = ctypes.windll.kernel32.ReplaceFileW
        if not swap(str(path), str(tmp), None, 0, None, None):
            raise


def dump(path, obj):
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        for n in range(20):
            try:
                _replace(tmp, path)
                return
            except PermissionError:
                if n == 19:
                    raise
                time.sleep(min(0.01 * (n + 1), 0.08))
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def invalid_number(value):
    raise ValueError(f"Non-finite JSON number {value}.")


def _shared_reader(filename, flags):
    """Windows CPython opener. Keep an existing snapshot readable while it is replaced."""
    import _winapi
    import msvcrt

    share_read_write_delete = 1 | 2 | 4
    handle = _winapi.CreateFile(
        filename, _winapi.GENERIC_READ, share_read_write_delete, 0, _winapi.OPEN_EXISTING, 0, 0
    )
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


def _read_text(path):
    if os.name == "nt" and sys.implementation.name == "cpython" and path.name == "state.json":
        with open(path, encoding="utf-8-sig", opener=_shared_reader) as stream:
            return stream.read()
    return path.read_text(encoding="utf-8-sig")


def read(path):
    # On Windows even a reader can briefly lose access during an atomic
    # replacement. Retry transient sharing violations, never malformed JSON.
    for delay in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32):
        try:
            data = _read_text(path)
            break
        except (PermissionError, FileNotFoundError) as error:
            # ReplaceFileW can briefly hide the name from new readers while
            # existing handles still have access to their previous snapshot.
            if isinstance(error, FileNotFoundError) and (
                os.name != "nt" or path.name != "state.json"
            ):
                raise
            time.sleep(delay)
    else:
        data = _read_text(path)
    return json.loads(data, parse_constant=invalid_number)


def _wal_bytes():
    wal = Path(str(LIBRARY) + "-wal")
    try:
        return wal.stat().st_size
    except OSError:
        return 0


def alive(pid):
    """Is this process running? Opens no window and changes nothing."""
    if type(pid) is not int or pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.OpenProcess.restype = wintypes.HANDLE
    api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = api.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
    if not handle:
        return False
    try:
        return api.WaitForSingleObject(handle, 0) == 0x102  # still running
    finally:
        api.CloseHandle(handle)


def host_folder():
    return BASE / "render-host"


def host_record():
    """Status of ToneLab's own render host, or None when it is not running."""
    try:
        d = read(host_folder() / "host.json")
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or not alive(d.get("pid")):
        return None
    return d


def _host_catalog():
    """The library as read just before our own plugin opened it."""
    if not host_record():
        return None
    try:
        d = read(host_folder() / "catalog.json")
        rows = d["rows"]
        if d.get("library") != str(LIBRARY) or not isinstance(rows, list):
            return None
        return [r for r in rows if isinstance(r, dict) and "id" in r and "target" in r]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def library_users():
    """Process IDs with the TONEX library open, or None if Windows cannot tell.

    Uses the Restart Manager query only. It opens no handle on the vendor file and
    never asks an application to close.
    """
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Process(ctypes.Structure):
        _fields_ = [("pid", wintypes.DWORD), ("started", wintypes.FILETIME)]

    class Info(ctypes.Structure):
        _fields_ = [
            ("process", Process),
            ("name", wintypes.WCHAR * 256),
            ("service", wintypes.WCHAR * 64),
            ("kind", ctypes.c_int),
            ("status", wintypes.ULONG),
            ("session", wintypes.DWORD),
            ("restartable", wintypes.BOOL),
        ]

    files = [str(p) for p in (LIBRARY, Path(str(LIBRARY) + "-wal")) if p.exists()]
    if not files:
        return set()
    try:
        api = ctypes.WinDLL("rstrtmgr")
    except OSError:
        return None
    session = wintypes.DWORD()
    key = ctypes.create_unicode_buffer(64)
    if api.RmStartSession(ctypes.byref(session), 0, key):
        return None
    try:
        names = (wintypes.LPCWSTR * len(files))(*files)
        if api.RmRegisterResources(session, len(files), names, 0, None, 0, None):
            return None
        for size in (16, 128):
            needed, count = wintypes.UINT(), wintypes.UINT(size)
            rows, reason = (Info * size)(), wintypes.DWORD()
            code = api.RmGetList(
                session, ctypes.byref(needed), ctypes.byref(count), rows, ctypes.byref(reason)
            )
            if code == 0:
                return {int(rows[i].process.pid) for i in range(count.value)}
            if code != 234:  # more data
                return None
        return None
    finally:
        api.RmEndSession(session)


def catalog(q="", category="", amps=False):
    if audio_only():
        raise ValueError("This instance is in audio-only mode. Use measured exports.")
    if not LIBRARY.exists():
        raise FileNotFoundError("TONEX Library.db missing. Open your installed TONEX library once.")
    try:
        rows = _read_catalog()
    except RuntimeError:
        # Our own loaded plugin keeps the library open. Use the copy read before it
        # started. Any other writer still has to finish first.
        rows = _host_catalog()
        if rows is None:
            raise
    return _filter_catalog(rows, q, category, amps)


def _read_catalog():
    # Never create journal/shm files in IK folders. Refuse an actively changing library.
    wal = Path(str(LIBRARY) + "-wal")
    if wal.exists() and wal.stat().st_size > 32:
        raise RuntimeError("TONEX is writing its library. Retry once it has finished and closed.")
    before = LIBRARY.stat().st_mtime_ns
    with closing(
        sqlite3.connect(LIBRARY.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=3)
    ) as db:
        db.row_factory = sqlite3.Row
        rows = [
            dict(x)
            for x in db.execute("""SELECT GUID id, Tag_ModelName name, Target target,
            Tag_AmpName amp, Tag_CabName cab, Tag_ModelCategory category, Tag_StompName stomp,
            Favorite favorite FROM ToneModels ORDER BY Tag_ModelName COLLATE NOCASE, GUID""")
        ]
    if LIBRARY.stat().st_mtime_ns != before or (wal.exists() and wal.stat().st_size > 32):
        raise RuntimeError("Library changed during scanning. Retry when idle.")
    return rows


def _filter_catalog(rows, q, category, amps):
    tokens = str(q).casefold().split()
    return [
        r
        for r in rows
        if (not amps or r["target"] in (1, 2, 3, 4))
        and (not category or category.upper() == r["category"])
        and all(
            (
                t[4:] in str(r["amp"]).casefold()
                if t.startswith("amp:")
                else t in " ".join(str(x or "") for x in r.values()).casefold()
            )
            for t in tokens
        )
    ]


def store_prints(rows):
    """Commit this job's measurements as one unit, after all render checks."""
    if not rows:
        return
    values = [
        (guid, source, rig, status, json.dumps(features, allow_nan=False), time.time())
        for guid, source, rig, status, features in rows
    ]
    with closing(sqlite3.connect(INDEX, timeout=15)) as db:
        with db:
            db.executemany("INSERT OR REPLACE INTO prints VALUES(?,?,?,?,?,?)", values)


def prints(source=None, *, variants=False):
    with closing(sqlite3.connect(INDEX, timeout=15)) as db:
        found = {}
        blocked = set()
        query = """SELECT guid,source,rig,status,features FROM prints
                 ORDER BY updated DESC, rowid DESC"""
        for guid, src, rig, status, feat in db.execute(query):
            if variants:
                # Do not revive a failed model by showing a stale setting.
                if status not in ("imported", "rendered"):
                    blocked.add(guid)
                if guid in blocked:
                    continue
            elif guid in found:
                # Never override the latest rejection with an older success.
                if (
                    not source
                    or src != source
                    or status not in ("imported", "rendered")
                    or found[guid]["status"] not in ("imported", "rendered")
                    or found[guid]["source"] == source
                ):
                    continue
            try:
                features = json.loads(feat, parse_constant=invalid_number)
            except (TypeError, ValueError):
                continue
            if not isinstance(features, dict):
                continue
            if status != "rejected":
                import math

                bands = features.get("spectrum")
                metrics = features.get("metrics")
                if (
                    not isinstance(bands, list)
                    or len(bands) != 22
                    or not isinstance(metrics, dict)
                    or not all(type(v) in (float, int) and math.isfinite(v) for v in bands)
                    or any(
                        k not in metrics
                        or (metrics[k] is not None and type(metrics[k]) not in (float, int))
                        for k in ("attack_db", "edge_db", "tail_db", "spread_db", "harmonics_db")
                    )
                ):
                    continue
            found[(guid, src, rig) if variants else guid] = dict(
                status=status, source=src, rig=rig, features=features
            )
        return found


@contextmanager
def render_lock():
    """Only one offline host per Windows user. Process exit releases the lock."""
    if os.name != "nt":
        import fcntl

        with (BASE / "render.lock").open("a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
        return
    import msvcrt

    with (BASE / "render.lock").open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(
                "Another ToneLab batch is using AmpliTube. Wait for it or cancel that batch."
            ) from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def standalones_closed():
    """Only checks the vendor standalones. Never kill a process or close any application."""
    if audio_only():
        raise ValueError("Plugin access is disabled in this audio-only instance.")
    import subprocess

    if os.name != "nt":
        return
    p = subprocess.run(
        ["tasklist.exe", "/FO", "CSV", "/NH"],
        timeout=10,
        capture_output=True,
        creationflags=0x08000000,
    )
    if p.returncode:
        raise RuntimeError("Cannot verify standalone app status.")
    if any(
        n.lower().startswith((b'"amplitube 5.exe"', b'"tonex.exe"', b'"tonex modeler.exe"'))
        for n in p.stdout.splitlines()
    ):
        raise RuntimeError(
            "Close the standalone AmpliTube and TONEX apps before offline plugin work. Audio-only mode remains available."
        )


def ik_idle():
    """Full check, for use *before* a plugin is loaded or a preset is installed.

    A loaded plugin keeps the library's journal open, so repeating this check while our
    own plugin is running would report ToneLab itself as busy. Use still_safe() then.
    """
    standalones_closed()
    _finished_host()
    if _wal_bytes() > 32 and not _own_leftover():
        raise RuntimeError(
            "IK library is busy. Use audio mode or wait for the other session to finish."
        )
    # A DAW can hold the library for a long time before it writes anything to the journal.
    others = _other_users(os.getpid())
    if others:
        raise RuntimeError(
            "Another application has the IK library open (process "
            + ", ".join(map(str, sorted(others)))
            + "). Close it before offline plugin work or use audio mode."
        )


def _finished_host(patience=10):
    """Let our previous render host exit. It gives up its lock just before the library."""
    pids = set()
    for name in ("host.json", "last.json"):
        try:
            d = read(host_folder() / name)
            if name == "last.json" or d["state"] in ("closed", "failed"):
                pids.add(d["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    end = time.monotonic() + patience
    while pids and pids & (library_users() or set()) and time.monotonic() < end:
        time.sleep(0.2)


def _other_users(own):
    """Other processes that keep the library open. Empty if Windows cannot tell."""
    for wait in (0.2, 0.6, 0):
        others = (library_users() or set()) - {own}
        if not others:
            break
        # A virus scanner, an indexer or a catalog query can hold the file for a moment.
        time.sleep(wait)
    return others


def _own_leftover():
    """A journal left by our own closed render host, which no process has open."""
    for name in ("host.json", "last.json"):
        try:
            d = read(host_folder() / name)
            changed = Path(str(LIBRARY) + "-wal").stat().st_mtime
            if (
                not alive(d.get("pid"))
                and d["loaded_at"] - 5 <= changed <= d["seen_at"] + 90
                and library_users() == set()
            ):
                return True
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return False


def still_safe(own=None):
    """Check between renders, once our plugin owns its library connection.

    The journal is expected to be active now. Look for other applications instead.
    """
    standalones_closed()
    if _other_users(own or os.getpid()):
        raise RuntimeError(
            "Another application opened the IK library. Close it before more offline renders."
        )


def vst_version():
    import subprocess

    if audio_only() or os.name != "nt" or not VST.is_file():
        return ""
    try:
        return subprocess.check_output(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-Item -LiteralPath $env:TONELAB_VERSION_PATH).VersionInfo.ProductVersion",
            ],
            env={**os.environ, "TONELAB_VERSION_PATH": str(VST)},
            creationflags=0x08000000,
            timeout=12,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def gate():
    ik_idle()
    if vst_version() != "5.10.8":
        raise RuntimeError(
            "The opt-in AT5 template bridge was checked on Windows AmpliTube 5.10.8 only. Use exported audio or standard .vstpreset mode."
        )
    if not all((TEMPLATES / (k + ".at5p")).is_file() for k in ("native", "space")):
        raise RuntimeError(
            "Provide two compatible, user-owned templates as described in the README or use exported audio."
        )


def vst_location(plugin):
    name = {"tonex": "TONEX", "amplitube": "AmpliTube 5"}[plugin]
    if os.name == "nt":
        base = Path(os.environ.get("CommonProgramFiles", r"C:\Program Files\Common Files")) / "VST3"
    elif sys.platform == "darwin":
        base = Path("/Library/Audio/Plug-Ins/VST3")
    else:
        raise RuntimeError("IK VST3 hosts require a supported plugin platform. Use audio mode.")
    vst = base / "IK Multimedia" / (name + ".vst3")
    if not vst.exists():
        vst = base / (name + ".vst3")
    if not vst.exists():
        raise ValueError(f"{name} VST3 not found. Use exported audio.")
    if os.name == "nt" and vst.is_dir():
        native = vst / "Contents" / "x86_64-win" / vst.name
        if not native.is_file():
            raise ValueError("Unsupported Windows VST3 bundle.")
        return native
    return vst
