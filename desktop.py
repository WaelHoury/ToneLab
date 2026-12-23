"""Loopback-only desktop UI. No external resources, requests or telemetry."""

import hashlib
import json
import re
import secrets
import shutil
import threading
import urllib.parse as url
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import app
import renderhost
from config import FORMATS, MEDIA, ROOT, prints, read, safe

TOKEN = secrets.token_urlsafe(32)
lock = threading.Lock()
jobs = {}


def allowed_file(sid, name):
    f = app.session(sid)
    d = app.report(f)
    allowed = {"result.json", *d["artifacts"], *[c["audition"] for c in d["clips"]]}
    path = (f / name).resolve()
    if name not in allowed or path.parent != f.resolve() or not path.is_file():
        raise ValueError("File unavailable.")
    return path


def resolve(value):
    if re.fullmatch(r"[a-f0-9]{32}\.[a-z0-9]+", value):
        path = MEDIA / value
        if path.is_file() and path.resolve().parent == MEDIA.resolve():
            return str(path)
    if value.startswith("session/"):
        _, sid, file = value.split("/")
        if not file.endswith(".wav"):
            raise ValueError("Choose an audio file.")
        return str(allowed_file(sid, file))
    raise ValueError("Select the file again.")


def submit(req):
    if req.get("mode", "audio") != "audio" and req.get("allow_plugin") is not True:
        raise ValueError("Confirm local plugin use first.")
    labels = {}

    def local(item, plugin=False):
        path = resolve(item["key"])
        if path.lower().endswith(".at5p") or plugin != path.lower().endswith(".vstpreset"):
            raise ValueError("Unexpected file type")
        labels[path] = safe(item["name"], 100)
        return path

    if "base_preset" in req:
        path = resolve(req["base_preset"]["key"])
        if not path.lower().endswith(".at5p"):
            raise ValueError("Choose a trusted AT5 preset.")
        req["base_preset"] = path
    for key in ["reference", "di", "cabinet_ir"]:
        if key in req:
            req[key] = local(req[key])
    if "impulses" in req:
        req["impulses"] = [local(item) for item in req["impulses"]]
    for key in ("wet", "presets"):
        if key in req:
            req["take_labels"] = [safe(item["name"], 100) for item in req[key]]
            req[key] = [local(x, key == "presets") for x in req[key]]
    req["labels"] = labels
    with lock:
        if any(p.poll() is None for p in jobs.values()):
            raise ValueError("A local job is already running.")
        f, p = app.dispatch(req)
        jobs[f.name] = p
        return dict(id=f.name)


class Handler(BaseHTTPRequestHandler):
    timeout = 45

    def log_message(self, *a):
        pass

    def headers_ok(self, post=False):
        host = "127.0.0.1:" + str(self.server.server_address[1])
        if self.headers.get("Host") != host:
            return False
        if self.headers.get("Sec-Fetch-Site", "") in ("cross-site", "same-site"):
            return False
        if post and self.headers.get("Origin") != "http://" + host:
            return False
        return True

    def headers_out(self, code, content, length):
        self.send_response(code)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self'; frame-ancestors 'none'; form-action 'none'; base-uri 'none'; object-src 'none'; style-src 'self' 'unsafe-inline'",
        )
        self.end_headers()

    def send(self, value, code=200):
        b = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.headers_out(code, "application/json; charset=utf-8", len(b))
        self.wfile.write(b)

    def do_GET(self):
        if not self.headers_ok():
            return self.send({}, 403)
        path = url.urlparse(self.path).path
        if path in (
            "/",
            "/app.js",
            "/style.css",
            "/mark.svg",
            "/console.css",
            "/console.js",
            "/studio.js",
            "/studio.css",
        ):
            name = "index.html" if path == "/" else path[1:]
            b = (ROOT / "ui" / name).read_bytes().replace(b"__TOKEN__", TOKEN.encode())
            self.headers_out(
                200,
                {
                    "html": "text/html",
                    "js": "text/javascript",
                    "css": "text/css",
                    "svg": "image/svg+xml",
                }[name.split(".")[-1]]
                + "; charset=utf-8",
                len(b),
            )
            return self.wfile.write(b)
        if path.startswith("/file/" + TOKEN + "/"):
            try:
                _, _, _, sid, name = path.split("/")
                file = allowed_file(sid, url.unquote(name))
            except Exception:
                return self.send({}, 404)
            self.headers_out(
                200,
                {"wav": "audio/wav", "json": "application/json", "csv": "text/csv"}.get(
                    file.suffix[1:], "application/octet-stream"
                ),
                file.stat().st_size,
            )
            try:
                with file.open("rb") as f:
                    shutil.copyfileobj(f, self.wfile)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            return
        self.send({}, 404)

    def upload(self, n):
        if not 0 < n <= 512 * 1024**2:
            raise ValueError("Choose a local file under 512 MB or trim it first.")
        ext = url.parse_qs(url.urlparse(self.path).query)["ext"][0].lower()
        if ext not in FORMATS | {".vstpreset", ".at5p"}:
            raise ValueError("Choose a supported file format.")
        temp = MEDIA / (secrets.token_hex(16) + ".part")
        h = hashlib.sha256()
        try:
            with temp.open("xb") as f:
                while n:
                    b = self.rfile.read(min(n, 1024**2))
                    if not b:
                        raise ValueError("File read interrupted.")
                    f.write(b)
                    h.update(b)
                    n -= len(b)
            dest = MEDIA / (h.hexdigest()[:32] + ext)
            if not dest.exists():
                temp.replace(dest)
            return dict(key=dest.name)
        finally:
            temp.unlink(missing_ok=True)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not self.headers_ok(True) or self.headers.get("X-ToneLab") != TOKEN:
                # Windows can reset a socket with an unread request body before
                # the client receives the rejection. Never parse that body.
                if 0 < n <= 131072:
                    self.rfile.read(n)
                return self.send({}, 403)
            op = url.urlparse(self.path).path
            if op == "/upload":
                ext = url.parse_qs(url.urlparse(self.path).query).get("ext", [""])[0].lower()
                if ext not in FORMATS | {".vstpreset", ".at5p"}:
                    if 0 < n <= 131072:
                        self.rfile.read(n)
                    raise ValueError("Choose a supported file format.")
                return self.send(self.upload(n))
            if n > 131072 or n < 2:
                raise ValueError("Invalid request")
            r = json.loads(self.rfile.read(n))
            if not isinstance(r, dict):
                raise ValueError("Expected a JSON object.")
            if op == "/home":
                current = next((k for k, p in jobs.items() if p.poll() is None), None)
                return self.send(
                    dict(
                        history=app.history(),
                        status=self.server.info,
                        active=current,
                        host=renderhost.status(),
                    )
                )
            if op == "/host":
                if r.get("action", "status") == "stop":
                    return self.send(renderhost.stop(wait=20))
                return self.send(renderhost.status())
            if op == "/controls":
                from refinement import controls, read_preset

                return self.send(controls(read_preset(resolve(r["key"]))))
            if op == "/devices":
                return self.send(app.devices())
            if op == "/catalog":
                return self.send(
                    app.query(
                        r.get("q", ""), r.get("category", ""), True, 80, int(r.get("offset", 0))
                    )
                )
            if op == "/index":
                return self.send(prints())
            if op == "/library":
                from musician import library

                return self.send(library(**r))
            if op == "/tuning":
                from musician import interpret, listening_profile

                return self.send(
                    dict(
                        direction=interpret(r.get("direction", "")), preferences=listening_profile()
                    )
                )
            if op == "/song":
                from preparation import metadata

                return self.send(metadata(r.get("url")))
            if op == "/demo":
                from benchmark_real import demo

                with lock:
                    if any(p.poll() is None for p in jobs.values()):
                        raise ValueError("A local job is already running.")
                    f, p = app.dispatch(demo(MEDIA / ("demo-" + secrets.token_hex(8))))
                    jobs[f.name] = p
                    return self.send(dict(id=f.name))
            if op == "/submit":
                return self.send(submit(r))
            if op == "/shutdown":
                if any(p.poll() is None for p in jobs.values()):
                    raise ValueError("Wait for the current batch or cancel it first.")
                try:
                    renderhost.stop(wait=0)
                except (OSError, RuntimeError):
                    pass  # Another ToneLab window uses it. It closes itself when idle.
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return self.send({})
            sid = r["id"]
            f = app.session(sid)
            if op == "/state":
                return self.send(app.state(f, jobs[sid]) if sid in jobs else read(f / "state.json"))
            if op == "/result":
                d = app.report(f)
                try:
                    d["favorite"] = read(f / "preference.json")
                except (OSError, ValueError):
                    d["favorite"] = None
                return self.send(d)
            if op == "/cancel":
                if sid not in jobs:
                    raise ValueError("Unknown job")
                if app.state(f, jobs[sid])["status"] != "working":
                    raise ValueError("Job already finished.")
                (f / "cancel").touch()
                return self.send({})
            if op in ("/prefer", "/install"):
                if op == "/install" and r.get("confirm") is not True:
                    raise ValueError("Confirmation required")
                return self.send(app.choose(sid, r["file"], op == "/install"))
            self.send({}, 404)
        except Exception as e:
            self.send(dict(error=str(e)), 400)


def serve_local(port=0, open_ui=True):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.info = app.doctor()
        address = "http://127.0.0.1:" + str(server.server_address[1]) + "/"
        print("ToneLab · " + address, flush=True)
        if open_ui:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
