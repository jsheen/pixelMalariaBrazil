"""Aliado on a public URL (Fly.io): app/assistant/server.py, unchanged, behind a password.

    ASSISTANT_PASSWORD=... ANTHROPIC_API_KEY=... python app/assistant_hosted/hosted.py

What this adds around the local server (imported as is; nothing in it is edited):
- a password (HTTP Basic: any name, the shared password); the name keeps each visitor's discussions apart
- a daily cap on questions (ASSISTANT_DAILY_LIMIT, default 60, all visitors together; resets at midnight UTC)
- listening on 0.0.0.0:$PORT (default 8080) instead of 127.0.0.1, and a few security headers
- discussions under $ASSISTANT_DISC_DIR (default /disc, a Fly volume), one folder per visitor name
"""
import base64
import hashlib
import hmac
import json
import os
import re
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "assistant"))
import server  # noqa: E402

PASSWORD = os.environ.get("ASSISTANT_PASSWORD", "")
if len(PASSWORD) < 8:
    raise SystemExit("Set ASSISTANT_PASSWORD (8+ characters).")
LIMIT = int(os.environ.get("ASSISTANT_DAILY_LIMIT", "60"))
PORT = int(os.environ.get("PORT", "8080"))
DISC_ROOT = Path(os.environ.get("ASSISTANT_DISC_DIR", "/disc"))
COUNT_FILE = DISC_ROOT / "_daily_count.json"
MAX_BODY = 256 * 1024             # bytes accepted in one POST
READY = threading.Event()       # set once server.main() has loaded the data
STARTING = ("<!DOCTYPE html><meta charset=utf-8><meta http-equiv=refresh content=3><title>Aliado</title>"
            "<body style='font:16px system-ui;background:#081127;color:#eef2f6;display:grid;place-items:center;height:90vh'>"
            "<p>Aliado is starting up (about 15 seconds)… this page will refresh by itself.</p>").encode()
me = threading.local()          # the visitor of the request this thread is serving
count_lock = threading.Lock()


def visitor_dir():
    name = getattr(me, "name", "") or "guest"
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "guest"
    return DISC_ROOT / slug


# the server's discussion store, pointed at the visitor's own folder (the server looks these up at call time)
def disc_path(did):
    if not re.fullmatch(r"[0-9a-f]{32}", did or ""):
        raise ValueError("bad discussion id")
    return visitor_dir() / f"{did}.json"


def save(d):
    visitor_dir().mkdir(parents=True, exist_ok=True)
    disc_path(d["id"]).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


_listing = server.listing


_list_lock = threading.Lock()


def listing():
    with _list_lock:                # listing() reads the folder from DISC: point it at this visitor's, one at a time
        server.DISC = visitor_dir()
        return _listing()


server.disc_path, server.save, server.listing = disc_path, save, listing


def take_question():
    """Count one question against today's cap; False if the cap is reached."""
    day = time.strftime("%Y-%m-%d", time.gmtime())
    with count_lock:
        try:
            c = json.loads(COUNT_FILE.read_text())
        except Exception:
            c = {}
        if c.get("day") != day:
            c = {"day": day, "n": 0}
        if c["n"] >= LIMIT:
            return False
        c["n"] += 1
        DISC_ROOT.mkdir(parents=True, exist_ok=True)
        COUNT_FILE.write_text(json.dumps(c))
        return True


class Hosted(server.H):
    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Strict-Transport-Security", "max-age=31536000")
        super().end_headers()

    def authed(self):
        h = self.headers.get("Authorization", "")
        if h.startswith("Basic "):
            try:
                name, _, pw = base64.b64decode(h[6:]).decode("utf-8").partition(":")
            except Exception:
                name, pw = "", ""
            if hmac.compare_digest(hashlib.sha256(pw.encode()).digest(), hashlib.sha256(PASSWORD.encode()).digest()):
                me.name = name.strip()
                return True
        time.sleep(1)                    # slows password guessing
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Aliado (any name, shared password)", charset="UTF-8"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def starting(self):
        """While the data loads: the page says so and refreshes itself; API calls get a 503."""
        if READY.is_set():
            return False
        if self.path.split("?")[0] in ("/", "/index.html"):
            self.send(503, STARTING, "text/html; charset=utf-8")
        else:
            self.send(503, {"error": "Aliado is starting up; try again in a few seconds."})
        return True

    def do_GET(self):
        if self.authed() and not self.starting():
            super().do_GET()

    def do_DELETE(self):
        if self.authed() and not self.starting():
            super().do_DELETE()

    def do_POST(self):
        if not self.authed() or self.starting():
            return
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            size = -1
        if not 0 <= size <= MAX_BODY:     # a question and the map state are a few KB; refuse anything huge or malformed
            self.close_connection = True
            return self.send(413, {"error": "Request too large."})
        if self.path.split("?")[0] == "/api/ask" and not take_question():
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            self.wfile.write((json.dumps({"type": "error", "error": f"Today's limit of {LIMIT} questions is reached; "
                                          "try again tomorrow."}) + "\n").encode())
            return
        super().do_POST()


if __name__ == "__main__":
    # listen at once (visitors see "starting up" while the data loads); server.main() loads the data, then would build
    # its own server on 127.0.0.1: give it a stand-in that marks us ready and keeps the process running instead
    httpd = ThreadingHTTPServer(("0.0.0.0", PORT), Hosted)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    class Ready:
        def serve_forever(self):
            READY.set()
            print("Hosted: data loaded, serving", flush=True)
            threading.Event().wait()
    server.ThreadingHTTPServer = lambda addr, handler: Ready()
    print(f"Hosted: listening on 0.0.0.0:{PORT}, daily limit {LIMIT}, discussions in {DISC_ROOT}", flush=True)
    server.main()
