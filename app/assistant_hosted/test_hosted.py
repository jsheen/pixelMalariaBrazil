"""Speed, memory and safety tests for the hosted Aliado (app/assistant_hosted/hosted.py).

    /opt/anaconda3/bin/python -m pytest app/assistant_hosted/test_hosted.py -v
    # against the live site instead (read-only checks only; the password comes from the Keychain):
    ALIADO_TEST_URL=https://aliado-35b4e4.fly.dev \
    ALIADO_TEST_PW="$(security find-generic-password -s aliado-hosted-password -w)" \
    ALIADO_TEST_ADMIN="$(security find-generic-password -s aliado-hosted-admin -w)" \
        /opt/anaconda3/bin/python -m pytest app/assistant_hosted/test_hosted.py -v

Locally it starts its own copy on a free port with a test password, a fake API key, an API address that refuses
connections (so no question ever reaches Anthropic or costs anything), a daily cap of 3 and a temporary
discussions folder. It needs the same data as app/assistant/start.sh (the public build and app/data's
realtime_parts files).
"""
import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LIVE_URL = os.environ.get("ALIADO_TEST_URL", "").rstrip("/")
LIVE = bool(LIVE_URL)
PW = os.environ.get("ALIADO_TEST_PW", "") if LIVE else "test-password-123"
FAKE_KEY = "sk-ant-test-" + uuid.uuid4().hex        # must never appear in a response
LIMIT = 3
ADMIN = os.environ.get("ALIADO_TEST_ADMIN", "") if LIVE else "test-admin-" + uuid.uuid4().hex
local_only = pytest.mark.skipif(LIVE, reason="local-only: changes state or measures the process")

W_INLA = "INLA zinb2 + mining + neighbours, weekly (fit to 2023)"
W_DL = "Transformer + mining + neighbours, weekly (fit to 2023)"
M_INLA = "INLA zinb2 + mining + neighbours (fit to 2023)"


# ---------- helpers
def req(base, path, method="GET", user="tester", pw=None, body=None, headers=None, timeout=120):
    """(status, headers, body bytes, seconds). pw=None uses the right password; pw="" sends no credentials."""
    h = dict(headers or {})
    pw = PW if pw is None else pw
    if pw:
        h["Authorization"] = "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    if data is not None:
        h.setdefault("Content-Type", "application/json")
    r = urllib.request.Request(base + path, data=data, method=method, headers=h)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, resp.headers, resp.read(), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read(), time.perf_counter() - t0


def q(s):
    return urllib.request.quote(s)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------- the server under test
@pytest.fixture(scope="session")
def site():
    if LIVE:
        if not PW:
            pytest.exit("Set ALIADO_TEST_PW for the live site.")
        # wake it up (it may be asleep): wait until the real page is served
        for _ in range(60):
            try:
                st, _, b, _ = req(LIVE_URL, "/", timeout=30)
                if st == 200:
                    break
            except Exception:
                pass
            time.sleep(2)
        yield {"base": LIVE_URL, "startup_s": None, "first": None, "proc": None, "disc": None}
        return
    port, disc = free_port(), Path(tempfile.mkdtemp(prefix="aliado_test_disc_"))
    env = dict(os.environ, ANTHROPIC_API_KEY=FAKE_KEY, ASSISTANT_PASSWORD=PW, PORT=str(port),
               ASSISTANT_DISC_DIR=str(disc), ASSISTANT_DAILY_LIMIT=str(LIMIT), ASSISTANT_ADMIN_TOKEN=ADMIN,
               ANTHROPIC_BASE_URL="http://127.0.0.1:9")      # nothing listens there: no real API calls
    proc = subprocess.Popen([sys.executable, str(ROOT / "app/assistant_hosted/hosted.py")], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    base, t0, first = f"http://127.0.0.1:{port}", time.perf_counter(), None
    while True:          # the first answer once the port is open: should be the "starting up" page
        try:
            first = req(base, "/", timeout=5)
            break
        except (urllib.error.URLError, ConnectionError):
            if proc.poll() is not None or time.perf_counter() - t0 > 30:
                pytest.exit("hosted.py did not start:\n" + proc.stdout.read())
            time.sleep(0.1)
    first_api = req(base, "/api/meta", timeout=90)   # waits for the data instead of failing
    while req(base, "/", timeout=10)[0] != 200:
        if time.perf_counter() - t0 > 90:
            proc.kill()
            pytest.exit("hosted.py was not ready within 90 s")
        time.sleep(0.25)
    yield {"base": base, "startup_s": time.perf_counter() - t0, "first": first, "first_api": first_api,
           "proc": proc, "disc": disc}
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture(scope="session")
def base(site):
    return site["base"]


# =================================================================== startup
@local_only
def test_starting_page_while_loading(site):
    """Visitors who arrive while the data loads get a page that refreshes itself, not a broken map; an API call
    made then (a page left open while the machine slept) waits for the data and succeeds."""
    st, h, b, _ = site["first"]
    assert st == 503 and b"refresh" in b and b"starting up" in b
    st, _, b, _ = site["first_api"]
    assert st == 200


@local_only
def test_startup_time(site):
    """Ready (data loaded) within 30 s of launch; on Fly it is ~15 s from wake-up."""
    assert site["startup_s"] < 30, f"took {site['startup_s']:.1f} s"


# =================================================================== speed and size
PAGES = [("/", 1.0), ("/api/meta?freq=weekly", 1.0), ("/api/meta?freq=monthly", 1.0),
         ("/api/states", 2.0), ("/api/munis", 3.0), (f"/api/targets?freq=weekly&model={q(W_INLA)}&month=20&state=Amazonas&budget=200", 3.0),
         (f"/api/targets?freq=monthly&model={q(M_INLA)}&month=5&state=Amazonas&budget=200", 3.0)]


@pytest.mark.parametrize("path,limit", PAGES)
def test_fast_responses(base, path, limit):
    """Page and list requests are quick (limits are generous; locally they take well under a tenth of this)."""
    req(base, path)                                  # warm-up: first use may load a file
    st, _, b, t = req(base, path)
    slack = 1.0 if LIVE else 0.0                     # network round trips to Fly
    assert st == 200 and t < limit + slack, f"{path}: {st} in {t:.2f} s"


def test_page_size(base):
    st, _, b, _ = req(base, "/")
    assert st == 200 and len(b) < 300_000, f"page is {len(b) / 1e3:.0f} kB"


@pytest.mark.parametrize("model,freq,month", [(W_INLA, "weekly", 20), (W_DL, "weekly", 20), (M_INLA, "monthly", 5)])
def test_locality_panel_speed(base, model, freq, month):
    """The locality box: the first one for a model may load its risk-factor file; after that it's fast."""
    p = f"/api/why?freq={freq}&model={q(model)}&month={month}&state=&locality=L14288"
    st, _, b, t1 = req(base, p)
    assert st == 200 and json.loads(b).get("factors"), b[:200]
    assert t1 < 45, f"first panel took {t1:.1f} s"
    _, _, _, t2 = req(base, p.replace("L14288", "L20254"))
    assert t2 < (3 if LIVE else 1.5), f"next panel took {t2:.2f} s"


@local_only
def test_memory_fits_the_machine(site, base):
    """After both frequencies and all three risk-factor files are loaded, the process fits in the 2 GB machine."""
    psutil = pytest.importorskip("psutil")
    for model, freq in [(W_INLA, "weekly"), (W_DL, "weekly"), (M_INLA, "monthly")]:
        req(base, f"/api/why?freq={freq}&model={q(model)}&month=1&state=&locality=L14288")
    rss = psutil.Process(site["proc"].pid).memory_info().rss / 2**20
    assert rss < 1500, f"{rss:.0f} MB resident (machine has 2048 MB + 1024 MB swap)"


# =================================================================== access control
ROUTES = [("GET", "/"), ("GET", "/api/meta"), ("GET", "/api/targets?month=1"), ("GET", "/api/why?locality=L14288&month=1"),
          ("GET", "/api/discussions"), ("GET", "/site/index.html"), ("GET", "/vendor/leaflet.js"),
          ("POST", "/api/ask"), ("DELETE", "/api/discussions/" + "0" * 32)]


@pytest.mark.parametrize("method,path", ROUTES)
def test_needs_password(base, method, path):
    st, h, b, _ = req(base, path, method=method, pw="", body={"question": "hi"} if method == "POST" else None)
    assert st == 401 and "Basic" in (h.get("WWW-Authenticate") or "") and b == b""


def test_wrong_password_refused_and_slowed(base):
    st, _, b, t = req(base, "/api/meta", pw="not-the-password")
    assert st == 401 and b == b"" and t >= 0.9          # each wrong guess costs a second


def test_malformed_credentials(base):
    for hdr in ["Basic !!!notbase64", "Basic " + base64.b64encode(b"no-colon").decode(), "Bearer x", "Basic "]:
        st, _, _, _ = req(base, "/api/meta", pw="", headers={"Authorization": hdr})
        assert st == 401, hdr


def test_security_headers(base):
    _, h, _, _ = req(base, "/")
    assert h.get("X-Content-Type-Options") == "nosniff"
    assert h.get("X-Frame-Options") == "DENY"
    assert h.get("Referrer-Policy") == "no-referrer"
    assert "max-age" in (h.get("Strict-Transport-Security") or "")
    assert h.get("Cache-Control") == "no-store"


@pytest.mark.skipif(not LIVE, reason="live-only: HTTPS is Fly's job")
def test_http_redirects_to_https():
    try:
        r = urllib.request.urlopen(urllib.request.Request(LIVE_URL.replace("https://", "http://") + "/", method="HEAD"),
                                   timeout=30)
        assert r.url.startswith("https://")
    except urllib.error.HTTPError as e:            # followed to https, then asked for the password
        assert e.code == 401 and e.url.startswith("https://")


# =================================================================== files and inputs
@pytest.mark.parametrize("path", ["/site/../app/assistant_hosted/hosted.py", "/site/%2e%2e/%2e%2e/etc/passwd",
                                  "/site/..%2f..%2fapp/data/realtime_parts_mining.js", "/site//etc/passwd",
                                  "/site/data/../../../../etc/passwd", "/vendor/../assistant/server.py",
                                  "/app/data/realtime_parts_mining.js", "/realtime_parts_mining.js", "/.env"])
def test_no_files_outside_the_public_site(base, path):
    st, _, b, _ = req(base, path)
    assert st in (400, 404) and b"window.REALTIME_PARTS" not in b and b"root:" not in b and b"import" not in b[:200]


@pytest.mark.parametrize("did", ["../../_daily_count", "..%2f..%2fx", "A" * 32, "0" * 31, "0" * 33 + "/x", "%00"])
def test_bad_discussion_ids(base, did):
    st, _, _, _ = req(base, "/api/discussions/" + did)
    assert st in (400, 404)
    st, _, _, _ = req(base, "/api/discussions/" + did, method="DELETE")
    assert st in (400, 404)


@local_only
@pytest.mark.parametrize("body,length", [(b"x" * (300 * 1024), None), (b"{}", "-5"), (b"{}", "abc")])
def test_oversized_or_malformed_post(base, body, length):
    h = {"Content-Length": length} if length else None
    st, _, b, _ = req(base, "/api/ask", method="POST", body=body, headers=h)
    assert st == 413


def test_unknown_routes(base):
    assert req(base, "/api/nope")[0] == 404
    assert req(base, "/api/discussions/" + "0" * 32, method="PUT")[0] in (404, 501)


# =================================================================== no leaks
LEAK_PATHS = ["/", "/api/meta?freq=weekly", f"/api/targets?freq=weekly&model={q(W_INLA)}&month=20&state=&budget=300",
              f"/api/why?freq=weekly&model={q(W_INLA)}&month=20&state=&locality=L14288", "/api/discussions",
              "/api/nope", "/usage", "/usage?key=wrong"]


@pytest.mark.parametrize("path", LEAK_PATHS)
def test_no_secrets_in_responses(base, path):
    _, h, b, _ = req(base, path)
    text = b.decode("utf-8", "replace") + str(dict(h))
    assert PW not in text and (not ADMIN or ADMIN not in text)
    assert "sk-ant-" not in text and FAKE_KEY not in text
    assert "ANTHROPIC_API_KEY" not in text and "ASSISTANT_PASSWORD" not in text


def test_no_case_counts_in_target_list(base):
    """The tools and lists read the public build: no case counts per locality leave the server."""
    _, _, b, _ = req(base, f"/api/targets?freq=weekly&model={q(W_INLA)}&month=20&state=&budget=300")
    s = b.decode()
    for k in ("cases_entered", "with_nowcast", "had_cases", "reported"):
        assert k not in s, k


# =================================================================== visitors and the daily cap
def key_files(disc, key_hex):
    """The folder and cipher hosted.py derives from a browser key (same formulas)."""
    import hashlib
    from cryptography.fernet import Fernet
    k = bytes.fromhex(key_hex)
    folder = disc / ("k-" + hashlib.sha256(b"aliado-dir:" + k).hexdigest()[:32])
    return folder, Fernet(base64.urlsafe_b64encode(hashlib.sha256(b"aliado-enc:" + k).digest()))


KEY_A, KEY_B = uuid.uuid4().hex + uuid.uuid4().hex, uuid.uuid4().hex + uuid.uuid4().hex


def test_page_gives_each_browser_a_key(base):
    st, _, b, _ = req(base, "/")
    assert st == 200 and b"aliadoKey" in b and b"X-Aliado-Key" in b and b"crypto.getRandomValues" in b


@local_only
def test_discussions_private_to_the_browser(site, base):
    """Only the browser holding the key can list, open or delete its discussions; the file on disk is encrypted."""
    did, title = uuid.uuid4().hex, "alice's secret plan " + uuid.uuid4().hex[:6]
    folder, f = key_files(site["disc"], KEY_A)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{did}.bin"
    path.write_bytes(f.encrypt(json.dumps({"id": did, "title": title, "updated": time.time(), "settings": {},
                                           "display": [], "api": []}).encode()))
    assert title.encode() not in path.read_bytes()                     # encrypted at rest
    ids = lambda key, who="alice": [d["id"] for d in json.loads(req(base, "/api/discussions", user=who,
                                                                    headers={"X-Aliado-Key": key})[2])]
    assert did in ids(KEY_A) and did in ids(KEY_A, who="anyone")      # the key, not the name, opens them
    assert did not in ids(KEY_B, who="alice")                          # same name, other browser: nothing
    assert req(base, "/api/discussions", user="alice")[0] == 400       # no key: refused
    st, _, b, _ = req(base, f"/api/discussions/{did}", headers={"X-Aliado-Key": KEY_B})
    assert st in (400, 404) and title.encode() not in b
    req(base, f"/api/discussions/{did}", method="DELETE", headers={"X-Aliado-Key": KEY_B})
    st, _, b, _ = req(base, f"/api/discussions/{did}", headers={"X-Aliado-Key": KEY_A})
    assert st == 200 and json.loads(b)["title"] == title and "api" not in json.loads(b)
    assert req(base, f"/api/discussions/{did}", method="DELETE", headers={"X-Aliado-Key": KEY_A})[0] == 200
    assert not path.exists()


@pytest.mark.parametrize("key", ["../../etc", "0" * 63, "g" * 64, "0" * 65, "", "0" * 64 + "/.."])
def test_bad_browser_keys_refused(base, key):
    st, _, _, _ = req(base, "/api/discussions", headers={"X-Aliado-Key": key} if key else None)
    assert st == 400


@local_only
def test_question_without_key_is_refused_before_counting(base):
    st, _, b, _ = req(base, "/api/ask", method="POST", body={"question": "x"})
    assert st == 400 and "key" in json.loads(b)["error"]


@local_only
def test_daily_question_cap(base):
    """The cap counts every question, even failed ones; past it the site refuses without calling the API."""
    body = {"question": "test", "settings": {"freq": "weekly", "month": 20}}
    out = []
    for _ in range(LIMIT + 1):
        st, _, b, _ = req(base, "/api/ask", method="POST", body=body, timeout=120, headers={"X-Aliado-Key": KEY_A})
        out.append(json.loads(b.decode().strip().splitlines()[-1]))
    assert all(o["type"] == "error" for o in out)
    assert "limit" not in out[0]["error"].lower()             # the first ones fail at the (fake) API, not the cap
    assert "limit" in out[-1]["error"].lower(), out[-1]


# =================================================================== usage summary (run after the cap test)
@pytest.mark.parametrize("path,pw", [("/usage", None), ("/usage?key=wrong", None), ("/usage?key=", None),
                                     ("/usage?key=" + "x" * 40, None), ("/usage", "")])
def test_usage_summary_is_owner_only(base, path, pw):
    """Without the admin key the summary doesn't exist (404); without the password, 401."""
    st, _, b, _ = req(base, path, pw=pw)
    assert st == (401 if pw == "" else 404) and b"opens" not in b


@local_only
def test_usage_summary_counts(site, base):
    for who in ("carol", "Carol", "dave"):
        req(base, "/", user=who)
    st, _, b, _ = req(base, "/usage?key=" + ADMIN)
    text = b.decode()
    assert st == 200 and text.startswith("Today:")
    assert "carol: " in text and "2 opens" in text.split("carol: ")[1].splitlines()[0]
    assert "dave: " in text
    assert f"{LIMIT} questions (cap {LIMIT})" in text          # the cap test's questions were counted
    raw = (site["disc"] / "_usage.json").read_text()
    assert '"question": "test"' not in raw and "settings" not in raw     # no question text or page state kept


@pytest.mark.skipif(not (LIVE and ADMIN), reason="live-only, needs ALIADO_TEST_ADMIN")
def test_live_usage_summary(base):
    st, _, b, _ = req(base, "/usage?key=" + ADMIN, user="owner")
    assert st == 200 and b.decode().startswith(("Today:", "No visits"))
