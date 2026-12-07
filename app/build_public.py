"""Build the public version of the targeting page: the same page, without case counts.

    python3 app/build_public.py [--out ~/pixelMalariaBrazil_public_site]

Then commit the folder's changes (git -C OUT add -A && git -C OUT commit -m update) and push it with GitHub Desktop.
The branch's history is public: an ordinary commit is fine while the masking stays the same (the secret key gives
the same points every build), but after changing it (the key, the placement, what is removed), replace the
branch with a single commit (git checkout --orphan) so the older, less protected versions are not left in its history.

The local page (app/index.html with app/data/) is left as it is. The copy written to OUT has:
  moved     every locality by adaptive jitter, isolated villages anywhere in their municipality (lat_pub / lon_pub
            from app/prepare_app_data.R)
  removed   observed cases and last month's cases per locality-month (app_data.js), cases as entered by the 10th,
            the nowcast and the planning-window cases (realtime.js), which localities had cases in 2019-2023
            (history.js), mining alerts (their true positions would narrow down nearby jittered localities),
            local file paths
  merged    INLA's three case-history terms into one "case history" contribution (so the counts behind them
            can't be read back from the "why this locality" panel), together with its two mining terms; the
            transformer's per-locality "mining nearby" effect is left out (nearby mining could be matched against
            the public mining maps to narrow down where a locality is)
  rounded   predictions to 3 significant digits and contributions and real-time changes to 2 decimals, so
            they can't be inverted exactly to recover counts
  scored    plans on the hold-out (cases reached by month, wasted visits, calibration) as totals only: computed by
            the local page itself (#export-public-scores, run in headless Chrome) at the fixed budgets of its
            "Share of localities" list (0.25%-50%, at least 38 localities a month), all states, ranked by expected
            cases, shares rounded to 0.1%; a score is withheld where its target list differs from another published
            list by fewer than 30 localities (data/public_scores.js). No per-state or per-locality scores
  kept      predictions, ranks, input effects, the Compare tab's aggregate scores, state-level reporting delays, the Coverage tab's totals (by category, state and size bin),
            for the model runs with the mining inputs only (labels containing "mining"; docs/mining_ablation.md):
            the public page has no switch between the runs without and with mining
The page notices data/public.js and hides its observed-case charts and columns.
"""
import argparse
import os
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

APP = Path(__file__).resolve().parent
CASE_TERMS = ["c_log_cases_lag1", "c_log_cases_m12", "c_zero_lag1"]
# nearby mining per locality-month (distance-weighted garimpo and Alerta clearings, which are public) could be matched
# against the public mining maps to narrow down where a locality is: merged with the case history (INLA), or left out
# of the per-locality breakdown (transformer); the aggregate effects stay on the Effects tab
MINE_TERMS = ["c_z_mine_map_w10", "c_z_mine_alerta_w10"]


def load(path):
    s = path.read_text()
    head = s[: s.index("{")]
    return head, json.loads(s[s.index("{"): s.rindex("}") + 1])


def dump(path, head, obj, wrap_close=";"):
    path.write_text(head + json.dumps(obj, separators=(",", ":"), allow_nan=False) + wrap_close + "\n")


def sig(v, n=3):
    if v is None or v == 0 or not math.isfinite(v):
        return v
    return round(v, n - 1 - int(math.floor(math.log10(abs(v)))))


def rnd(a, d=2):
    return [None if v is None else round(v, d) for v in a]


CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def write_public_scores(out):
    """Hold-out scores of the plans, as totals (see the docstring), from the local page in headless Chrome."""
    import functools, html, http.server, re, subprocess, threading
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    handler = functools.partial(Quiet, directory=str(APP))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--virtual-time-budget=120000", "--dump-dom",
                              f"http://127.0.0.1:{srv.server_port}/index.html#export-public-scores"],
                             capture_output=True, text=True, timeout=600).stdout
    finally:
        srv.shutdown()
    m = re.search(r'<pre id="publicScoresOut">(.*?)</pre>', dom, re.S)
    if not m:
        raise SystemExit("No scores from the page's export (#export-public-scores): check Chrome (set CHROME=...)")
    ps = json.loads(html.unescape(m.group(1)))
    n = ps["n_localities"]
    if ps.get("min_group", 0) < 30 or min(round(p * n) for p in ps["budgets"]) < 30:
        raise SystemExit("Public scores: budgets or the safety check are below 30 localities")
    for run in ps["runs"].values():           # nested budgets must differ by 30+ localities too
        for yr in run.values():
            for grid in yr["rt"].values():
                ns = [g[0]["n"] for g in grid]
                if min(b - a for a, b in zip(ns, ns[1:])) < 30:
                    raise SystemExit("Public scores: two budgets differ by fewer than 30 localities")
    ps["created"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    dump(out / "data/public_scores.js", "window.PUBLIC_SCORES = ", ps)
    print(f"public_scores.js: {ps['checked']:,} list pairs checked, {ps['withheld']} month-scores withheld")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/pixelMalariaBrazil_public_site")
    out = Path(ap.parse_args().out).expanduser()
    if out.resolve() == APP.resolve():
        raise SystemExit("--out must not be the app folder")
    # replace the site's files but keep its git folder (.git), so the update is an ordinary commit to push
    # from GitHub Desktop (the folder is the gh-pages branch of jsheen/pixelMalariaBrazil)
    if '"lat_pub"' not in (APP / "data/app_data.js").read_text():
        raise SystemExit("app_data.js has no public coordinates (lat_pub): rerun app/prepare_app_data.R")
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        if f.name != ".git":
            shutil.rmtree(f) if f.is_dir() else f.unlink()
    (out / "data/contrib").mkdir(parents=True)
    shutil.copy(APP / "index.html", out / "index.html")
    shutil.copytree(APP / "vendor", out / "vendor")
    src = APP / "data"

    # predictions: no counts, rounded; no local paths
    head, d = load(src / "app_data.js")
    L = d["locs"]                                       # public coordinates: isolated villages anywhere in their municipality
    L["lat"], L["lon"] = L.pop("lat_pub"), L.pop("lon_pub")
    d["models"] = [m for m in d["models"] if "mining" in m["label"].lower()]
    if len(d["models"]) != 2:
        raise SystemExit("Expected two model runs with mining (INLA and transformer) in app_data.js")
    for m in d["models"]:
        for k in ("sources", "irr_source"):
            m.pop(k, None)
        for y in m["years"].values():
            n = len(y["mu"])
            y["mu"] = [sig(v) for v in y["mu"]]
            y["cases"] = [None] * n
            y["lag1"] = [None] * n
            if "p0" in y:
                y["p0"] = [sig(v) for v in y["p0"]]
        c = m.get("contrib")
        if c:
            merged = CASE_TERMS + MINE_TERMS
            idx = [c["terms"].index(t) for t in merged if t in c["terms"]]
            name = "c_case_history_mining" if any(t in c["terms"] for t in MINE_TERMS) else "c_case_history"
            keep = [i for i in range(len(c["terms"])) if i not in idx]
            merged_mean = [round(sum(c["mean"][i][k] for i in idx), 2) for k in range(12)]
            c["terms"] = [c["terms"][i] for i in keep] + [name]
            c["coef"] = [c["coef"][i] for i in keep] + [None]
            c["mean"] = [rnd(c["mean"][i]) for i in keep] + [merged_mean]
            key = c["key"]
            for f in sorted(src.glob(f"contrib/{key}_*.js")):
                h, o = load(f)
                v = o["v"]
                case = [round(sum(v[t][q] for t in merged if t in v), 2) for q in range(len(o["li"]))]
                for t in merged:
                    v.pop(t, None)
                o["v"] = {t: rnd(a) for t, a in v.items()}
                o["v"][name] = case
                dump(out / "data/contrib" / f.name, h, o, ");")
    dump(out / "data/app_data.js", head, d)

    # transformer explanations (the run with mining): rounded
    for f in sorted(src.glob("contrib/dlm_*.js")):
        h, o = load(f)
        o["v"] = {g: rnd(a) for g, a in o["v"].items() if g != "mining"}
        dump(out / "data/contrib" / f.name, h, o, ");")
    shutil.copy(src / "explain_dl_mining.js", out / "data/explain_dl_mining.js")

    # real time: keep the changes in log(mu) (rounded) and state-level completeness; no counts. realtime.js keeps
    # only what both runs share (the INLA run without mining's changes are dropped); the runs' own changes are in
    # realtime_mining.js (INLA) and realtime_dl_mining.js (transformer)
    head, r = load(src / "realtime.js")
    mask = [None if v is None else 0 for v in r["lag_nc"]]
    r.update(dnc=[], draw=[], lag_nc=mask, lag_rep=mask,
             window={"start_day": r["window"]["start_day"], "j": [], "n": []})
    dump(out / "data/realtime.js", head, r)
    head, ri = load(src / "realtime_mining.js")
    ri.update(dnc=rnd(ri["dnc"]), draw=rnd(ri["draw"]))
    dump(out / "data/realtime_mining.js", head, ri)
    head, rd = load(src / "realtime_dl_mining.js")
    for k in ("dnc", "draw"):
        rd[k] = rnd(rd[k])
    for k in ("p0nc", "p0raw"):
        rd[k] = [sig(v) for v in rd[k]]
    dump(out / "data/realtime_dl_mining.js", head, rd)

    # aggregates and maps, as they are
    for f in ["compare_mining.js", "delays.js", "data_delays.js", "states.js", "munis.js", "areas.js", "coverage.js"]:
        shutil.copy(src / f, out / "data" / f)
    write_public_scores(out)
    (out / "data/public.js").write_text(
        "window.PUBLIC_BUILD = " + json.dumps({"created": datetime.now().strftime("%Y-%m-%d %H:%M")}) + ";\n")
    (out / ".nojekyll").write_text("")
    mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Wrote {out} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
