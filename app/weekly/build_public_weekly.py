"""Add the weekly page to the public site, without case counts (run after app/build_public.py, which empties OUT).

    python3 app/build_public.py && python3 app/weekly/build_public_weekly.py [--out ~/pixelMalariaBrazil_public_site]

app/weekly.html (app/weekly/make_weekly_html.py) is the monthly page by epi week, so this applies app/build_public.py's
protections to its data (app/data/weekly/, app/weekly/prepare_weekly_page.py):
  moved     localities to their public positions (lat_pub / lon_pub, the same as on the monthly public page)
  removed   observed cases and last week's cases per locality-week, cases as entered by Monday, the nowcast and the
            planning-window cases, which localities had cases in 2019-2023, mining alerts, local paths
  merged    INLA's three case-history terms and its two mining terms into one contribution; the transformer's
            per-locality "mining nearby" effect left out
  rounded   predictions and p0 to 3 significant digits, contributions and real-time changes to 2 decimals
  scored    plans as totals per week, computed by the local page (weekly.html#export-public-scores, headless Chrome) at
            the fixed budgets (0.25%-50%, at least 38 localities a week), all states, ranked by expected cases, shares
            rounded to 0.1%; a score is withheld where its target list differs from another published one by fewer
            than 30 localities (data/weekly/public_scores.js)
  kept      predictions, ranks, input effects, the Compare tab's aggregates, state-level delays and completeness
"""
import argparse
import functools
import html
import http.server
import json
import re
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from build_public import CHROME, MINE_TERMS, dump, load, rnd, sig  # noqa: E402

CASE_TERMS = ["c_log_cases_lag1", "c_log_cases_m52", "c_zero_lag1"]


def masked(a, fill=None):
    """An all-<fill> array in the page's sparse form (the page expands it)."""
    n = a["sparse"] if isinstance(a, dict) else len(a)
    return {"sparse": n, "j": [], "v": [], "fill": fill}


def public_scores(out):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(APP)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--virtual-time-budget=600000", "--dump-dom",
                              f"http://127.0.0.1:{srv.server_port}/weekly.html#export-public-scores"],
                             capture_output=True, text=True, timeout=1800).stdout
    finally:
        srv.shutdown()
    m = re.search(r'<pre id="publicScoresOut">(.*?)</pre>', dom, re.S)
    if not m:
        raise SystemExit("No scores from weekly.html#export-public-scores: check Chrome (set CHROME=...)")
    ps = json.loads(html.unescape(m.group(1)))
    n = ps["n_localities"]
    if ps.get("min_group", 0) < 30 or min(round(p * n) for p in ps["budgets"]) < 30:
        raise SystemExit("Public scores: budgets or the safety check are below 30 localities")
    for run in ps["runs"].values():
        for yr in run.values():
            for grid in yr["rt"].values():
                ns = [g[0]["n"] for g in grid]
                if min(b - a for a, b in zip(ns, ns[1:])) < 30:
                    raise SystemExit("Public scores: two budgets differ by fewer than 30 localities")
    ps["created"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    dump(out / "data/weekly/public_scores.js", "window.PUBLIC_SCORES = ", ps)
    print(f"weekly public_scores.js: {ps['checked']:,} list pairs checked, {ps['withheld']} week-scores withheld")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/pixelMalariaBrazil_public_site")
    out = Path(ap.parse_args().out).expanduser()
    if out.resolve() == APP.resolve() or not (out / "index.html").exists():
        raise SystemExit("--out must be the public site, built first by app/build_public.py")
    src = APP / "data/weekly"
    for f in ["weekly.js", "weekly_public_scores.js"]:       # the earlier weekly page's files
        (out / "data" / f).unlink(missing_ok=True)
    if (out / "data/weekly").exists():
        shutil.rmtree(out / "data/weekly")
    (out / "data/weekly/contrib").mkdir(parents=True)
    shutil.copy(APP / "weekly.html", out / "weekly.html")

    head, d = load(src / "app_data.js")
    L = d["locs"]
    L["lat"], L["lon"] = L.pop("lat_pub"), L.pop("lon_pub")
    for m in d["models"]:
        for k in ("sources", "irr_source"):
            m.pop(k, None)
        for y in m["years"].values():
            y["mu"] = [sig(v) for v in y["mu"]]
            y["cases"], y["lag1"] = masked(y["cases"]), masked(y["lag1"])
            if "p0" in y:
                y["p0"] = [sig(v) for v in y["p0"]]
        c = m.get("contrib")
        if c:
            merged = CASE_TERMS + MINE_TERMS
            idx = [c["terms"].index(t) for t in merged if t in c["terms"]]
            keep = [i for i in range(len(c["terms"])) if i not in idx]
            per = len(c["mean"][0])
            c["terms"] = [c["terms"][i] for i in keep] + ["c_case_history_mining"]
            c["coef"] = [c["coef"][i] for i in keep] + [None]
            c["mean"] = [rnd(c["mean"][i]) for i in keep] + [[round(sum(c["mean"][i][k] for i in idx), 2) for k in range(per)]]
            for f in sorted(src.glob(f"contrib/{c['key']}_*.js")):
                h, o = load(f)
                v = o["v"]
                case = [round(sum(v[t][q] for t in merged if t in v), 2) for q in range(len(o["li"]))]
                for t in merged:
                    v.pop(t, None)
                o["v"] = {t: rnd(a) for t, a in v.items()}
                o["v"]["c_case_history_mining"] = case
                dump(out / "data/weekly/contrib" / f.name, h, o, ");")
    dump(out / "data/weekly/app_data.js", head, d)

    X = json.loads((src / "explain_dl_mining.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
    for f in sorted(src.glob(f"contrib/{X['key']}_*.js")):
        h, o = load(f)
        o["v"] = {g: rnd(a) for g, a in o["v"].items() if g != "mining"}
        dump(out / "data/weekly/contrib" / f.name, h, o, ");")
    shutil.copy(src / "explain_dl_mining.js", out / "data/weekly/explain_dl_mining.js")

    head, r = load(src / "realtime.js")
    nulls = r["lag_nc"]["nulls"] if isinstance(r["lag_nc"], dict) else [j for j, v in enumerate(r["lag_nc"]) if v is None]
    mask = {"sparse": r["lag_nc"]["sparse"] if isinstance(r["lag_nc"], dict) else len(r["lag_nc"]), "j": [], "v": [], "nulls": nulls}
    r.update(lag_nc=mask, lag_rep=mask, window={"start_day": r["window"]["start_day"], "j": [], "n": []})
    dump(out / "data/weekly/realtime.js", head, r)
    head, ri = load(src / "realtime_mining.js")
    ri.update(dnc=rnd(ri["dnc"]), draw=rnd(ri["draw"]))
    dump(out / "data/weekly/realtime_mining.js", head, ri)
    head, rd = load(src / "realtime_dl_mining.js")
    rd.update(dnc=rnd(rd["dnc"]), draw=rnd(rd["draw"]), p0nc=[sig(v) for v in rd["p0nc"]], p0raw=[sig(v) for v in rd["p0raw"]])
    dump(out / "data/weekly/realtime_dl_mining.js", head, rd)

    for f in ["compare_mining.js", "delays.js"]:
        shutil.copy(src / f, out / "data/weekly" / f)
    public_scores(out)
    mb = sum(f.stat().st_size for f in (out / "data/weekly").rglob("*") if f.is_file()) / 1e6
    print(f"Wrote {out}/weekly.html and data/weekly ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
