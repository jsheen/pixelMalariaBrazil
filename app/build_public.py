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
            can't be read back from the "why this locality" panel)
  rounded   predictions to 3 significant digits and contributions and real-time changes to 2 decimals, so
            they can't be inverted exactly to recover counts
  kept      predictions, ranks, input effects, the Compare tab's aggregate scores, state-level reporting delays
The page notices data/public.js and hides its observed-case charts and columns.
"""
import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path

APP = Path(__file__).resolve().parent
CASE_TERMS = ["c_log_cases_lag1", "c_log_cases_m12", "c_zero_lag1"]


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
            idx = [c["terms"].index(t) for t in CASE_TERMS if t in c["terms"]]
            keep = [i for i in range(len(c["terms"])) if i not in idx]
            merged_mean = [round(sum(c["mean"][i][k] for i in idx), 2) for k in range(12)]
            c["terms"] = [c["terms"][i] for i in keep] + ["c_case_history"]
            c["coef"] = [c["coef"][i] for i in keep] + [None]
            c["mean"] = [rnd(c["mean"][i]) for i in keep] + [merged_mean]
            key = c["key"]
            for f in sorted(src.glob(f"contrib/{key}_*.js")):
                h, o = load(f)
                v = o["v"]
                case = [round(sum(v[t][q] for t in CASE_TERMS if t in v), 2) for q in range(len(o["li"]))]
                for t in CASE_TERMS:
                    v.pop(t, None)
                o["v"] = {t: rnd(a) for t, a in v.items()}
                o["v"]["c_case_history"] = case
                dump(out / "data/contrib" / f.name, h, o, ");")
    dump(out / "data/app_data.js", head, d)

    # transformer explanations: rounded
    for f in sorted(src.glob("contrib/dl_*.js")):
        h, o = load(f)
        o["v"] = {g: rnd(a) for g, a in o["v"].items()}
        dump(out / "data/contrib" / f.name, h, o, ");")
    shutil.copy(src / "explain_dl.js", out / "data/explain_dl.js")

    # real time: keep the changes in log(mu) (rounded) and state-level completeness; no counts
    head, r = load(src / "realtime.js")
    mask = [None if v is None else 0 for v in r["lag_nc"]]
    r.update(dnc=rnd(r["dnc"]), draw=rnd(r["draw"]), lag_nc=mask, lag_rep=mask,
             window={"start_day": r["window"]["start_day"], "j": [], "n": []})
    dump(out / "data/realtime.js", head, r)
    head, rd = load(src / "realtime_dl.js")
    for k in ("dnc", "draw"):
        rd[k] = rnd(rd[k])
    for k in ("p0nc", "p0raw"):
        rd[k] = [sig(v) for v in rd[k]]
    dump(out / "data/realtime_dl.js", head, rd)

    # aggregates and maps, as they are
    for f in ["compare.js", "delays.js", "states.js", "munis.js", "areas.js"]:
        shutil.copy(src / f, out / "data" / f)
    (out / "data/public.js").write_text(
        "window.PUBLIC_BUILD = " + json.dumps({"created": datetime.now().strftime("%Y-%m-%d %H:%M")}) + ";\n")
    (out / ".nojekyll").write_text("")
    mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"Wrote {out} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
