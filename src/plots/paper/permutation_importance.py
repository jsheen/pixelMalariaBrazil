"""Permutation importance of input groups in the 2024 forecasts, for the weekly INLA and transformer models (Figure S6A; monthly models: permutation_monthly.py).

    python3 src/plots/paper/permutation_importance.py inla --every 4 --offset 1 --reps 3          # seconds; from the saved contributions
    python3 src/plots/paper/permutation_importance.py panel          # 2020-2024 inputs of the transformer, to $PERM_PANEL
    python3 src/plots/paper/permutation_importance.py transformer --every 4 --offset 1 --reps 3   # PyTorch; ~12 min on an M1

One group at a time, each locality gets another locality's values (the same swap in every week, so the series and the
calendar stay whole; the same swaps for both models), and 2024 is predicted again with the saved fit. Importance = fall
in (1) the share of cases in the 5% of localities ranked highest each week, (2) average precision for any case.
Final case counts as inputs. The 15,221 localities scored in the paper. Inputs that are the same everywhere (week of
year, El Nino, year) can't change a week's ranking and are not tested.
Writes results/paper/permutation_{inla,transformer}.csv (no case counts). The panel holds case counts: keep it outside the repo.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[3]
SEC = Path.home() / "pixelMalariaBrazil_secrets"
INLA = ROOT / "results/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk"
DL = ROOT / "results/weekly/dl/train2023_mining_nb10_4wk"
OUT = ROOT / "results/paper"
PANEL = Path(os.environ.get("PERM_PANEL", SEC / "dl/panel_weekly_2020_2024_nb10_4wk.npz"))
FOREST = ["primary_prop_lag1", "secondary_prop_lag1", "deforestation_change_52wk_period_primary", "forest_area_prop", "edge_change_lag1"]
FIXED = ["protected_prop", "unpaved_km", "paved_km", "population"]
# group: (INLA contribution columns, transformer inputs; "cases", "loc", "state" are not covariates)
GROUPS = {
    "Own recent cases": (["c_log_cases_lag1", "c_log_cases_m52", "c_zero_lag1"], ["cases"]),
    "Cases within 10 km": (["c_z_nb10_log_lag1", "c_z_nb10_change"], ["nb10_log_lag1", "nb10_change"]),
    "Locality effect": (["c_locality"], ["loc", "state"]),
    "Roads, population, protected areas": ([f"c_z_{v}" for v in FIXED], FIXED),
    "Mining": (["c_z_mine_map_w10", "c_z_mine_alerta_w10"], [f"mine_{s}_w{k}" for s in ("map", "alerta") for k in (2, 5, 10, 25)]),
    "Forest and deforestation": ([f"c_z_{v}" for v in FOREST] + ["c_z_primary_prop_lag1:z_forest_area_prop"], FOREST),
    "Temperature and rainfall": (["c_tmax_grouped", "c_ptot_grouped"], ["temp_c_weekly_max_lag2", "precip_mm_weekly_total_lag2"]),
}


def scores(E, Y):
    """E, Y: localities x weeks. (share of cases in the top 5% each week, average precision over locality-weeks)."""
    n = int(np.ceil(0.05 * len(E)))
    top = np.argpartition(-E, n, axis=0)[:n]
    return np.take_along_axis(Y, top, 0).sum() / Y.sum(), average_precision_score(Y.ravel() > 0, E.ravel())


def swaps(n, reps):
    return [np.random.default_rng(1000 + r).permutation(n) for r in range(reps)]


def run_inla(a):
    cols = sorted({c for g, _ in GROUPS.values() for c in g})
    pr = pd.read_csv(INLA / "holdout_2024/All_predictions.csv.gz", dtype={"unique_id": str}, usecols=["unique_id", "week", "cases", "expected", "eta"])
    ct = pd.read_csv(INLA / "holdout_2024/All_contributions.csv.gz", dtype={"unique_id": str}, usecols=["unique_id", "week"] + cols)
    d = pr.merge(ct, on=["unique_id", "week"], validate="1:1").sort_values(["unique_id", "week"])
    n, w = d.unique_id.nunique(), d.week.nunique()
    assert len(d) == len(pr) == n * w
    m = lambda c: d[c].to_numpy(float).reshape(n, w)  # noqa: E731
    hp = pd.read_csv(INLA / "All_locality_hyperpar.csv")
    alpha = float(hp.loc[hp.term.str.contains("alpha"), "0.5quant"].iloc[0])
    mean = lambda eta: np.exp(eta) * (np.exp(eta) / (1 + np.exp(eta))) ** alpha  # noqa: E731
    Y, eta = m("cases"), m("eta")
    assert np.allclose(mean(eta), m("expected"), rtol=1e-3), "INLA expected counts not reproduced"
    sel = slice(a.offset, None, a.every)
    Y, eta = Y[:, sel], eta[:, sel]
    base = scores(mean(eta), Y)
    print(f"INLA: {n} localities x {Y.shape[1]} weeks; top 5% {base[0]:.4f}, AP {base[1]:.4f}")
    rows = [("INLA", "none", -1, *base)]
    for g, (cs, _) in GROUPS.items():
        part = sum(m(c) for c in cs)[:, sel]
        for r, p in enumerate(swaps(n, a.reps)):
            rows.append(("INLA", g, r, *scores(mean(eta - part + part[p]), Y)))
    save(rows, "inla")


def save(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.DataFrame(rows, columns=["model", "group", "rep", "top5", "ap"])
    f.to_csv(OUT / f"permutation_{name}.csv", index=False)
    b = f[f.group == "none"].iloc[0]
    k = f[f.group != "none"]
    print((100 * pd.DataFrame({"top5_fall": b.top5 - k.top5, "ap_fall": b.ap - k.ap}).groupby(k.group, sort=False).agg(["mean", "min", "max"])).round(2).to_string())


def build_panel(a):
    """As dl/neighbours/prepare_weekly_nb.py, for 2020-2024 only and with the training run's saved means and SDs."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pcsv
    meta = json.loads((SEC / "dl/panel_weekly_train2023_mining_nb10_4wk.json").read_text())
    feats = meta["features"][:-1]                                                       # the last is any_missing
    ids = np.sort(pd.read_csv(DL / "locality_embedding.csv.gz", dtype={"unique_id": str}).unique_id.to_numpy())

    def read(f, cols):
        r = pcsv.open_csv(f, read_options=pcsv.ReadOptions(block_size=1 << 24), convert_options=pcsv.ConvertOptions(
            include_columns=["unique_id", "year", "week"] + cols, column_types={"unique_id": "string", **{c: "float64" for c in cols}}))
        keep = pa.array(ids)
        out = [t for b in r if (t := pa.Table.from_batches([b]).filter(
            pc.and_(pc.greater_equal(b["year"], 2020), pc.is_in(b["unique_id"], keep)))).num_rows]
        return pa.concat_tables(out).to_pandas()

    W = SEC / "twokm_weekly"
    mine, nb = [f for f in feats if f.startswith("mine_") or f == "alerta_known"], [f for f in feats if f.startswith("nb10")]
    raw = [f for f in feats if f not in mine + nb + ["edge_change_lag1"]]
    d = read(W / "merged.csv.gz", ["cases", "UF_IBGE", "edge_prop"] + raw)
    key = lambda q: q.year.to_numpy() * 100 + q.week.to_numpy()  # noqa: E731
    wk = np.unique(key(d))
    N, T = len(ids), len(wk)
    assert len(d) == N * T, "incomplete panel"

    def grid(q, c, fill=np.nan):
        v = np.full((N, T), fill)
        v[np.searchsorted(ids, q.unique_id.to_numpy().astype(str)), np.searchsorted(wk, key(q))] = q[c]
        return v
    edge = grid(d, "edge_prop")
    ec = np.full((N, T), np.nan); ec[:, 53:] = edge[:, 52:-1] - edge[:, :-53]
    mi, ne = read(W / "mining_features.csv.gz", mine), read(W / "neighbour_features_10km_4wk.csv.gz", nb)
    X, missing = np.empty((N, T, len(feats) + 1), np.float32), np.zeros((N, T), bool)
    for j, f in enumerate(feats):
        v = ec if f == "edge_change_lag1" else grid(mi, f, 0.0) if f in mine else grid(ne, f) if f in nb else grid(d, f)
        s = meta["scale"][f]
        v = np.log1p(np.clip(v, 0, None)) if s["log1p"] else v
        missing |= np.isnan(v)
        X[:, :, j] = np.nan_to_num((v - s["mean"]) / s["sd"], nan=0.0)
    X[:, :, -1] = missing
    uf = grid(d, "UF_IBGE")[:, 0].astype(int)
    np.savez(PANEL, X=X, cases=grid(d, "cases").astype(np.float32), ids=ids.astype(str), uf=uf, year=wk // 100, week=wk % 100,
             state_idx=np.searchsorted(meta["uf_codes"], uf))
    PANEL.with_suffix(".json").write_text(json.dumps(meta))
    print(f"Wrote {PANEL}: {X.shape}, {wk[0]} to {wk[-1]}; rows with a missing input {missing[:, wk // 100 >= 2022].mean():.3%}")


def run_transformer(a):
    import torch
    sys.path[:0] = [str(ROOT / "dl/weekly"), str(ROOT / "dl")]
    from train_weekly import WeeklyForecaster, WeeklyPanel
    import train as T
    from model import hurdle_mean
    ck = torch.load(DL / "model.pt", map_location="cpu", weights_only=False)
    k, dev = ck["args"], T.pick_device("auto")
    panel = WeeklyPanel(PANEL, k["window"], dev)
    model = WeeklyForecaster(panel.n_feat, panel.n_loc, int(panel.state.max()) + 1, window=k["window"], d=k["d"], heads=k["heads"],
                             layers=k["layers"], loc_dim=k["loc_dim"], dropout=k["dropout"])
    model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    feats = panel.meta["features"]
    ref = pd.read_csv(DL / "holdout_2024/All_predictions.csv.gz", dtype={"unique_id": str}).sort_values(["unique_id", "week"])
    scored = np.isin(panel.ids, pd.read_csv(INLA / "holdout_2024/All_predictions.csv.gz", usecols=["unique_id"], dtype=str).unique_id.unique())
    pos = np.flatnonzero(scored)
    weeks = np.flatnonzero(panel.year == 2024)[a.offset::a.every]
    Y = panel.cases[:, weeks].cpu().numpy().astype(float)[scored]

    @torch.no_grad()
    def predict(group=None, perm=None):
        src = np.arange(panel.n_loc)
        if group:
            src[pos] = pos[perm]
        src = torch.from_numpy(src).to(dev)
        names = GROUPS[group][1] if group else []
        ix = [feats.index(f) for f in names if f in feats]
        E = np.empty((panel.n_loc, len(weeks)))
        for j, t in enumerate(weeks):
            span = slice(int(t) - panel.window, int(t) + 1)
            for i in range(0, panel.n_loc, a.batch):
                me = torch.arange(i, min(i + a.batch, panel.n_loc), device=dev); other = src[me]
                x = panel.X[me, span]
                if ix:
                    x = x.clone(); x[..., ix] = panel.X[other, span][..., ix]
                lc = panel.logc[other if "cases" in names else me, span].clone(); lc[:, -1] = 0
                moy = panel.moy[span].expand(len(me), -1)
                who = other if "loc" in names else me
                lm, lp = model(x, lc, moy, panel.state[who], who)
                E[i:i + a.batch, j] = hurdle_mean(lm.float(), lp.float(), model.log_size.detach().float()).cpu().numpy()
        return E

    t0 = time.time()
    E = predict()
    R = ref.expected.to_numpy().reshape(panel.n_loc, -1)[:, panel.week[weeks] - 1]
    assert (ref.unique_id.to_numpy()[::R.shape[0] and ref.week.nunique()] == panel.ids).all()
    rel = np.abs(E - R) / np.maximum(R, 1e-3)
    base = scores(E[scored], Y)
    print(f"transformer on {dev}: {len(weeks)} weeks in {time.time() - t0:.0f} s; vs saved predictions: total {E.sum():.1f} / {R.sum():.1f}, "
          f"relative difference median {np.median(rel):.1e}, 99.9% {np.quantile(rel, .999):.1e}; top 5% {base[0]:.4f} "
          f"(saved {scores(R[scored], Y)[0]:.4f}), AP {base[1]:.4f}", flush=True)
    if a.check:
        return
    rows = [("Transformer", "none", -1, *base)]
    for g in GROUPS:
        for r, p in enumerate(swaps(len(pos), a.reps)):
            rows.append(("Transformer", g, r, *scores(predict(g, p)[scored], Y)))
        print(f"  {g} done, {time.time() - t0:.0f} s", flush=True)
    save(rows, "transformer")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["inla", "panel", "transformer"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--every", type=int, default=1, help="use every n-th week of 2024")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--check", action="store_true", help="only compare with the saved predictions")
    args = ap.parse_args()
    {"inla": run_inla, "panel": build_panel, "transformer": run_transformer}[args.what](args)
