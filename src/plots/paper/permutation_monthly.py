"""Permutation importance for the MONTHLY INLA and transformer models, all 12 months of 2024 (Figure S6B). Method, groups and swaps
as permutation_importance.py (weekly), whose functions are reused.
    python3 src/plots/paper/permutation_monthly.py inla
    python3 src/plots/paper/permutation_monthly.py transformer         # needs PyTorch
Writes results/paper/permutation_monthly_{inla,transformer}.csv (no case counts).
"""
import sys
import time

import numpy as np
import pandas as pd

from permutation_importance import FIXED, ROOT, SEC, save, scores, swaps

REPS = 3
INLA = ROOT / "results/holdout_2km/train2023_zinb2_nb10/caselags/mining"
DL = ROOT / "results/dl/train2023_mining_nb10"
FOREST = ["primary_prop_lag1", "secondary_prop_lag1", "deforestation_change_12mo_period_primary", "forest_area_prop", "edge_change_lag1"]
GROUPS = {
    "Own recent cases": (["c_log_cases_lag1", "c_log_cases_m12", "c_zero_lag1"], ["cases"]),
    "Cases within 10 km": (["c_z_nb10_log_lag1", "c_z_nb10_change"], ["nb10_log_lag1", "nb10_change"]),
    "Locality effect": (["c_locality"], ["loc", "state"]),
    "Roads, population, protected areas": ([f"c_z_{v}" for v in FIXED], FIXED),
    "Mining": (["c_z_mine_map_w10", "c_z_mine_alerta_w10"], [f"mine_{s}_w{k}" for s in ("map", "alerta") for k in (2, 5, 10, 25)]),
    "Forest and deforestation": ([f"c_z_{v}" for v in FOREST] + ["c_z_primary_prop_lag1:z_forest_area_prop"], FOREST),
    "Temperature and rainfall": (["c_tmax_grouped", "c_ptot_grouped"], ["temp_c_monthly_max_lag1", "precip_mm_monthly_total_lag1"]),
}
KEY = ["unique_id", "month"]


def inla():
    cols = sorted({c for g, _ in GROUPS.values() for c in g})
    pr = pd.read_csv(INLA / "holdout_2024/All_predictions.csv.gz", dtype={"unique_id": str}, usecols=KEY + ["cases", "expected", "eta"])
    ct = pd.read_csv(INLA / "holdout_2024/All_contributions.csv.gz", dtype={"unique_id": str}, usecols=KEY + cols)
    d = pr.merge(ct, on=KEY, validate="1:1").sort_values(KEY)
    n = d.unique_id.nunique(); assert len(d) == len(pr) == n * 12
    m = lambda c: d[c].to_numpy(float).reshape(n, 12)  # noqa: E731
    hp = pd.read_csv(INLA / "All_locality_hyperpar.csv")
    alpha = float(hp.loc[hp.term.str.contains("alpha"), "0.5quant"].iloc[0])
    mean = lambda e: np.exp(e) * (np.exp(e) / (1 + np.exp(e))) ** alpha  # noqa: E731
    Y, eta = m("cases"), m("eta")
    assert np.allclose(mean(eta), m("expected"), rtol=1e-3), "INLA expected counts not reproduced"
    base = scores(mean(eta), Y); rows = [("INLA", "none", -1, *base)]
    print(f"INLA: {n} localities x 12 months; top 5% {base[0]:.4f}, AP {base[1]:.4f}")
    for g, (cs, _) in GROUPS.items():
        part = sum(m(c) for c in cs)
        rows += [("INLA", g, r, *scores(mean(eta - part + part[p]), Y)) for r, p in enumerate(swaps(n, REPS))]
    save(rows, "monthly_inla")


def transformer(batch=4096):
    import torch
    sys.path.insert(0, str(ROOT / "dl"))
    import train as T
    from model import Forecaster, hurdle_mean
    ck = torch.load(DL / "model.pt", map_location="cpu", weights_only=False)
    k, dev = ck["args"], T.pick_device("auto")
    panel = T.Panel(SEC / "dl/panel_train2023_mining_nb10.npz", k["window"], dev)
    model = Forecaster(panel.n_feat, panel.n_loc, int(panel.state.max()) + 1, window=k["window"], d=k["d"], heads=k["heads"],
                       layers=k["layers"], loc_dim=k["loc_dim"], dropout=k["dropout"])
    model.load_state_dict(ck["state_dict"]); model.to(dev).eval()
    feats, months = panel.meta["features"], np.flatnonzero(panel.year == 2024)
    assert len(months) == 12 and all(f in feats for g, (_, fs) in GROUPS.items() for f in fs if f not in ("cases", "loc", "state"))
    ref = pd.read_csv(DL / "holdout_2024/All_predictions.csv.gz", dtype={"unique_id": str}).set_index(KEY).expected.unstack().loc[panel.ids].to_numpy()
    scored = pd.read_csv(INLA / "holdout_2024/All_predictions.csv.gz", usecols=["unique_id"], dtype=str).unique_id.unique()
    assert set(scored) == set(panel.ids) and (np.sort(panel.ids) == panel.ids).all(), "the two models score different localities"
    Y = panel.cases[:, months].cpu().numpy().astype(float)

    @torch.no_grad()
    def predict(names=(), perm=None):
        src = torch.from_numpy(np.arange(panel.n_loc) if perm is None else perm).to(dev)
        ix = [feats.index(f) for f in names if f in feats]
        E = np.empty((panel.n_loc, 12))
        for j, t in enumerate(months):
            span = slice(int(t) - panel.window, int(t) + 1)
            for i in range(0, panel.n_loc, batch):
                me = torch.arange(i, min(i + batch, panel.n_loc), device=dev); other = src[me]
                x = panel.X[me, span]
                if ix:
                    x = x.clone(); x[..., ix] = panel.X[other, span][..., ix]
                lc = panel.logc[other if "cases" in names else me, span].clone(); lc[:, -1] = 0
                who = other if "loc" in names else me
                lm, lp = model(x, lc, panel.moy[span].expand(len(me), -1), panel.state[who], who)
                E[i:i + batch, j] = hurdle_mean(lm.float(), lp.float(), model.log_size.detach().float()).cpu().numpy()
        return E

    t0 = time.time(); E = predict(); base = scores(E, Y)
    rel = np.abs(E - ref) / np.maximum(ref, 1e-3)
    print(f"transformer on {dev}: one pass {time.time() - t0:.0f} s; total {E.sum():.0f}, saved {ref.sum():.0f}; relative difference median "
          f"{np.median(rel):.1e}, 99.9% {np.quantile(rel, .999):.1e}; top 5% {base[0]:.4f} (saved {scores(ref, Y)[0]:.4f}), AP {base[1]:.4f}", flush=True)
    assert np.median(rel) < 0.02, "saved predictions not reproduced"
    rows = [("Transformer", "none", -1, *base)]
    for g, (_, names) in GROUPS.items():
        rows += [("Transformer", g, r, *scores(predict(names, p), Y)) for r, p in enumerate(swaps(panel.n_loc, REPS))]
        print(f"  {g} done, {time.time() - t0:.0f} s", flush=True)
    save(rows, "monthly_transformer")


if __name__ == "__main__":
    {"inla": inla, "transformer": transformer}[sys.argv[1]]()
