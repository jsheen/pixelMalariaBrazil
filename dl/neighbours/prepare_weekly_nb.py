"""NEIGHBOUR VARIANT (copy of dl/weekly/prepare_weekly.py): with --mining, also adds the two neighbour inputs nb10_log_lag1 and
nb10_change (pipeline/neighbours/neighbour_features.py --weekly: cases within 10 km over the last 4 weeks, and the
change from the 4 weeks before).
Default output name gets _nb10_4wk. Otherwise unchanged.

Weekly merged.csv.gz -> one dense panel file for the weekly transformer (weekly copy of dl/prepare.py).

    python dl/weekly/prepare_weekly.py --train-end 2023 --mining [--limit-locs 2000]

Writes OUT (default ~/pixelMalariaBrazil_secrets/dl/panel_weekly_train<END>[_mining].npz): holds case counts, so it
stays with the data, outside the repository.

Same rows and inputs as the weekly INLA fit (cluster/weekly/locality_models_weekly.R) and, week for month, as
dl/prepare.py: drops Ceara and the localities with coordinate errors; the 9 fixed covariates (52-week deforestation
change; edge change = edge_prop minus 52 weeks earlier, lagged a week), weekly climate two weeks back (_lag2) and
ONI_lag1; with --mining the 8 distance-weighted mining inputs and alerta_known (pipeline/weekly/mining_features.py).
Case history enters as the sequence of past weekly counts. Scaling uses training years only (<= --train-end).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.csv as pcsv

SECRETS = Path("~/pixelMalariaBrazil_secrets").expanduser()

FIXED = ["primary_prop_lag1", "secondary_prop_lag1", "deforestation_change_52wk_period_primary",
         "forest_area_prop", "population", "protected_prop", "unpaved_km", "paved_km", "edge_change_lag1"]
CLIMATE = ["temp_c_weekly_max_lag2", "precip_mm_weekly_total_lag2", "ONI_lag1"]
LOG1P = {"population", "unpaved_km", "paved_km", "precip_mm_weekly_total_lag2"}
MINING = [f"mine_{src}_w{k}" for src in ("map", "alerta") for k in (2, 5, 10, 25)] + ["alerta_known"]
NB = ["nb10_log_lag1", "nb10_change"]
UF = {11: "Rondônia", 12: "Acre", 13: "Amazônas", 14: "Roraima", 15: "Pará", 16: "Amapá",
      17: "Tocantins", 21: "Maranhão", 51: "Mato Grosso"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=SECRETS / "twokm_weekly/merged.csv.gz")
    ap.add_argument("--mining-file", default=SECRETS / "twokm_weekly/mining_features.csv.gz")
    ap.add_argument("--dropped", default=SECRETS / "dropped_localities_coords.csv")
    ap.add_argument("--train-end", type=int, default=2023)
    ap.add_argument("--limit-locs", type=int, default=0, help="keep a random subset of localities (smoke tests)")
    ap.add_argument("--mining", action="store_true")
    ap.add_argument("--nb-file", default=SECRETS / "twokm_weekly/neighbour_features_10km_4wk.csv.gz")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or SECRETS / f"dl/panel_weekly_train{a.train_end}{'_mining_nb10_4wk' if a.mining else ''}"
                                  f"{'_small' if a.limit_locs else ''}.npz").expanduser()

    raw = [c for c in FIXED + CLIMATE if c != "edge_change_lag1"] + ["edge_prop"]
    tb = pcsv.read_csv(Path(a.data).expanduser(), convert_options=pcsv.ConvertOptions(
        include_columns=["year", "week", "time_idx", "unique_id", "cases", "UF_IBGE"] + raw,
        column_types={"unique_id": "string"}))
    dropped = pcsv.read_csv(Path(a.dropped).expanduser(),
                            convert_options=pcsv.ConvertOptions(column_types={"unique_id": "string"}))["unique_id"]
    keep = pc.and_(pc.not_equal(tb["UF_IBGE"], 23), pc.invert(pc.is_in(tb["unique_id"], dropped)))
    tb = tb.filter(keep).sort_by([("unique_id", "ascending"), ("time_idx", "ascending")])

    ids_all = tb["unique_id"].to_numpy(zero_copy_only=False).astype(str)
    ids, start = np.unique(ids_all, return_index=True)
    T = len(ids_all) // len(ids)
    if T * len(ids) != len(ids_all) or not np.all(np.diff(start) == T):
        raise SystemExit("Panel is not complete: every locality needs the same weeks")
    year = tb["year"].to_numpy().reshape(len(ids), T)
    week = tb["week"].to_numpy().reshape(len(ids), T)
    tix = tb["time_idx"].to_numpy().reshape(len(ids), T)
    if not (np.all(year == year[0]) and np.all(week == week[0])):
        raise SystemExit("Localities do not share the same weeks")
    if not np.all(np.diff(tix[0]) == 1):
        raise SystemExit("Weeks are not consecutive")
    print(f"{len(ids)} localities x {T} weeks ({year[0, 0]}-W{week[0, 0]:02d} to {year[0, -1]}-W{week[0, -1]:02d})")

    sel = np.arange(len(ids))
    if a.limit_locs:
        sel = np.sort(np.random.default_rng(0).choice(len(ids), a.limit_locs, replace=False))

    def col(name):
        return tb[name].to_numpy(zero_copy_only=False).astype(np.float64).reshape(len(ids), T)[sel]

    cases = col("cases").astype(np.float32)
    uf = tb["UF_IBGE"].to_numpy().reshape(len(ids), T)[sel, 0]
    edge = col("edge_prop")
    edge_change = np.full_like(edge, np.nan)
    edge_change[:, 52:] = edge[:, 52:] - edge[:, :-52]
    edge_change_lag1 = np.full_like(edge, np.nan)
    edge_change_lag1[:, 1:] = edge_change[:, :-1]

    feats = FIXED + CLIMATE + (MINING + NB if a.mining else [])
    mining_cols = {}
    if a.mining:
        import pandas as pd
        mf = pd.read_csv(Path(a.mining_file).expanduser(), dtype={"unique_id": str})
        mf["k"] = mf.year * 100 + mf.week
        li = {u: i for i, u in enumerate(ids[sel])}
        ti = {int(y) * 100 + int(w): j for j, (y, w) in enumerate(zip(year[0], week[0]))}
        mf = mf[mf.unique_id.isin(li) & mf.k.isin(ti)]
        r, c = mf.unique_id.map(li).values, mf.k.map(ti).values
        for f in MINING:
            v = np.zeros((len(sel), T))
            v[r, c] = mf[f].values
            mining_cols[f] = v
        print(f"Mining inputs: {len(mf):,} locality-weeks matched")
        del mf
        nf = pd.read_csv(Path(a.nb_file).expanduser(), dtype={"unique_id": str})
        nf["k"] = nf.year * 100 + nf.week
        nf = nf[nf.unique_id.isin(li) & nf.k.isin(ti)]
        r, c = nf.unique_id.map(li).values, nf.k.map(ti).values
        for f in NB:
            v = np.full((len(sel), T), np.nan)                 # unmatched or first two weeks: missing
            v[r, c] = nf[f].values
            mining_cols[f] = v
        print(f"Neighbour inputs: {len(nf):,} locality-weeks matched")
        del nf
    train_t = year[0] <= a.train_end
    X = np.empty((len(sel), T, len(feats) + 1), dtype=np.float32)
    scale = {}
    for j, f in enumerate(feats):
        v = edge_change_lag1 if f == "edge_change_lag1" else mining_cols[f] if f in mining_cols else col(f)
        if f in LOG1P:
            v = np.log1p(np.clip(v, 0, None))
        m, s = np.nanmean(v[:, train_t]), np.nanstd(v[:, train_t])
        s = s if s > 0 else 1.0
        scale[f] = {"mean": float(m), "sd": float(s), "log1p": f in LOG1P}
        X[:, :, j] = np.nan_to_num((v - m) / s, nan=0.0)
        missing = np.isnan(v) if j == 0 else missing | np.isnan(v)
    X[:, :, -1] = missing
    feats = feats + ["any_missing"]

    states = sorted(set(uf.tolist()))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, X=X, cases=cases, ids=ids[sel], uf=uf, state_idx=np.searchsorted(states, uf),
             year=year[0], week=week[0])
    meta = {"features": feats, "scale": scale, "train_end": a.train_end, "states": [UF.get(s, str(s)) for s in states],
            "uf_codes": states, "n_locs": int(len(sel)), "n_weeks": int(T), "source": str(a.data), "unit": "epi week"}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.0f} MB): X {X.shape}, {cases.sum():.0f} cases, "
          f"{len(states)} states, missing rows {missing.mean():.2%}")


if __name__ == "__main__":
    main()
