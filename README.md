# Locality-level malaria models, Brazilian Legal Amazon

[![CI](https://github.com/jsheen/pixelMalariaBrazil/actions/workflows/ci.yml/badge.svg)](https://github.com/jsheen/pixelMalariaBrazil/actions/workflows/ci.yml)

Monthly malaria hotspot targeting for 15,221 localities: INLA and transformer forecasts of each locality's cases,
used to choose which localities to visit each month. Public version of the targeting page (no case counts):
<https://justin-sheen.net/pixelMalariaBrazil/> · [tour with screenshots](docs/app_tour.md)

![The targeting page when it opens](docs/img/targeting.png)

Data (`~/pixelMalariaBrazil_secrets/`) is kept outside the repository.
So are the model results, the locality shapefile (`shapefile/locs_sf`, `shapefile/LOCAINF.csv`) and locality-level
checks: `data/`, `results/`, `shapefile/locs_sf`, `shapefile/LOCAINF.csv` and `prelim/unaccounted/` are links into
that folder (git-ignored), so the scripts' paths work unchanged. To set up a machine, make the same links, e.g.
`ln -s ~/pixelMalariaBrazil_secrets/results results`.
The targeting page (`app/`) shows localities by random code. The local page shows their true locations; the public
copy (`app/build_public.py`) has no case counts and displaces each point at random (adaptive, up to the 20th-nearest
locality's distance, within the municipality; isolated villages anywhere in it). Codes and displacements come from a
secret key; the key and the code-to-locality mapping stay in the secrets folder (see
`app/prepare_app_data.R`).

## Docs

| Doc | What it covers |
|---|---|
| [docs/app_tour.md](docs/app_tour.md) | Screenshot tour of the targeting page (public version), and how the public copy protects localities |
| [docs/known_at_the_time.md](docs/known_at_the_time.md) | What is known on each plan date (the 10th): publication lag of MapBiomas Alerta deforestation and mining, how fitting and real-time plans differ, the two training/real-time discrepancies, why Alerta is not nowcast |
| [docs/mining_ablation.md](docs/mining_ablation.md) | Adding mining to both models: data (annual garimpo map, Alerta illegal-mining clearings), distance-weighted features, the new variables, timing, the runs and how they are compared |
| [pipeline/README.md](pipeline/README.md) | Real-time data pipeline: Earth Engine pulls, SIVEP cases and nowcast, building next month's model data |
| [dl/README.md](dl/README.md) | The transformer: inputs, training, hold-out and real-time predictions |

## Layout

| Folder | What it holds |
|---|---|
| `src/data/` | 2 km data build: `0_allocate.R` → `1_merge.R` (writes `merged.csv`), then checks: `2_checkMerged.R`, `2_checkLocIssues.R` (writes the dropped-localities list), `2_checkNeighborGraph.R` (→ `results/graph_checks/`) |
| `cluster/` | Run on FASRC: `locality_models.R` (fits; `CASE_LAGS=1`, `TRAIN_END_YEAR`, `CONFIG=1` options), `predict_All.R`, `predict_All_samples.R`, `predict_holdout.R` (hold-out years, or `INSAMPLE=1` for a fitted year), `run_locality.sh`. On FASRC these scripts are kept at the top of `~/pixelMalariaBrazil` (no `cluster/` folder), and jobs are submitted from there; `dl/` keeps its folder |
| `src/plots/` | Figures, run locally on results copied from the cluster (below) |
| `app/` | Targeting page, opened in Chrome (see below) |
| `pipeline/` | Real-time inputs: pulls ERA5-Land, ONI, MapBiomas Alerta and mining; SIVEP cases with a nowcast; builds next month's model data (see `pipeline/README.md`) |

## Plot scripts → outputs

| Script | Reads | Writes |
|---|---|---|
| `forest.R` | `locality_models{,_2km}/*_locality.csv` | `locality_models_2km/forest_plots/` (7 km vs 2 km IRRs) |
| `targeting_insample.R` | `locality_models_2km/All_capture_*.csv` | `locality_models_2km/targeting_plots/` |
| `targeting_outsample.R` | `holdout_2km/train*/holdout_*/` | `rolling_2km/`: rule comparison, blends, sequential rule, low vs high transmission, tiers, monthly budget, `rolling_best_combination_by_budget_2km.csv` |
| `targeting_outsample_nb.R` | same | `rolling_2km/rolling_nb_*` (neighbour-smoothed rule) |
| `maps_nb.R` | same + `rolling_best_combination_by_budget_2km.csv` | `rolling_2km/rolling_maps_nb_2km.pdf`, `rolling_locality_map_summary_nb_2km.csv` |
| `nb_heterogeneity.R` | same + `rolling_nb_summary_2km.csv` | `rolling_2km/rolling_nb_heterogeneity_2km.pdf`, `rolling_nb_by_*` |
| `calibration.R` | `locality_models{,_2km}/All_predictions.csv.gz` | `compare_7km_2km/calibration*` |
| `timeseries.R` | same + `*_config/All_pred_*` | `compare_7km_2km/timeseries_*`, `fit_statistics.csv`, `band_coverage_<band_type>.csv` |

Run order: `targeting_outsample.R` before `maps_nb.R`; `targeting_outsample_nb.R` before `nb_heterogeneity.R`.

## Targeting app

Open `app/index.html` in Chrome (bookmark it). No server needed; only the basemap needs internet.
It maps each locality's 2 km buffer by predicted cases or P(≥ k cases) per month, and picks the localities
to visit under a monthly budget. `app/pull_from_cluster.sh` pulls the case-lag results and rebuilds
`app/data/app_data.js` with `app/prepare_app_data.R`. The app data holds case counts and stays local (git-ignored).
The Delays tab reads `app/data/delays.js`, built by `Rscript app/prepare_delay_data.R` from the most recent raw SIVEP file in
`~/pixelMalariaBrazil_secrets/sivep/` (currently `NOTI25_SIVEP.csv` from Zenodo record 20706949, CC-BY 4.0); it holds summaries only.
The Targeting tab's "Last month's cases" switch reads `app/data/realtime.js`, built by `Rscript app/prepare_realtime_data.R`
(after `prepare_app_data.R`) from `NOTI24_SIVEP.csv`: every model input as known on the 10th (cases + nowcast with 2023 delays, previous-year maps, Alerta alerts
published by then via pipeline/pull_alerta_vintages.py; the fit itself is unchanged), and cases notified in each 10th-to-9th visit window (the plans are scored
on those; the December window uses NOTI25 for January), for the model + nowcast vs the
simple last-month ranking. Holds case counts: local only.
The "Targeted by state" table's "Any case 2019–23" column reads `app/data/history.js`, built by `Rscript app/prepare_history_data.R [FROM TO]`
from `twokm/merged.csv`: the ids of localities with at least one case in the window (default 2019–2023). Local only.

The original 7 km data build (`src/archive_7km/`) and the early exploration scripts (`prelim/`) were removed;
they are in the git history up to commit `bb7bc53`.
