# Locality-level malaria models, Brazilian Legal Amazon

[![CI](https://github.com/jsheen/pixelMalariaBrazil/actions/workflows/ci.yml/badge.svg)](https://github.com/jsheen/pixelMalariaBrazil/actions/workflows/ci.yml)

Monthly and weekly malaria hotspot targeting for 15,221 localities: INLA and transformer forecasts of each locality's
cases, used to choose which localities to visit. Public version of the targeting page (no case counts):
<https://justin-sheen.net/pixelMalariaBrazil/> · [tour with screenshots](docs/app_tour.md) · [Aliado, the targeting assistant](docs/aliado.md)

![The targeting page when it opens](docs/img/targeting.png)

**Data stays outside the repository**, in `~/pixelMalariaBrazil_secrets/`: the data, model results and locality
shapefile. `data/`, `results/`, `shapefile/locs_sf`, `shapefile/LOCAINF.csv` and `prelim/unaccounted/` are
git-ignored links into it, so the scripts' paths work unchanged (to set up a machine, make the same links, e.g.
`ln -s ~/pixelMalariaBrazil_secrets/results results`). The page shows localities by random code; the public copy
also drops case counts and displaces points at random, from a secret key kept with the data (see the tour).

## Docs

| Doc | What it covers |
|---|---|
| [docs/aliado.md](docs/aliado.md) | Aliado, the targeting assistant: what it does, screenshots, running it locally or hosted |
| [docs/app_tour.md](docs/app_tour.md) | Screenshot tour of the targeting page (public version), and how the public copy protects localities |
| [docs/known_at_the_time.md](docs/known_at_the_time.md) | What is known on each plan date (the 10th): the publication lag of MapBiomas Alerta deforestation and mining, fitting vs real-time plans, two training/real-time mismatches and how much they matter, why Alerta is not nowcast |
| [docs/mining_ablation.md](docs/mining_ablation.md) | Adding mining to both models: data, how the distance-weighted features are built, the new variables, timing, the runs and how they are compared |
| [docs/buffer_radius.md](docs/buffer_radius.md) | How much of each locality the 2 km circle holds (satellite outlines), and the steps for a possible 7 km build from the existing exports |
| [pipeline/README.md](pipeline/README.md) | Real-time data pipeline: Earth Engine pulls, mining inputs, SIVEP cases and nowcast, next month's model data |
| [pipeline/weekly/README.md](pipeline/weekly/README.md) | The weekly data build, by epidemiological week: history, real-time inputs, differences from the monthly build |
| [dl/README.md](dl/README.md) | The transformer: inputs, training, hold-out and real-time predictions |

## Layout

| Folder | What it holds |
|---|---|
| `src/data/` | 2 km data build: `0_allocate.R` → `1_merge.R` (writes `merged.csv`), then checks: `2_checkMerged.R`, `2_checkLocIssues.R` (writes the dropped-localities list), `2_checkNeighborGraph.R` |
| `cluster/` | FASRC: `locality_models.R` (fits; `CASE_LAGS=1`, `TRAIN_END_YEAR`, `MINING=1`, `CONFIG=1`), `predict_All.R`, `predict_All_samples.R`, `predict_holdout.R` (hold-out years, or `INSAMPLE=1`), `run_locality.sh`. On FASRC these sit at the top of `~/pixelMalariaBrazil` (no `cluster/` folder) and jobs are submitted from there; `dl/` keeps its folder |
| `dl/` | The transformer (see `dl/README.md`) |
| `src/plots/` | Figures, run locally on results copied from the cluster (below); `src/plots/paper/` makes the paper's figures and tables |
| `analysis/` | Where cases persist and spread (`persistence.py`, `spread_tests.py`, `spread_maps.py`, `spread_report.py`), and checks such as INLA's neighbour graph (`graph_check_current.py`) |
| `gee/` | Earth Engine scripts, monthly and weekly |
| `app/` | Targeting page (below) |
| `pipeline/` | Real-time inputs (see `pipeline/README.md`) |

## Weekly models

The weekly versions sit beside the monthly ones and leave them unchanged. The models in the paper:

| | Weekly | Monthly |
|---|---|---|
| Data build | `src/data/weekly/`, `pipeline/weekly/`, `gee/weekly/` | `src/data/`, `pipeline/`, `gee/monthly/` |
| INLA (type 2 zero-inflated negative binomial, cases within 10 km) | `cluster/neighbours/*_weekly_zinb2_nb4wk.R` | `cluster/neighbours/*_zinb2_nb.R` |
| Transformer (cases within 10 km) | `dl/weekly/`, `dl/neighbours/*weekly*` | `dl/`, `dl/neighbours/` |
| INLA results | `results/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk/` | `results/holdout_2km/train2023_zinb2_nb10/caselags/mining/` |
| Transformer results | `results/weekly/dl/train2023_mining_nb10_4wk/` | `results/dl/train2023_mining_nb10/` |
| Page | `app/weekly.html` (`app/weekly/`, `app/neighbours/`) | `app/index.html` |

`cluster/neighbours/submit_nb10_4wk.sh` submits the weekly runs and `submit_nb10.sh` the monthly ones. All are fitted to data
up to 2023 and tested on 2024.

## Paper figures and tables

Scripts in `src/plots/paper/`, run locally. Images and Word tables go to the paper folder (set `PAPER_DIR` to change it), and
the numbers behind them to `results/paper/`. Each script's header gives its inputs and method.

| Output | Script | Run first |
|---|---|---|
| Figure 1: where and when cases occur | `figure1.py` | `analysis/persistence.py`, `analysis/spread_tests.py` |
| Figure 2: drivers and fit, weekly | `figure2.py` | `dl/neighbours/explain_weekly_nb.py` |
| Figure 3: choosing localities to visit | `figure3.py` | |
| S1: from the data to the evaluation | `figureS1.py` | |
| S2: how the transformer works | `figureS2.py` | |
| S3: where cases occurred, 2003–2024 | `figureS3.py` | `analysis/persistence.py` |
| S4: seasonality, onsets by cases nearby | `figureS4.py` | |
| S5: drivers and fit, monthly | `figureS5.py` | `dl/neighbours/explain_holdout_nb.py` |
| S6: importance of the inputs | `figureS6.py` | `permutation_importance.py`, `permutation_monthly.py` |
| S7, S8: fit by state, monthly and weekly | `figureS7_S8.py` | |
| S9: cases reached, visits finding no cases | `figureS9.py` | |
| S10: precision, AUC, calibration | `figureS10.py` | `tables.py`, `tables_information.py` |
| S11: weekly visits, example map | `figureS11.py` | |
| S12: limits of the data | `figureS12.py` | `outline_areas.R` |
| S13: differences between methods | `figureS13.py` | |
| Table 1, Tables S1–S4 | `tables_docx.py` | in order: `tables.py`, `tables_last_year.py`, `tables_intervals.py`, `tables_information.py`, `tables_counts.py`, `figureS9.py`; for S4, the random search in `dl/weekly/tuning/` (`submit_tuning.sh` on the cluster, then `compare_tuning.py`) |

Shared code: `common.py` (style, paths), `fits.py` (observed and predicted cases), `timing.py`, `forecast_performance.py`, and
`logistic_targeting.py` (the logistic baseline).

## Other plot scripts → outputs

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

Open `app/index.html` (monthly) or `app/weekly.html` (weekly) in Chrome; no server needed (only the basemap needs internet). It maps each locality by
predicted cases or P(≥ k cases) and picks the localities to visit under a monthly or weekly budget. The data files
(`app/data/`, git-ignored; weekly ones in `app/data/weekly/`) hold case counts and stay local. For the monthly page:

| File | Built by | What it holds |
|---|---|---|
| `app_data.js` | `app/pull_from_cluster.sh` → `app/prepare_app_data.R` | Both models' 2024 predictions and observed cases |
| `realtime.js` | `app/prepare_realtime_data.R` (after `prepare_app_data.R`), from `NOTI24_SIVEP.csv` | Every input as known on the 10th (cases + nowcast with 2023 delays, previous-year maps, Alerta published by then); cases in each 10th-to-9th visit window, on which the real-time plans are scored |
| `delays.js` | `app/prepare_delay_data.R`, from the latest raw SIVEP file (`NOTI25_SIVEP.csv`, Zenodo 20706949, CC-BY 4.0) | Reporting delays by state (summaries only) |
| `coverage.js` | `app/prepare_coverage_data.R`, from `NOTI24_SIVEP.csv`, the locality registry (`LOCAINF.csv`), `locs_sf` and the satellite outlines (`Localidade_29072025`) | Share of the year's cases in the page's localities and why the rest aren't, by state; locality sizes (inhabitants, buildings, outlined area) (summaries only) |
| `history.js` | `app/prepare_history_data.R [FROM TO]`, from `twokm/merged.csv` | Localities with any case in 2019–2023, for the "Targeted by state" table |

`app/build_public.py` builds the public copy (no counts, masked locations) for the `gh-pages` branch.

## Aliado: targeting assistant

Aliado is a separate page where a health inspector asks Claude where to send teams, in English or Portuguese,
using the same plans as the Targeting tab. What it does, screenshots, and how to run it locally or hosted:
[docs/aliado.md](docs/aliado.md).

The original 7 km data build (`src/archive_7km/`) and the early exploration scripts (`prelim/`) were removed; they
are in the git history up to commit `bb7bc53`.
