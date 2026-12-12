# Locality-level malaria models, Brazilian Legal Amazon

[![CI](https://github.com/jsheen/pixelMalariaBrazil/actions/workflows/ci.yml/badge.svg)](https://github.com/jsheen/pixelMalariaBrazil/actions/workflows/ci.yml)

Monthly malaria hotspot targeting for 15,221 localities: INLA and transformer forecasts of each locality's cases,
used to choose which localities to visit each month. Public version of the targeting page (no case counts):
<https://justin-sheen.net/pixelMalariaBrazil/> · [tour with screenshots](docs/app_tour.md) · [Aliado, the targeting assistant](#aliado-targeting-assistant)

![The targeting page when it opens](docs/img/targeting.png)

**Data stays outside the repository**, in `~/pixelMalariaBrazil_secrets/`: the data, model results and locality
shapefile. `data/`, `results/`, `shapefile/locs_sf`, `shapefile/LOCAINF.csv` and `prelim/unaccounted/` are
git-ignored links into it, so the scripts' paths work unchanged (to set up a machine, make the same links, e.g.
`ln -s ~/pixelMalariaBrazil_secrets/results results`). The page shows localities by random code; the public copy
also drops case counts and displaces points at random, from a secret key kept with the data (see the tour).

## Docs

| Doc | What it covers |
|---|---|
| [docs/app_tour.md](docs/app_tour.md) | Screenshot tour of the targeting page (public version), and how the public copy protects localities |
| [docs/known_at_the_time.md](docs/known_at_the_time.md) | What is known on each plan date (the 10th): the publication lag of MapBiomas Alerta deforestation and mining, fitting vs real-time plans, two training/real-time mismatches and how much they matter, why Alerta is not nowcast |
| [docs/mining_ablation.md](docs/mining_ablation.md) | Adding mining to both models: data, how the distance-weighted features are built, the new variables, timing, the runs and how they are compared |
| [docs/buffer_radius.md](docs/buffer_radius.md) | How much of each locality the 2 km circle holds (satellite outlines), and the steps for a possible 7 km build from the existing exports |
| [pipeline/README.md](pipeline/README.md) | Real-time data pipeline: Earth Engine pulls, mining inputs, SIVEP cases and nowcast, next month's model data |
| [dl/README.md](dl/README.md) | The transformer: inputs, training, hold-out and real-time predictions |

## Layout

| Folder | What it holds |
|---|---|
| `src/data/` | 2 km data build: `0_allocate.R` → `1_merge.R` (writes `merged.csv`), then checks: `2_checkMerged.R`, `2_checkLocIssues.R` (writes the dropped-localities list), `2_checkNeighborGraph.R` |
| `cluster/` | FASRC: `locality_models.R` (fits; `CASE_LAGS=1`, `TRAIN_END_YEAR`, `MINING=1`, `CONFIG=1`), `predict_All.R`, `predict_All_samples.R`, `predict_holdout.R` (hold-out years, or `INSAMPLE=1`), `run_locality.sh`. On FASRC these sit at the top of `~/pixelMalariaBrazil` (no `cluster/` folder) and jobs are submitted from there; `dl/` keeps its folder |
| `dl/` | The transformer (see `dl/README.md`) |
| `src/plots/` | Figures, run locally on results copied from the cluster (below) |
| `app/` | Targeting page (below) |
| `pipeline/` | Real-time inputs (see `pipeline/README.md`) |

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

Open `app/index.html` in Chrome; no server needed (only the basemap needs internet). It maps each locality by
predicted cases or P(≥ k cases) per month and picks the localities to visit under a monthly budget. Its data files
(`app/data/`, git-ignored) hold case counts and stay local:

| File | Built by | What it holds |
|---|---|---|
| `app_data.js` | `app/pull_from_cluster.sh` → `app/prepare_app_data.R` | Both models' 2024 predictions and observed cases |
| `realtime.js` | `app/prepare_realtime_data.R` (after `prepare_app_data.R`), from `NOTI24_SIVEP.csv` | Every input as known on the 10th (cases + nowcast with 2023 delays, previous-year maps, Alerta published by then); cases in each 10th-to-9th visit window, on which the real-time plans are scored |
| `delays.js` | `app/prepare_delay_data.R`, from the latest raw SIVEP file (`NOTI25_SIVEP.csv`, Zenodo 20706949, CC-BY 4.0) | Reporting delays by state (summaries only) |
| `coverage.js` | `app/prepare_coverage_data.R`, from `NOTI24_SIVEP.csv`, the locality registry (`LOCAINF.csv`), `locs_sf` and the satellite outlines (`Localidade_29072025`) | Share of the year's cases in the page's localities and why the rest aren't, by state; locality sizes (inhabitants, buildings, outlined area) (summaries only) |
| `history.js` | `app/prepare_history_data.R [FROM TO]`, from `twokm/merged.csv` | Localities with any case in 2019–2023, for the "Targeted by state" table |

`app/build_public.py` builds the public copy (no counts, masked locations) for the `gh-pages` branch.

## Aliado: targeting assistant

Aliado is a separate page where a health inspector asks Claude (Anthropic API, Claude Opus 5.5) where to send
teams and asks follow-up questions, in English or Portuguese. It uses the same plans as the Targeting tab: monthly
or weekly, INLA or transformer, by state, under a visit budget. It reads only the public build (shifted positions,
predictions, no case counts) and only what was known on the planning day: the nowcast, reporting delays and the
alerts published by then. Claude answers using lookups (`top_localities`, `get_locality`, `find_municipality`,
`state_delays`) and highlights the localities it talks about on the map. Clicking a locality on the map opens its
rank and risk factors, one bar per input. The risk-factor files are private and git-ignored.

![Aliado when it opens: question bar, suggested questions, and the week's target list on the map](docs/img/aliado_open.png)

![Aliado answering a question: the answer on the left, the localities it discusses highlighted on the map](docs/img/aliado_answer.png)

- **Local:** `zsh app/assistant/start.sh` (API key from the macOS Keychain; serves on 127.0.0.1 only). Setup,
  files and privacy notes: [app/assistant/README.md](app/assistant/README.md).
- **Hosted:** a password-protected copy on Fly.io (`app/assistant_hosted/`; redeploy with
  `zsh app/assistant_hosted/deploy.sh`). Each browser keeps its discussions private, encrypted with a key that only
  that browser holds. There is a daily question cap.

The original 7 km data build (`src/archive_7km/`) and the early exploration scripts (`prelim/`) were removed; they
are in the git history up to commit `bb7bc53`.
