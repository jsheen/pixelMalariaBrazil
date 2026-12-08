# Real-time input pipeline

Pulls the monthly model inputs and builds the data for predicting the next month. The Alerta and mining pulls have
been run against the real sources; the monthly chain (`run_month.sh`) has not yet been run end to end. Settings are
in `config.yml`; Earth Engine project `ee-justinksheen`. Pulls use 2 km buffers (despite "7km" in some old file
names). Outputs hold case counts or locality ids, so `out_dir` is outside the repo.

| Step | Script | Source | Output (in `out_dir/`) |
|---|---|---|---|
| Temperature, rainfall | `pull_era5.py --month` | ERA5-Land daily aggregates: max of daily max, sum of daily rain | `<month>/era5.csv` |
| El Niño | `pull_oni.py --month` | NOAA CPC text files | `<month>/oni.csv` |
| Deforestation alerts | `fetch_alerta.py --month` | MapBiomas Alerta API (login in env vars) | `<month>/alerta_polygons.geojson` |
| Primary / secondary deforestation | `pull_alerta.py --month` | those alerts + MapBiomas secondary-vegetation map | `<month>/alerta.csv` |
| Forest edge, forest area, population | `pull_yearly.py --year` | MapBiomas LULC Col. 10, LandScan | `yearly_<year>.csv` |
| Alerta by publication date (back-tests) | `pull_alerta_vintages.py` | `mb_alerta` asset, `DTPUBLI` | `alerta_vintages.csv` |
| Mining polygons | `pull_alerta_mining_polygons.py` | `mb_alerta` asset, cause = mining | `alerta_mining_polygons.gpkg` |
| Garimpo cells | `pull_mining_cells.py --years 2002-2023` | MapBiomas Collection 11 mining (export task) | `mining_cells.csv.gz` |
| Mining inputs | `mining_features.py` | the two above | `twokm/mining_features.csv.gz`, `mining_realtime_<year>.csv.gz` |
| Mining in 2 km buffers (checks) | `pull_mining.py --years`, `pull_alerta_mining.py` | Collection 11; `mb_alerta` | `mining_<year>.csv`, `alerta_mining_vintages.csv` |
| Cases + nowcast | `build_cases.R <month>` | SIVEP-Malaria raw files | `<month>/cases.csv` |
| Model data | `build_month.R <target>` | all of the above + history | `<target>/model_data/merged.csv` |

`run_month.sh 2025-03` runs the monthly steps to predict March 2025 from data through February. Mining enters
the models only with `MINING=1` (see [docs/mining_ablation.md](../docs/mining_ablation.md)).

## Before the first monthly run

1. **Logins.** `earthengine authenticate` if Earth Engine asks; for the Alerta API, `MAPBIOMAS_ALERTA_EMAIL` and
   `MAPBIOMAS_ALERTA_PASSWORD` in the shell (never in a file), or `alerta.source: asset` to use the uploaded
   `mb_alerta` asset (current to its upload: alerts published up to 17 March 2026).
2. **`sivep.file`** in `config.yml`.
3. **ONI timing:** `python pipeline/pull_oni.py --compare` shows which month convention `oniMonthly.csv` follows.
   Known, accepted overlap: with the centre-month convention, `ONI_lag1` for month t is the season t-2..t, so it
   includes the month being predicted (for weekly models, the month holding the target week). Every model and the
   2024 hold-out have it, so model comparisons are fair but absolute scores are slightly optimistic; ENSO's effect is
   small. Clean fix if needed: the season centred on t-2 (months t-3..t-1), then refit.
4. **Check against the history:** pull a past month (e.g. 2024-12) and compare with the original exports. The
   model's deforestation is yearly MapBiomas totals spread over months by Alerta (`src/data/0_allocate.R`); in real
   time raw Alerta stands in.
5. **New MapBiomas collections** revise past years: compare before mixing collections.

## Nowcast

Last month's cases, the strongest input, are still being entered when a month is predicted, so `build_cases.R`
scales them up:

1. **Delay** of each past case: days from the first day of its month (`DT_NOTIF`) to its entry (`DT_DIGIT`).
2. **Completeness curve by state** (first two digits of `MUN_INFE`), from the last `training_months` complete months.
3. **Completeness of each recent month:** that curve at the days from the month's start to the snapshot date.
4. **Missing cases** per state and month: 200 draws from NegBin(size = reported + 0.5, prob = completeness).
5. **Shared out to localities** in proportion to reported cases + 0.5 × their 12-month mean. `cases.csv` keeps
   reported, nowcast mean and completeness; `cases_draws.csv.gz` the draws.

It assumes delays look like the recent past and are the same within a state; a joint delay-and-count model with
time-varying delays (e.g. Bastos et al. 2019, Stat Med) would be the upgrade.

**Checked on real SIVEP (2024, Zenodo record 20706957, CC-BY 4.0).** The case definition (positive exams,
`RES_EXAM != 1`; no cure-verification slides, `ID_LVC != 1`; month from `DT_NOTIF`; id `MUN_INFE_LOC_INFE`) matches
98.9% of 2024 locality-months in `locality_case.csv` (total 137,816 vs 141,515, a different extract).

| State | Cases 2024 | Median delay (days) | In by day 10 of next month | One month later |
|---|---|---|---|---|
| AM | 63,857 | 7 | 79% | 93% |
| RR | 30,509 | 30 | 40% | 82% |
| PA | 24,150 | 11 | 78% | 94% |
| RO | 7,642 | 8 | 89% | 97% |
| AC | 5,484 | 3 | 96% | 98% |
| AP | 5,056 | 6 | 91% | 97% |
| MT | 1,093 | 2 | 92% | 98% |
| All | 137,816 | 11 | 72% | 92% |

Uncorrected, last month's count is about 28% short on the 10th (60% in Roraima). One back-test, with cases entered
by 10 October 2024: September 8,025 entered, nowcast 11,354, final 11,394; August 12,365, 13,225, 13,176.

## Still to do

- A forecast-only mode for `cluster/predict_holdout.R` (the target month has no cases to score against).
- Averaging predictions over the nowcast draws instead of using their mean.
