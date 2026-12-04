# Real-time input pipeline

Pulls the monthly model inputs and builds the data for predicting the next month.
Nothing here has been run against the real sources yet: fill in `config.yml` first.

Each pull copies the Earth Engine export the model's data came from (2 km buffers, despite "7km" in the
old file names). Earth Engine project: `ee-justinksheen`.

| Step | Script | Source | Output (in `out_dir/`) |
|---|---|---|---|
| Temperature, rainfall | `pull_era5.py --month` | ERA5-Land **daily** aggregates (Earth Engine): max of daily max, sum of daily rain | `<month>/era5.csv` |
| El Niño | `pull_oni.py --month` | NOAA CPC text files (no login) | `<month>/oni.csv` |
| Deforestation alerts | `fetch_alerta.py --month` | MapBiomas Alerta GraphQL API (your Alerta login, env vars) | `<month>/alerta_polygons.geojson` |
| Primary / secondary deforestation | `pull_alerta.py --month` | those alerts + MapBiomas Col. 10 secondary-vegetation map (Earth Engine) | `<month>/alerta.csv` |
| Forest edge, forest area, population | `pull_yearly.py --year` | MapBiomas LULC Col. 10, LandScan (Earth Engine) | `yearly_<year>.csv` |
| Alerta by publication date (back-tests) | `pull_alerta_vintages.py` | mb_alerta asset, DTPUBLI | `alerta_vintages.csv` |
| Mining (not in model yet) | `pull_mining.py --years 2002-2024` (all years in one pass) | MapBiomas mining | `mining_<year>.csv` |
| Cases + nowcast | `build_cases.R <month>` | SIVEP-Malaria raw files | `<month>/cases.csv` |
| Model data | `build_month.R <target>` | all of the above + history | `<target>/model_data/merged.csv` |

`run_month.sh 2025-03` runs the monthly steps to predict March 2025 from data through February.

## Before the first run

1. **Earth Engine login.** `earthengine authenticate` (the stored credentials have expired).
2. **MapBiomas Alerta login.** Set `MAPBIOMAS_ALERTA_EMAIL` and `MAPBIOMAS_ALERTA_PASSWORD` in the shell (not in
   any file). Or set `alerta.source: asset` to use the uploaded `mb_alerta` asset (only as current as its upload).
3. **Still to fill in:** `sivep.file`, and the mining asset.
4. **ONI timing.** `python pipeline/pull_oni.py --compare` shows which month convention `oniMonthly.csv` follows.
5. **Check against the history.** Pull a past month (e.g. 2024-12) and compare with the original exports.
   The model's deforestation is yearly MapBiomas totals spread over months by Alerta (src/data/0_allocate.R);
   in real time the yearly total isn't out yet, so raw Alerta stands in: compare the two on past months.
6. **New MapBiomas collection.** Collection 10 ends in 2024. A later year comes with a new collection that also
   revises past years: compare before mixing.

## Nowcast

When a month is predicted, last month's cases (the model's strongest input) are still being entered,
so `build_cases.R` scales them up. Method:

1. **Delay.** For each past case: days from the first day of its month (`DT_NOTIF`) to the day it was
   entered (`DT_DIGIT`).
2. **Completeness curve, by state** (state = first two digits of `MUN_INFE`): from the last
   `training_months` months that are complete (older than `max_delay_months`), the share of a month's
   cases entered within *x* days of the month's start.
3. **Completeness of each recent month** = that curve at *x* = days from the month's start to the
   snapshot date (`--asof`, default the latest entry date).
4. **Missing cases**, per state and month: 200 draws from NegBin(size = reported + 0.5, prob = completeness)
   (the unreported count when each case is in with that probability).
5. **Shared out to localities** in proportion to reported cases + 0.5 x their monthly mean over the
   previous 12 months. `cases.csv` keeps reported, nowcast mean and completeness; `cases_draws.csv.gz`
   keeps the draws.

Assumes delays look like the recent past and are the same within a state. The upgrade is a joint
delay-and-count model with time-varying delays (e.g. INLA, Bastos et al. 2019, Stat Med).

### Checked on real SIVEP (2024, Zenodo record 20706957, CC-BY 4.0)

**Case definition.** Positive exams (`RES_EXAM != 1`), no cure-verification slides (`ID_LVC != 1`), month
from `DT_NOTIF`, id `MUN_INFE_LOC_INFE`: matches 98.9% of 2024 locality-months in `locality_case.csv`
exactly; total 137,816 vs 141,515 (2.6% lower, a different extract). `DT_EXAME` matches 96.7%, `DT_SINTO` 60%.

**Reporting delay, 2024** (notification to entry; share of a month in by day 10 of the next month):

| State | Cases | Median delay (days) | In by day 10 of next month | In one month later |
|---|---|---|---|---|
| AM | 63,857 | 7 | 79% | 93% |
| RR | 30,509 | 30 | 40% | 82% |
| PA | 24,150 | 11 | 78% | 94% |
| RO | 7,642 | 8 | 89% | 97% |
| AC | 5,484 | 3 | 96% | 98% |
| AP | 5,056 | 6 | 91% | 97% |
| MT | 1,093 | 2 | 92% | 98% |
| All | 137,816 | 11 | 72% | 92% |

Uncorrected, last month's count is ~28% short on day 10, and ~60% short in Roraima, which would pull
Roraima's localities down the ranking.

**Back-test, one snapshot.** Only cases entered by 2024-10-10, delays learnt from the complete months
available in the 2024 file:

| Month | Entered by Oct 10 | Nowcast | Final |
|---|---|---|---|
| Sep 2024 | 8,025 | 11,354 | 11,394 |
| Aug 2024 | 12,365 | 13,225 | 13,176 |

One date and few training months: repeat over every month with all years before relying on it.
(The earlier synthetic test, with a known delay, only checked the code.)

## Still to do

- `cluster/predict_holdout.R` scores against observed cases; the target month has none, so prediction
  needs a forecast-only mode (skip scoring) before it can run on `model_data/merged.csv`.
- Averaging predictions over the nowcast draws (`cases_draws.csv.gz`) instead of using the mean.
- Mining enters `merged.csv` as `mining_prop` but is not in the model formula.

Outputs contain case counts: `out_dir` is outside the repo.
