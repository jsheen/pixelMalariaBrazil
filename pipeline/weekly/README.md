# Weekly build (history + real time)

A weekly copy of the monthly data build, by Brazilian epidemiological week (semana epidemiológica: Sunday to
Saturday; week 1 holds 4 January; 52 or 53 weeks a year; written `YYYY-Www`, e.g. `2025-W07`). Nothing in the
monthly build is changed: the weekly scripts live in `pipeline/weekly/`, `src/data/weekly/` and `gee/weekly/`, read
`pipeline/weekly/config.yml`, and write to `~/pixelMalariaBrazil_secrets/twokm_weekly/` and `.../realtime_weekly/`.
The weekly models, plots
and page also sit beside the monthly ones: see "Weekly models" in the [main README](../../README.md#weekly-models).

**Status (December 2026):** the history build (2004–2024) has been run and the weekly models are fitted to it. Real-time inputs
have been rebuilt for every week of 2024, to test the models with what was known at the time (`app/weekly/prepare_realtime_weekly.R`,
`app/neighbours/prepare_realtime_weekly_zinb2_nb.R`, `dl/weekly/predict_realtime_weekly.py`). The live update for a new week
(`run_week.sh`, below) has no saved output yet.

## History (weekly `merged.csv`)

| Step | Script | Writes |
|---|---|---|
| Weekly climate, 2003–2024 | `gee/weekly/climate_era5_weekly.js` (Code Editor) or `pipeline/weekly/pull_era5.py --year Y` | `data/predict_twokm/predict_climate_weekly/` / `twokm_weekly/gee/era5_<Y>.csv` |
| Weekly Alerta, 2019–2024 | `gee/weekly/alerta_primsec_weekly.js` or `pipeline/weekly/pull_alerta_vintages.py` | `data/predict_twokm/predict_defo_alerta_weekly/` / `twokm_weekly/gee/alerta_vintages_weekly.csv` |
| Cases | `src/data/weekly/0_cases.R` (raw SIVEP, `sivep.file`) | `twokm_weekly/locality_case_weekly.csv` |
| Deforestation | `src/data/weekly/0_allocate.R` | `twokm_weekly/locality_weekly_allocated.csv` |
| Merge | `src/data/weekly/1_merge.R` | `twokm_weekly/merged.csv.gz` |

Yearly and fixed layers (MapBiomas deforestation totals, forest, edge, population, roads) reuse the existing
exports. Optional: `pull_alerta_mining.py` and `mining_features.py` give the weekly mining inputs
(`mining_features.csv.gz`, 52-week windows).

Differences from the monthly `merged.csv`: `temp_c_weekly_max`, `precip_mm_weekly_total`, entering two weeks back
(`_lag2`, as ERA5-Land reaches Earth Engine ~5 days late); deforestation lag1 = previous week;
52-week deforestation windows (`deforestation_change_52wk_period_*`); no case-mix columns (the raw SIVEP files
don't carry the processed fields of `d_1.csv`); starts in 2004 (the raw SIVEP release, Zenodo 20706957, starts
there). Yearly MapBiomas totals are spread over the epi weeks of the same-numbered epi year (up to 3 days off at
each end); week 53 uses week 52's seasonal profile; the January 2020 Alerta backlog (epi weeks 1–5 of 2020) is
spread over 2020 as in the monthly build. Each week takes the ONI_lag1 of the month holding its Wednesday.
16.7 million rows (15k localities × ~1,100 weeks): 4.3 times the monthly file.

## Real time

`run_week.sh 2025-W08` predicts epi week 8 from data through week 7 (climate through week 6): `pull_era5.py --week`, `pull_oni.py --month`,
`fetch_alerta.py --week`, `pull_alerta.py --week`, `build_cases.R`, `build_week.R`. Alerta counts as known from
the first plan day (the week's Sunday + `weekly.plan_offset_days`, default Monday) on or after its publication.

Nowcast as in the monthly version, by week: delay = days from the week's Sunday to entry; completeness by state
from the last 156 complete weeks; a week is complete after 26 weeks.
