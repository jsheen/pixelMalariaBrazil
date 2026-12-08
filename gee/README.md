# Earth Engine Code Editor scripts

The scripts behind the exports in `data/predict_twokm/`. Paste one into the Code Editor, set up the imports below,
run it, then start the export tasks from the **Tasks** tab. Every buffer is 2 km (`bufferRadius = 2000`), even
where a comment, task name or file name still says "7 km".

## Imports

The scripts expect these variables as Code Editor imports (Assets → import, then rename the import):

| Variable | Asset | Used by |
|---|---|---|
| `table` | `projects/ee-justinksheen/assets/locs_sf` (locality points, `unique_id`) | every script |
| `alerts` | `projects/ee-justinksheen/assets/mb_alerta` (MapBiomas Alerta polygons, `DATADETEC`, `DTPUBLI`, `VPRESSAO`) | `alerta_primsec_*.js` |
| `federalRoads` | `projects/ee-justinksheen/assets/rodovia_federal` | `roads_length.js` (step 1 only) |
| `stateRoads` | `projects/ee-justinksheen/assets/rodovia_estadual` | `roads_length.js` (step 1 only) |
| `otherRoads` | `projects/ee-justinksheen/assets/outros_trechos` | `roads_length.js` (step 1 only) |

`roads_length.js` step 2 reads `projects/ee-justinksheen/assets/roads_tagged` (step 1's output) and
`projects/ee-justinksheen/assets/roads_all_utf8` by path.

## Scripts

`monthly/` holds the scripts the monthly model data was built with, as they were run. `weekly/` holds weekly
versions of the two that change with time; the yearly and fixed layers are reused as they are.

| Script | Export (Drive folder → file) | Read by |
|---|---|---|
| `monthly/climate_era5_monthly.js` | `predict_climate/Climate_ERA5_Monthly_7km_<year>.csv` | `src/data/1_merge.R` |
| `monthly/alerta_primsec_monthly.js` | `predict_defo_deter/Monthly_Alerta_PrimSec_7km_batch_<b>.csv` | `src/data/0_allocate.R` |
| `monthly/defo_mapbiomas_yearly.js` | `predict_defo_mb/Buffer7km_Standing_and_Defo_2002_2024_batch_<b>.csv` | `src/data/0_allocate.R`, `src/data/weekly/0_allocate.R` |
| `monthly/forest_edge_yearly.js` | `predict_edge/Forest_Edge_7km_2002_2024_B<b>.csv` | both `1_merge.R` |
| `monthly/forest_area_yearly.js` | `predict_forest/MapBiomas_Forest_7km_2003_2024_B<b>.csv` | both `1_merge.R` |
| `monthly/population_landscan_yearly.js` | `predict_pop/Buffer7km_LandScan_2002_2024_B<b>.csv` | both `1_merge.R` |
| `monthly/roads_length.js` | `predict_roads/Road_Length_7km_B<b>.csv` | both `1_merge.R` |
| `weekly/climate_era5_weekly.js` | `predict_climate_weekly/Climate_ERA5_Weekly_2km_<year>.csv` (2003–2024) | `src/data/weekly/1_merge.R` |
| `weekly/alerta_primsec_weekly.js` | `predict_defo_alerta_weekly/Weekly_Alerta_PrimSec_2km_batch_<b>.csv` | `src/data/weekly/0_allocate.R` |

Put the weekly exports in `data/predict_twokm/` under the folder names above. The weekly scripts use Brazilian
epidemiological weeks (Sunday to Saturday; week 1 holds 4 January; some years have 53 weeks), with columns
`year` (epi year) and `week`. The Python pulls in `pipeline/weekly/` (`pull_era5.py --year`,
`pull_alerta_vintages.py`) compute the same tables without Drive, if you prefer them.
