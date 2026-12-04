# Mining ablation: does mining exposure improve the forecasts?

Mining, above all garimpo (artisanal gold mining), is a known driver of malaria in the Amazon: pits fill with water
and become breeding sites for *Anopheles darlingi*, and miners infected at the garimpo travel to villages, towns and
health posts. The models so far see mining only indirectly, through deforestation and case history. This ablation
adds mining exposure to both models and asks whether it improves the 2024 forecasts.

## Design

Four model runs, all fitted to 2003–2023 and evaluated on the 2024 hold-out:

| | Without mining | With mining |
|---|---|---|
| **INLA** (hurdle negative binomial, case lags) | existing run (`results/holdout_2km/train2023/caselags`) | new: `MINING=1` |
| **Transformer** | existing run (`results/dl/train2023`) | new: `MINING=1` (`results/dl/train2023_mining`) |

Everything except the mining inputs is identical between each pair (data, other covariates, settings, transformer
seed), so the with/without difference is the effect of mining alone. Only the two with-mining runs are new.

## Data

| Source | What it records | Coverage |
|---|---|---|
| **MapBiomas Collection 11 mining** (annual map, 30 m) | Where mining is each year, garimpo vs industrial. **Type** of mining, not its legal status: garimpo can be legal (with a permit) or illegal | 1985–2025; used 2002–2023 |
| **MapBiomas Alerta** (polygons of new clearings) | Each clearing's cause, assigned by analysts (`VPRESSAO`): **illegal mining** vs legal mining, plus detection and publication dates. **Legal status**, not the type of mining | From January 2019 |

Used: garimpo from the annual map (legal or illegal), and Alerta clearings classified as illegal mining (8,117
polygons, 2019–2024). Legal-mining alerts (mostly industrial, 453 in the Legal Amazon) are left out.

Garimpo in the annual map grew from 1,702 km² (2002) to 3,884 km² (2023), fastest from 2019.

## Why distance weighting, not the 2 km buffer

The other covariates are measured within each locality's 2 km buffer. For mining that would miss almost all of it:
only 7% of illegal-mining clearings touch any locality's 2 km buffer, and the median clearing is 17 km from the
nearest locality (5 km in Roraima, 17 km in Pará, where 80% of the clearings are). The 2 km buffer matches the
mosquito pathway (most *An. darlingi* stay within 1–2 km); the human pathway reaches tens of kilometres.

So each input is a **distance-weighted area**: every piece of mining counts with weight 0.5^(d / s), where d is
its distance from the locality's point and s the half-weight distance; nothing beyond 50 km counts. Each input is
log(1 + hectares). How the pieces are made from the two sources is described below.

With s = 10 km, 79% of illegal-mining clearing area enters at least one locality's input (against 10% within 2 km),
at an average weight of 0.41 at its nearest locality. The rest lies more than 50 km from any registered locality,
mostly remote garimpo in Pará and Amazonas.

**Illegal-mining clearing area captured by the 10 km input**, by state (Alerta, 2019–2024; weight at the nearest
locality):

| State | Area | Enters any input (≤ 50 km) | Weight ≥ ½ (≤ 10 km) | ¼–½ (10–20 km) | < ¼ (20–50 km) | 0 (> 50 km) | Mean weight |
|---|---|---|---|---|---|---|---|
| **All** | 44,048 ha | **79%** | 42% | 21% | 15% | 21% | **0.41** |
| Pará | 35,271 ha | 78% | 43% | 21% | 14% | 22% | 0.41 |
| Mato Grosso | 3,212 ha | 78% | 34% | 33% | 11% | 22% | 0.40 |
| Amazonas | 2,590 ha | 72% | 27% | 7% | 37% | 28% | 0.27 |
| Roraima | 1,703 ha | 100% | 64% | 26% | 10% | 0% | 0.62 |
| Amapá | 514 ha | 100% | 97% | 1% | 1% | 0% | 0.82 |
| Rondônia | 373 ha | 100% | 45% | 20% | 35% | 0% | 0.46 |
| Acre | 302 ha | 87% | 17% | 29% | 42% | 13% | 0.28 |

Mining more than 50 km from any registered locality enters no input; cases from there reach the data only if they
are recorded at a registered locality. The transformer's 25 km scale has the same cut-off but weights distant
mining more (a piece 40 km away counts at a third, rather than 1/16).

## How the features are built

Distance weighting needs to know where all the mining is, not only what falls inside each buffer, so both sources
are first turned into small pieces with a location and an area. The two sources come in different forms (a 30 m
raster and polygons), so each gets its own step.

### 1. Annual garimpo map: 30 m pixels into 300 m cells

`pipeline/pull_mining_cells.py`, in Earth Engine.

- The MapBiomas Collection 11 mining layer labels each 30 m pixel each year with a code ABCC: A = 1 garimpo,
  2 industrial; B = 1 exposed soil, 2 revegetated; CC = substance. Garimpo is every pixel with A = 1, exposed or
  revegetated.
- For each year 2002–2023, the 30 m pixels are grouped into **300 m cells** (a 10 × 10 block). Each cell's garimpo
  area is **the share of its 30 m pixels that are garimpo × the cell's area**. (Summing the pixel areas directly
  in the aggregation undercounted by about 100×; the share method was checked against a direct 30 m sum on a test
  area around Itaituba and Jacareacanga: 676.5 km² against 676.9 km².)
- Only cells with garimpo in at least one year are kept: **143,604 cells**. All 22 years are computed in one pass
  (one band per year) and saved by an Earth Engine export task, because the computation is too long for an
  interactive request. The export is kept as the asset `mining_cells_2002_2023` in the Earth Engine project, and
  downloaded as `mining_cells.csv.gz` (year, longitude, latitude, garimpo m²).
- Each cell is then treated as a point at its centre carrying its garimpo area. A cell's centre is within about
  210 m of any garimpo inside it.

### 2. Alerta clearings: polygons into 100 m points

`pipeline/mining_features.py`, on the polygons downloaded once into `alerta_mining_polygons.gpkg` (each with its
detection date, publication date, cause and area).

- The 8,117 polygons labelled illegal mining (2019–2024) are projected to metres (EPSG:5880).
- A square grid of points **100 m apart** is laid over each polygon, and the points that fall inside it are kept.
  Each point stands for the 100 m × 100 m square around it (about 1 ha) and carries **an equal share of the
  polygon's true area**, so each clearing's total area is exact. A polygon too small to contain a grid point
  becomes a single point at its centre carrying its whole area. Result: **47,826 points**.
- This is not a raster, but it is equivalent to rasterising the polygons at 100 m: each part of a large clearing
  gets its own position, so a clearing that runs from 5 to 15 km from a locality counts mostly by its near end. A
  point is within about 70 m of any part of its square.
- Overlapping polygons would count the shared area twice; the overlap is 0.03% of the area, so this is ignored.
- Each point keeps its polygon's **detection month** and its **first plan month**: the first month whose 10th
  falls on or after the publication date.

### 3. Weighting around each locality

`pipeline/mining_features.py`.

- Each locality is its registered point (EPSG:5880). For each locality, every cell (step 1) and point (step 2)
  within 50 km is found (k-d tree), and its area is multiplied by 0.5^(d / s), for s = 2, 5, 10 and 25 km. The
  weighted areas are summed and stored as log(1 + hectares).
- **Annual map input for year Y:** the cells of the year Y − 1 map, the same value in all 12 months of Y.
- **Alerta input for month t:** the points detected in months t − 12 to t − 1, from 2020 on (0 before).
- **Real-time Alerta input for a plan on the 10th of month t:** additionally only the points whose first plan month
  is t or earlier, computed for each of the 24 months the transformer reads (t − 24 to t − 1).
- Outputs: `twokm/mining_features.csv.gz` (hold-out and training inputs, 4.0 million locality-months) and
  `mining_realtime_2024.csv.gz` (real-time Alerta inputs). The whole step takes about 2 minutes.

## The new variables

All per locality-month, from `pipeline/mining_features.py`.

**INLA: two terms**, standardized like the other covariates, each giving one rate ratio:

| Variable | What it is | Timing |
|---|---|---|
| `mine_map_w10` | Garimpo area, half weight at 10 km | The previous year's annual map (constant within a year) |
| `mine_alerta_w10` | Illegal-mining clearing area, half weight at 10 km | Detected in the past 12 months (t−12 to t−1) |

The 10 km half-weight distance was fixed in advance, from where mining lies relative to localities (between
Roraima's typical 5 km and Pará's 17 km), not from malaria outcomes. INLA gets a single scale per source to keep the
model small and its coefficients interpretable.

**Transformer: nine inputs**, for each of the 24 months it reads:

| Variables | What they are |
|---|---|
| `mine_map_w2`, `mine_map_w5`, `mine_map_w10`, `mine_map_w25` | Garimpo area at half-weight distances of 2, 5, 10 and 25 km |
| `mine_alerta_w2`, `mine_alerta_w5`, `mine_alerta_w10`, `mine_alerta_w25` | Illegal-mining clearing area at the same four scales |
| `alerta_known` | 1 from 2020, when the 12-month Alerta window is complete |

The transformer learns how to combine the scales, rather than using one fixed distance. The several smooth scales
avoid the arbitrary edges of distance rings (a clearing at 4.9 km and one at 5.1 km count almost the same). Its
inputs include INLA's two.

**Before 2020**, when there is no full 12-month Alerta window (Alerta starts in January 2019), the Alerta inputs
are 0. INLA's year effects absorb the difference; the transformer has `alerta_known`. The transformer's general
missing-data flag is unchanged (it marks 4.9% of months with or without mining), so it does not become a time
marker.

## Timing: what is known when

| | Hold-out runs (fit and 2024 evaluation) | Real-time plans (10th of each month, 2024) |
|---|---|---|
| Annual garimpo map | The previous year's map, treated as available from January | Same |
| Alerta illegal mining | By detection month, like the existing deforestation inputs | Only clearings **published** by the 10th (median lag about 4 months) |

In real time, the 12-month Alerta input averages 84% of its hold-out value (1.20 vs 1.43 ha at 10 km). The
real-time plans use the hold-out fits with their inputs swapped for what was known, as for deforestation; the same
caveat about training on complete data applies ([known_at_the_time.md](known_at_the_time.md), mismatch 1).

## How the runs are compared

- **Targeting:** the share of the year's cases reached by visiting the top 1%, 5% and 10% of localities each month,
  with vs without mining, as a paired difference with a municipality cluster bootstrap (as in the Compare tab).
  Separately for the hold-out and the real-time plans.
- **Where it should matter most:** the same scores restricted to localities near mining and to Pará and Roraima.
- **Effects:** INLA's two rate ratios (risk per 1 SD more mining nearby); the transformer's effect of each mining
  input on the Effects tab, which also shows which distances matter to it.
- **On the page:** a "Mining in the models" toggle switching both models' predictions between the runs without and
  with mining, alongside the mining alert circles.

A null result is informative too: it would mean case history already captures the mining signal at a one-month
horizon.

## Running it

```bash
# data (Earth Engine), once
python pipeline/pull_alerta_mining.py --from 2019-01 --to 2024-12   # Alerta illegal/legal mining, 2 km buffers (check)
python pipeline/pull_mining.py --years 2002-2024                     # annual mining within 2 km buffers (check)
python pipeline/pull_mining_cells.py --years 2002-2023               # annual garimpo cells, 300 m (for the weights)
# the Alerta mining polygons: alerta_mining_polygons.gpkg in the pipeline's out_dir
# inputs
python pipeline/mining_features.py                                   # -> twokm/mining_features.csv.gz, realtime file
# cluster
MINING=1 CASE_LAGS=1 TRAIN_END_YEAR=2023 sbatch cluster/run_locality.sh All   # INLA with mining
MINING=1 sbatch dl/run_dl.sh                                                  # transformer with mining
```

## Results

To be filled in when the two runs are back.

## Limitations

- **Straight-line distance** ignores rivers, along which miners and supplies travel.
- **One INLA scale** (10 km) mixes the short-range mosquito pathway and the longer-range human one; it was not
  tuned, and other scales (e.g. 5 and 25 km) were not tested for INLA.
- **Alerta's legal/illegal label** is an analyst's judgement; some garimpo may be filed under other causes.
- **Collection 11 revises past years** with later imagery, and annual maps are assumed available from January.
- **Remote garimpo** more than 50 km from any registered locality enters no input; its cases reach the data only if
  recorded at a registered locality.
- **The 2023 Yanomami emergency response** (removal of miners, more testing) falls inside the training data and may
  affect what the models learn about mining in Roraima.
