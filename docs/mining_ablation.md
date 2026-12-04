# Mining ablation: does mining exposure improve the forecasts?

Mining, above all garimpo (artisanal gold mining), drives malaria in the Amazon: pits fill with water and become
breeding sites for *Anopheles darlingi*, and miners infected at the garimpo travel to villages, towns and health
posts. The models so far see mining only through deforestation and case history. This ablation adds mining
exposure to both models and asks whether it improves the 2024 forecasts.

## Design

Four runs, fitted to 2003–2023 and evaluated on the 2024 hold-out. Within each pair, everything but the mining
inputs is identical (data, other covariates, settings, transformer seed), so the difference is mining alone.

| | Without mining (existing) | With mining (new, `MINING=1`) |
|---|---|---|
| **INLA** (hurdle negative binomial, case lags) | `locality_models_2km_train2023/caselags` | `…/caselags/mining` |
| **Transformer** | `results/dl/train2023` | `results/dl/train2023_mining` |

## Data

| Source | What it records | Used |
|---|---|---|
| **MapBiomas Collection 11 mining** (annual, 30 m pixels) | Where mining is each year, garimpo vs industrial: the **type** of mining, not its legal status (garimpo can be legal, with a permit, or illegal) | Garimpo, 2002–2023 |
| **MapBiomas Alerta** (polygons of new clearings) | Each clearing's cause as judged by analysts (`VPRESSAO`): **illegal** vs legal mining, the **legal status**, not the type; detection and publication dates | 8,117 illegal-mining clearings, 2019–2024 (legal mining, mostly industrial, left out) |

Garimpo in the annual map grew from 1,702 km² (2002) to 3,884 km² (2023), fastest from 2019.

**How the labels relate.** They are separate dimensions, not one hierarchy:

| | Labels | Set by | Used for |
|---|---|---|---|
| Alerta: what was cleared | primary forest, secondary forest, other (already-cleared land) | us, per pixel, from MapBiomas's vegetation map of the year before detection | deforestation inputs (primary, secondary) |
| Alerta: why it was cleared (`VPRESSAO`) | illegal mining, legal mining, agriculture, … | MapBiomas analysts, per alert | mining input: illegal mining only |
| Annual mining map: type of mining | garimpo or industrial; exposed or revegetated | MapBiomas classification, per 30 m pixel | mining input: garimpo, exposed or revegetated |

So an illegal-mining clearing can be primary or secondary forest, and it counts in both the deforestation and the
mining inputs. Garimpo (artisanal mining) can be legal or illegal; Alerta's illegal-mining label is about legal
status, not the type of mining.

**The two mining inputs use different labels**, so they measure overlapping but different things:

| | Annual map (`mine_map_*`) | Alerta (`mine_alerta_*`) |
|---|---|---|
| Label used | Garimpo (type of mining), legal or illegal | Illegal mining (legal status), any type |
| Left out | Industrial mining | Legal mining: 830 alerts, 10,722 ha in Brazil (453 alerts in the Legal Amazon) |
| What it measures | Established mining: all garimpo in the previous year's map (2,523 km² in 2019, 3,884 km² in 2023) | New clearings: 8,117 illegal-mining alerts, 45,685 ha, 2019–2024 |
| Timing | The previous year's map, the same all year | Detected in the past 12 months; in real time, only those published by the 10th |

They mostly agree: 83% of the illegal-mining clearing area detected in 2019–2023 (34,000 of 40,900 ha) lies in a
300 m cell that the annual map classifies as garimpo in the year of detection or the next. The rest is illegal
mining the map doesn't call garimpo (industrial-type sites, or clearings too small or recent for the map). In the
other direction, the map's garimpo includes legal garimpo and sites with no new clearing, which the Alerta input
doesn't see. Both inputs are the same in hindsight and in real time except for what counts as known.

How the mining splits. The two labels come from different sources, so "revegetated" and "illegal" can't be
crossed: legal status is in Alerta, exposed vs revegetated in the annual map.

| Alerta clearings, Brazil, 2019–2024 | Alerts | Share | Area (ha) | Share |
|---|---|---|---|---|
| Illegal mining (in the input) | 8,117 | 91% | 45,685 | 81% |
| Legal mining (left out) | 830 | 9% | 10,722 | 19% |

| 2023 map, within the localities' 2 km buffers | Area (ha) | Share of all mining | Localities |
|---|---|---|---|
| Garimpo, exposed (in the input) | 50,639 | 63% | 549 |
| Garimpo, revegetated (in the input) | 8,206 | 10% | |
| Industrial (left out) | 21,616 | 27% | 94 |

Revegetated garimpo is 14% of the garimpo area but almost never stands alone: 550 localities have garimpo within
2 km, 549 of them exposed garimpo. (The buffer totals come from pipeline/pull_mining.py, `mining_2023.csv`; the
input itself is distance-weighted, see below.)

Garimpo doesn't fade from the map. A pixel leaves the mining class only when MapBiomas reclassifies it (forest,
pasture, ...), and in the 2 km buffers that never empties one: of the 554 localities with garimpo in any year
2002–2024, none is at zero by 2024. Garimpo area only grows (32,700 ha in 2002, 54,800 ha in 2022) and the
revegetated share creeps from 9% to about 14%: revegetated is regrowth on mined ground, not recovery. (Buffer
totals only: single pixels could leave while others enter.) So the map input is closer to **"ever mined nearby"**
than to "mined now"; current activity is what the Alerta input (new clearings, past 12 months) tracks, which is why
the model has both.

## Why distance weighting, not the 2 km buffer

The other covariates use each locality's 2 km buffer, which matches the mosquito pathway (*An. darlingi* mostly
stays within 1–2 km). For mining that misses the human pathway and almost all the mining: only 7% of illegal-mining
clearings touch any locality's 2 km buffer, and the median clearing is 17 km from the nearest locality (5 km in
Roraima, 17 km in Pará, which has 80% of the clearings).

So each input is a **distance-weighted area**: each piece of mining counts with weight 0.5^(d / s), where d is its
distance from the locality's point and s the half-weight distance, up to 50 km; the input is log(1 + hectares).

**Illegal-mining clearing area captured at s = 10 km**, by state (2019–2024; weight at the nearest locality):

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

Against 10% of the area within 2 km. The fifth beyond 50 km of any registered locality (mostly remote garimpo in
Pará and Amazonas) enters no input; its cases reach the data only if recorded at a registered locality.

## How the features are built

Distance weighting needs to know where all the mining is, so each source is first turned into small pieces with a
location and an area.

### 1. Annual garimpo map: 30 m pixels into 300 m cells

`pipeline/pull_mining_cells.py`, in Earth Engine.

- Collection 11 codes each 30 m pixel each year as ABCC: A = 1 garimpo, 2 industrial; B = 1 exposed soil,
  2 revegetated; CC = substance. Garimpo is every pixel with A = 1, exposed or revegetated. **Revegetated garimpo is
  in the input; industrial mining (A = 2) is not.** The Alerta input likewise counts illegal clearings only. The
  private page's map rings follow the same split (app/prepare_mining_data.py): brown = garimpo, exposed or
  revegetated, within 2 km on the previous year's map; dotted green = illegal Alerta clearings, past 12 months.
- For each year 2002–2023, pixels are grouped into **300 m cells** (10 × 10 blocks). A cell's garimpo area is **the
  share of its pixels that are garimpo × the cell's area**. (Summing pixel areas in the aggregation undercounted by
  about 100×; the share method matched a direct 30 m sum around Itaituba and Jacareacanga: 676.5 against 676.9 km².)
- Cells with garimpo in any year are kept: **143,604**. All years are computed in one pass and saved by an Earth
  Engine export task (too long for an interactive request), kept as the asset `mining_cells_2002_2023` and
  downloaded as `mining_cells.csv.gz` (year, longitude, latitude, garimpo m²).
- Each cell counts as a point at its centre, within about 210 m of any garimpo in it.

### 2. Alerta clearings: polygons into 100 m points

`pipeline/pull_alerta_mining_polygons.py` downloads the mining polygons once (`alerta_mining_polygons.gpkg`);
`pipeline/mining_features.py` splits them.

- The illegal-mining polygons are projected to metres (EPSG:5880), and a square grid of points **100 m apart** is
  laid over each; the points inside are kept. Each stands for its 100 m × 100 m square (about 1 ha) and carries
  **an equal share of the polygon's true area**, so each clearing's total is exact. A polygon too small to hold a
  grid point becomes one point at its centre. Result: **47,826 points**, each within about 70 m of its square.
- This is equivalent to rasterising at 100 m: a clearing running from 5 to 15 km from a locality counts mostly by
  its near end. Overlapping polygons would count twice, but overlap is 0.03% of the area.
- Each point keeps its polygon's **detection month** and **first plan month** (the first month whose 10th falls on
  or after publication).

### 3. Weighting around each locality

`pipeline/mining_features.py`, about 2 minutes.

- For each locality's registered point, every cell and point within 50 km is found (k-d tree), weighted by
  0.5^(d / s) for s = 2, 5, 10 and 25 km, summed, and stored as log(1 + hectares).
- **Annual map, year Y:** the Y − 1 map, the same in all 12 months.
- **Alerta, month t:** points detected in t − 12 to t − 1, from 2020 (0 before: Alerta starts in January 2019, so
  2020 is the first full 12-month window).
- **Real-time Alerta, plan on the 10th of month t:** also only points whose first plan month is t or earlier, for
  each of the 25 months the transformer reads (t − 24 to t).
- Outputs: `twokm/mining_features.csv.gz` (4.0 million locality-months) and `mining_realtime_2024.csv.gz`.

## The new variables

**INLA: two terms**, standardized like the other covariates, one rate ratio each:

| Variable | What it is | Timing |
|---|---|---|
| `mine_map_w10` | Garimpo area, half weight at 10 km | Previous year's map (constant within a year) |
| `mine_alerta_w10` | Illegal-mining clearing area, half weight at 10 km | Detected in the past 12 months |

The 10 km scale was fixed in advance from where mining lies relative to localities (between Roraima's 5 km and
Pará's 17 km), not from malaria outcomes; one scale per source keeps INLA small and interpretable.

**Transformer: nine inputs** for each of the 24 months it reads: `mine_map_w2`, `_w5`, `_w10`, `_w25`;
`mine_alerta_w2`, `_w5`, `_w10`, `_w25`; and `alerta_known` (1 from 2020). It learns how to combine the scales,
which, unlike distance rings, have no hard edges. Its inputs include INLA's two.

**Before 2020** the Alerta inputs are 0: INLA's year effects absorb this, and the transformer has `alerta_known`.
Its general missing-data flag is unchanged (4.9% of months, with or without mining), so it does not turn into a
time marker.

## Timing

| | Hold-out runs (fit and 2024 evaluation) | Real-time plans (10th of each 2024 month) |
|---|---|---|
| Annual garimpo map | Previous year's map, treated as available from January | Same |
| Alerta illegal mining | By detection month, like the deforestation inputs | Only clearings published by the 10th |

In real time the 12-month Alerta input averages 84% of its hold-out value (1.20 vs 1.43 ha at 10 km); see
[known_at_the_time.md](known_at_the_time.md) for the publication lag and what it means for training.

## How the runs are compared

- **Targeting:** share of the year's cases reached by visiting the top 1%, 5% and 10% of localities each month,
  with vs without mining, as a paired difference with a municipality cluster bootstrap (as in the Compare tab), for
  the hold-out and the real-time plans; also for localities near mining and for Pará and Roraima.
- **Effects:** INLA's two rate ratios, and the transformer's mining inputs on the Effects tab (which distances
  matter).
- **On the page:** a "Mining in the models" switch shows either pair: without mining (mining clearings shown on the
  map only) or with mining. The public page shows only the pair with mining, and no mining clearings.

A null result would mean case history already captures the mining signal at a one-month horizon.

## Running it

```bash
# data (Earth Engine), once
python pipeline/pull_alerta_mining_polygons.py          # Alerta mining polygons -> alerta_mining_polygons.gpkg
python pipeline/pull_mining_cells.py --years 2002-2023  # garimpo on 300 m cells -> mining_cells.csv.gz
python pipeline/mining_features.py                      # -> twokm/mining_features.csv.gz, mining_realtime_2024.csv.gz
# optional checks: mining within the 2 km buffers
python pipeline/pull_alerta_mining.py --from 2019-01 --to 2024-12
python pipeline/pull_mining.py --years 2002-2024

# FASRC, from ~/pixelMalariaBrazil (the cluster/ scripts sit at its top level), with mining_features.csv.gz in
# ~/pixelMalariaBrazil_secrets/twokm/ and the case-lag fit's All_theta_mode.rds copied into caselags/mining/
O=$HOME/pixelMalariaBrazil/results/locality_models_2km_train2023
sbatch --mem=96G -c 32 -t 0-12:00:00 --export=ALL,MINING=1,CASE_LAGS=1,TRAIN_END_YEAR=2023,START_FROM=All,TOLERANCE=0.005,DATA_DIR=$HOME/pixelMalariaBrazil_secrets/twokm,OUT_DIR=$O run_locality.sh All
#   then predict_holdout.R with TEST_YEAR=2024, OUT_DIR=$O/caselags/mining
MINING=1 sbatch dl/run_dl.sh

# locally: pull, rebuild the page (both pairs), compare
app/pull_from_cluster.sh
python dl/compare_mining.py && python dl/compare_mining.py --realtime
```

## Results

2024 hold-out; 190 municipalities resampled 2,000 times (`dl/compare_mining.py`, `results/dl/mining_ablation_2024.csv`
and `..._realtime_2024.csv`). **Differences are with minus without mining, in percentage points of the year's
cases reached, with 95% intervals.**

**Overall, mining adds little.** Visiting the top 5% each month:

| | Without mining | With mining | Difference |
|---|---|---|---|
| INLA, hindsight | 73.5% | 73.6% | +0.1 [−0.1, +0.4] |
| Transformer, hindsight | 74.7% | 75.0% | +0.3 [−0.1, +0.7] |
| INLA, planned on the 10th | 70.9% | 71.0% | +0.1 [−0.1, +0.3] |
| Transformer, planned on the 10th | 72.2% | 72.6% | +0.3 [−0.1, +0.7] |

At 1% and 10% the differences are similar (−0.1 to +0.3 points), and no interval excludes zero.

**Near mining, it helps, mostly through the transformer.** For the cases in the 6,777 localities with at least 1 ha
of distance-weighted mining nearby in 2024 (64,000 of the 110,000 cases; the plan stays national):

| Visit top | INLA, hindsight | Transformer, hindsight | INLA, on the 10th | Transformer, on the 10th |
|---|---|---|---|---|
| 1% | +0.8 [+0.2, +1.5] | **+2.5 [+0.6, +4.4]** | +0.8 [−0.0, +1.3] | **+2.4 [+0.4, +4.1]** |
| 5% | +0.7 [+0.3, +1.2] | **+2.3 [+1.3, +3.2]** | +0.5 [+0.1, +1.0] | **+2.2 [+1.3, +2.9]** |
| 10% | +0.6 [+0.2, +1.0] | **+1.0 [+0.4, +1.6]** | +0.4 [+0.1, +0.8] | **+1.2 [+0.4, +2.1]** |

By state the intervals are wide: in Roraima the transformer gains about 2 points (hindsight 1.1–3.1, about 0.9 of
resamples above zero); in Pará neither model changes (−0.2 to +0.7).

**Fit.** Mining improves the transformer's likelihood (log score per locality-month 0.4034 → 0.4006, difference
−0.0028 [−0.0055, −0.0004]) and its calibration: predicted 2024 cases rise from 83% to 100% of those observed
(91,132 → 110,042, against 109,844). INLA's likelihood barely changes (−0.0004 [−0.0010, −0.0000]) and it still
predicts about half the observed total.

**What the models learned.**
- INLA, per SD: new illegal-mining clearings 1.030 (1.027–1.032), more cases; established garimpo 0.948 (0.924–0.974),
  slightly fewer once case history and the locality effect are in the model (places with long-standing garimpo
  already have high case history and locality effects, so this term picks up what's left over).
- The transformer leans on mining more: among each month's top 5%, setting the mining inputs to a typical locality's
  changes the prediction by a typical ×1.23 (5–95%: ÷1.14 to ×1.96), against ×1.05 for deforestation and forest
  cover. Most of it is new illegal-mining clearings at the 10 km scale (×1.53).

**In real time** the Alerta mining input for the target month is about 74% of its hold-out value on average (1.06 vs
1.43 ha), yet the gains near mining hold up, so the publication lag costs little here.

So case history already carries most of the mining signal at a one-month horizon, but mining sharpens the targeting
where mining is, and it fixes the transformer's underprediction. The page's "Mining in the models" switch shows both
pairs; the public page shows the pair with mining.

## Limitations

- **Straight-line distance** ignores rivers, along which miners and supplies travel.
- **One INLA scale** (10 km) mixes the mosquito and human pathways; other scales were not tested for INLA.
- **Alerta's legal/illegal label** is an analyst's judgement; some garimpo may be filed under other causes.
- **Collection 11 revises past years**, and annual maps are assumed available from January.
- **Remote garimpo** beyond 50 km of any registered locality enters no input.
- **The 2023 Yanomami emergency response** (miners removed, more testing) is in the training data and may affect
  what the models learn about mining in Roraima.
