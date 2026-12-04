# What is known at the time: deforestation and mining in the real-time plans

A real-time plan for month *t* is made on the **10th of month *t***, using only what was known on that day. This
note describes where that rule bites for the satellite-derived inputs, deforestation and mining, and two
discrepancies in the current version between what the models were trained on and what they get in real time.

## Two versions of the 2024 results

| Version | Deforestation inputs (MapBiomas Alerta) |
|---|---|
| **Hold-out (hindsight)**: the model fits and their 2024 evaluation | **Final data**, by detection month, from the training data (`merged.csv`) |
| **Real-time plans**: the Compare tab's real-time mode | **As known on the 10th**: clearings detected in a month count only once **published** (`app/prepare_realtime_data.R`) |

The models were trained and evaluated on final data. The "as known" rule is applied afterwards: on each plan date,
the trained models' deforestation inputs are replaced by what had been published by then, without retraining.

In other words, by period:

| Period | Role | Each month's deforestation (and Alerta mining) |
|---|---|---|
| 2003–2023 | **Fitting** the models | Treated as **fully known**: every clearing detected that month counts, however late it was published |
| 2024, hold-out | Evaluation in hindsight | Fully known, as in fitting |
| 2024, real-time plans | Evaluation as a programme would face it | **As known on the 10th**: only clearings published by then count |

So the models learn on complete clearing data and are then asked, in the real-time plans, to predict from incomplete
data (discrepancy 1 below).

In the real-time plans, a deforestation input for a month counts a clearing only if both hold:

- it was **detected in that month** (e.g. "last month's deforestation" for a plan on 10 March 2024 means clearings
  detected in February 2024), and
- it was **published by the plan date** (10 March 2024).

## The publication lag

Each MapBiomas Alerta alert records when the clearing was detected (`DATADETEC`) and when the validated alert was
published (`DTPUBLI`). The gap between the two is several months.

**Share of cleared area known by the plan date**, by how long after the detection month the plan is made
(clearings detected 2022–2024):

| Plan made after the detection month | Deforestation (primary and secondary) | Illegal-mining clearings |
|---|---|---|
| 1 month (e.g. February's clearings on 10 March) | **1%** | **3%** |
| 3 months | 34% | 30% |
| 6 months | 84% | 80% |
| 12 months | 95% | 90% |

**Mining alerts: detection to publication**, by year of detection (all mining alerts, 2019–2024):

| Detected | Alerts | Median lag | Middle 50% | Published within 3 months |
|---|---|---|---|---|
| 2019 | 1,451 | 11.3 months | 9.6–12.2 | 0% |
| 2020 | 1,841 | 4.6 | 3.2–9.3 | 18% |
| 2021 | 1,794 | 3.7 | 2.3–10.4 | 38% |
| 2022 | 1,477 | 4.5 | 3.4–6.5 | 18% |
| 2023 | 1,080 | 4.2 | 3.2–5.2 | 19% |
| 2024 | 912 | 3.9 | 2.5–5.8 | 35% |

2019 was Alerta's first year, with a backlog published late; since then the typical lag is about 4 months. The
Alerta data used here includes alerts published up to 17 March 2026, so 2024 detections had at least 14 months to
be published; a small long tail may still be missing.

**What this means:** in a real-time plan, last month's deforestation and mining are essentially unknown (1% of the
deforestation area and 3% of the illegal-mining area), and the most recent 3–5 months are mostly unknown. What the models can use in real time is clearing
from about 6 or more months back. Inputs that summarise a longer window keep more of their information than "last month"
inputs, which keep almost none, but are still incomplete: on the 2024 plan dates, 60–93% of a 12-month window's
deforestation area and 52–88% of its illegal-mining area was known (table below, under "Why not nowcast").

## Discrepancy 1: training on complete data, predicting on incomplete data

The models learned from **complete** deforestation histories, including complete "last month" values. In real
time, "last month" is almost always about zero because it hasn't been published yet. The models may read "not yet
published" as "no deforestation". This is not leakage (it cannot make the results look better than they should);
if anything it makes the real-time predictions slightly worse. Its likely effect is small, because deforestation's
effects are small next to case history.

**Fix (not done yet):** build the training inputs the same way, each historical month counting only what was
published by that month's 10th, and refit. Monthly deforestation before 2019, when Alerta starts, is imputed and
stays as it is.

## Discrepancy 2: two extractions of Alerta on different scales

The training data and the real-time pull both measure "MapBiomas Alerta deforestation within the 2 km buffers",
but they come from different extractions:

- **training** (`merged.csv`): an earlier Earth Engine export (`Monthly_Alerta_PrimSec_*` batches);
- **real time** (`pipeline/pull_alerta_vintages.py`): the uploaded Alerta asset, with its own typing of each pixel
  as primary or secondary forest (from MapBiomas's map of the year before detection).

**Deforestation within the 2 km buffers, all localities, km²**, by year of detection (real-time pull: all alerts
eventually published):

| Year | Training, primary | Real-time pull, primary | Training, secondary | Real-time pull, secondary |
|---|---|---|---|---|
| 2019 | 837 | 436 | 331 | 13 |
| 2020 | 872 | 510 | 293 | 15 |
| 2021 | 952 | 495 | 284 | 19 |
| 2022 | 906 | 509 | 404 | 29 |
| 2023 | 1,027 | 279 | 697 | 10 |
| 2024 | 617 | 201 | 247 | 10 |

Per locality in 2023, the two correlate at 0.67. The real-time pull gives about half the primary-forest
deforestation and a small fraction of the secondary. So in real time the models received deforestation values
systematically smaller than the ones they were trained on, on top of the publication lag. As with discrepancy 1,
this works against the real-time results, not in their favour.

**Fix (not done yet):** one extraction of Alerta for everything: training and real time from the same data and
the same primary/secondary typing, with the publication dates, then refit.

## Why not nowcast deforestation and mining, as for SIVEP?

The case counts get a nowcast in the real-time plans: cases not yet entered by the 10th are estimated from the
previous year's entry delays and spread across localities. The same could in principle be done for Alerta, scaling
up each recent month's published clearing area by the share usually published by then. It would add little:

- **The most recent month cannot be recovered.** Only 1% of a month's deforestation area and 3% of its illegal-mining area is
  published by the next plan date. Dividing by a share that small multiplies any noise a hundredfold, and where nothing is published yet
  there is nothing to scale up. The months that matter most are the ones a nowcast cannot reach.
- **The location of missing clearings is unknown.** SIVEP's missing cases come from localities that already
  report cases, so spreading them in proportion to recent counts works reasonably. New clearings often appear in
  new places, which proportional spreading cannot anticipate.
- **Even the longer windows are far from complete.** A clearing detected in December is not fully known until the
  following year (about 95% of the area is published within 12 months, so the full year before is never quite
  complete). Share of each window's clearing area known on each 2024 plan date:

  | Plan date | Deforestation, 12-month window | Deforestation, last 6 months | Illegal mining, 12-month window | Illegal mining, last 6 months |
  |---|---|---|---|---|
  | 10 Jan 2024 | 73% | 61% | 76% | 40% |
  | 10 Mar 2024 | 78% | 48% | 77% | 30% |
  | 10 May 2024 | 93% | 63% | 82% | 42% |
  | 10 Jul 2024 | 85% | 41% | 52% | 19% |
  | 10 Sep 2024 | 68% | 43% | 77% | 71% |
  | 10 Nov 2024 | 63% | 52% | 88% | 83% |
  | Range over the 12 plans | 60–93% | 41–63% | 52–88% | 17–83% |

  Over the transformer's 24 months, 88% (deforestation) and 83% (mining) is known on average. So INLA's 12-month
  inputs are 60–93% known and the last six months are often less than half known. The share swings from plan to plan
  because Alerta publishes in batches (for mining, the last six months went from 19–48% known in July–August 2024 to
  71% in September). A nowcast would have to model those batches as well, and would still face the first two
  problems; the shortfall is better handled by training on "as known" inputs (below).

Two better options, not done yet:

1. **Train on "as known" inputs** (the fix for discrepancy 1): each training month counts only what was published
   by its 10th, so the models learn what incomplete recent data looks like instead of reading "not yet published"
   as "no clearing".
2. **A faster source:** INPE's DETER publishes deforestation alerts, including a mining class, within days rather
   than months. It is coarser than Alerta (it misses small clearings) and less validated, but last month's clearing
   would actually be known by the 10th. The project has no DETER data yet: the folder named `predict_defo_deter`
   holds only MapBiomas Alerta exports.

## Annual layers

Annual MapBiomas layers (forest cover, forest edge, population, and the mining map) for year *Y − 1* are treated
as available from January of year *Y*. In practice MapBiomas releases them later in the year, often around August,
so this slightly favours the real-time inputs. These layers change slowly (for example, localities with mining in
their 2 km buffer grew by about 3% a year), so the effect should be small. Collection 11 also revises past years
with later imagery, so "the 2023 map" is 2023 as seen today.

## Mining (being added)

The full design of the mining ablation is in [mining_ablation.md](mining_ablation.md).

Mining enters both models from two sources:

| Source | What it measures | Timing |
|---|---|---|
| MapBiomas Collection 11 mining map (annual) | Garimpo area (artisanal mining, legal or illegal: the map records the type of mining, not its legal status): established mining | The previous year's map, from January |
| MapBiomas Alerta, clearings labelled illegal mining (`VPRESSAO = ilegal_mining`; Alerta records legal status, not the type of mining) | New illegal-mining clearings, past 12 months | **Hold-out runs:** by detection month, like deforestation. **Real-time plans:** only those published by the 10th |

Only 7% of mining clearings (2019–2024) touch any locality's 2 km buffer; the median clearing is 17 km from the
nearest locality. So mining is measured as a distance-weighted area around each locality's point (half weight at
10 km for INLA; several scales for the transformer), not within the 2 km buffer: each 100 m piece of a clearing
counts with weight 0.5^(d / 10 km) at a locality d km away, and not at all beyond 50 km.

**How much of the illegal-mining clearing area the 10 km input captures** (Alerta, 2019–2024, Legal Amazon;
weight at the nearest locality):

| State | Area | Enters any locality's input (≤ 50 km) | Weight ≥ ½ (≤ 10 km) | ¼–½ (10–20 km) | < ¼ (20–50 km) | 0 (> 50 km) | Mean weight (by area) |
|---|---|---|---|---|---|---|---|
| **All** | 44,048 ha | **79%** | 42% | 21% | 15% | 21% | **0.41** |
| Pará | 35,271 ha | 78% | 43% | 21% | 14% | 22% | 0.41 |
| Mato Grosso | 3,212 ha | 78% | 34% | 33% | 11% | 22% | 0.40 |
| Amazonas | 2,590 ha | 72% | 27% | 7% | 37% | 28% | 0.27 |
| Roraima | 1,703 ha | 100% | 64% | 26% | 10% | 0% | 0.62 |
| Amapá | 514 ha | 100% | 97% | 1% | 1% | 0% | 0.82 |
| Rondônia | 373 ha | 100% | 45% | 20% | 35% | 0% | 0.46 |
| Acre | 302 ha | 87% | 17% | 29% | 42% | 13% | 0.28 |

So about four-fifths of the clearing area enters at least one locality's input (against 10% within 2 km), and the
average piece counts at 0.41 of full weight at its nearest locality. The fifth that enters no input lies more than
50 km from any registered locality, mostly remote garimpos in Pará and Amazonas; cases from there reach the data
only if they are recorded at a registered locality. The transformer's 25 km scale has the same 50 km cut-off but
weights distant mining more (a piece 40 km away counts at a third, rather than 1/16).

The publication lag above applies to the Alerta mining input exactly as it does to deforestation, and so does
discrepancy 1. Discrepancy 2 does not: mining comes from a single extraction, used for both training and real time.

Before 2019, when Alerta starts, the Alerta mining input is unknown rather than zero: INLA's year effects absorb
the difference, and for the transformer those months carry its missing-data flag.
