# What is known at the time: deforestation and mining in the real-time plans

A real-time plan for month *t* is made on the **10th of month *t***, using only what was known that day. This note
covers where that rule bites for the satellite inputs (MapBiomas Alerta deforestation and mining), two mismatches
between what the models were trained on and what they get in real time, and how much they matter.

## Fitting vs real-time plans

| Period | Role | Each month's deforestation (and Alerta mining) |
|---|---|---|
| 2003–2023 | **Fitting** the models | **Fully known**: every clearing detected that month counts, however late it was published (so do cases, however late they were entered in SIVEP) |
| 2024, hold-out | Evaluation in hindsight | Fully known, as in fitting |
| 2024, real-time plans | Evaluation as a programme would face it | **As known on the 10th**: only clearings published by then count (`app/prepare_realtime_data.R`) |

The real-time plans use the hold-out fits, with their inputs swapped for what was known on each plan date; nothing
is refitted. A clearing counts towards a month only if it was **detected** that month and **published** by the plan
date: for a plan on 10 March 2024, "last month" means clearings detected in February and published by 10 March.

In real time, the 2024 plans use cases as entered by the 10th plus a nowcast, whose entry delays are learnt from
2023 (complete by then, so that part is honest). The fit itself is not: a programme refitting on 10 January 2024
would have had incomplete late-2023 cases and Alerta clearings, and no 2023 annual maps (see "Annual layers").

## The publication lag

Each Alerta alert has a detection date (`DATADETEC`) and a publication date (`DTPUBLI`), after validation.

**Share of a month's cleared area known by the plan date** (clearings detected 2022–2024):

| Plan made after the detection month | Deforestation (primary and secondary) | Illegal-mining clearings |
|---|---|---|
| 1 month (e.g. February's clearings on 10 March) | **1%** | **3%** |
| 3 months | 34% | 30% |
| 6 months | 84% | 80% |
| 12 months | 95% | 90% |

**Share of each window's cleared area known on the 2024 plan dates:**

| Plan date | Deforestation, 12-month window | Deforestation, last 6 months | Illegal mining, 12-month window | Illegal mining, last 6 months |
|---|---|---|---|---|
| 10 Jan 2024 | 73% | 61% | 76% | 40% |
| 10 Mar 2024 | 78% | 48% | 77% | 30% |
| 10 May 2024 | 93% | 63% | 82% | 42% |
| 10 Jul 2024 | 85% | 41% | 52% | 19% |
| 10 Sep 2024 | 68% | 43% | 77% | 71% |
| 10 Nov 2024 | 63% | 52% | 88% | 83% |
| Range over the 12 plans | 60–93% | 41–63% | 52–88% | 17–83% |

Over the transformer's 24 months, 88% (deforestation) and 83% (mining) is known on average.

**Mining alerts, detection to publication,** by year of detection: median 11.3 months in 2019 (Alerta's first year,
with a backlog), then 3.7–4.6 months in 2020–2024 (middle 50% about 3–6 months in 2022–2024). The Alerta data
includes alerts published up to 17 March 2026, so 2024 detections had at least 14 months to appear; a small tail
may still be missing.

**So:** last month's clearing is essentially unknown in real time, the last few months mostly unknown, and even a
12-month window is only 52–93% known. The share swings from plan to plan because Alerta publishes in batches.

## Mismatch 1: trained on complete data, predicting from incomplete data

The models learned from complete clearing histories. In real time, recent months are mostly missing, and the models
may read "not yet published" as "no clearing". This is not leakage: it can only make the real-time predictions
worse, not better.

**Possible fix:** build the training inputs the same way, each month counting only what was published by its 10th,
and refit. (Monthly deforestation before 2019, when Alerta starts, is imputed and would stay as it is.)

## Mismatch 2: two extractions of Alerta deforestation on different scales

The training data (`merged.csv`, from an earlier Earth Engine export, `Monthly_Alerta_PrimSec_*`) and the real-time
pull (`pipeline/pull_alerta_vintages.py`, from the uploaded Alerta asset, with its own primary/secondary typing)
both measure Alerta deforestation in the 2 km buffers, but disagree:

| Year | Training, primary (km²) | Real-time pull, primary | Training, secondary | Real-time pull, secondary |
|---|---|---|---|---|
| 2019 | 837 | 436 | 331 | 13 |
| 2021 | 952 | 495 | 284 | 19 |
| 2023 | 1,027 | 279 | 697 | 10 |
| 2024 | 617 | 201 | 247 | 10 |

The real-time pull gives about half the primary-forest deforestation and a small fraction of the secondary (per
locality in 2023 the two correlate at 0.67), so in real time the models got smaller values than they were trained
on, on top of the lag. Like mismatch 1, this works against the real-time results.

**Possible fix:** one extraction of Alerta for training and real time, with the publication dates, then refit.
Mining is not affected: it comes from a single extraction used for both.

## How much this matters

**For deforestation, little.** The monthly Alerta deforestation inputs carry almost no signal at this resolution:

- INLA's rate ratios per 1 SD are 1.00 for last month's primary and secondary deforestation (95% intervals within
  0.996–1.002), 1.004 for the 12-month change and 1.008 for the change in forest edge, against 1.87 for log(1 + cases
  last month).
- In the transformer, deforestation and forest cover together typically move the prediction for the top 5% of
  localities by ×1.05, against ×2.2 for last month's cases.

What does carry signal is **forest area** (rate ratio 1.11), an annual map not affected by the Alerta lag. So the two
fixes above would change little for deforestation, and are left as documented limitations.

**For mining, it depends on the ablation** ([mining_ablation.md](mining_ablation.md)). If the Alerta mining input
turns out to matter, its incompleteness on the plan dates (52–88% of the 12-month window known) would cost
something, and training on "as known" inputs becomes worth doing for mining. If only the annual garimpo map matters,
the lag is moot for mining too.

## Why not nowcast deforestation and mining, as for SIVEP?

The case counts get a nowcast in the real-time plans. Doing the same for Alerta (scaling up recent months by the
share usually published by then) would add little:

- **The latest month cannot be recovered:** with 1–3% published, scaling up multiplies noise 30–100×, and where
  nothing is published there is nothing to scale.
- **Missing clearings have no known location:** SIVEP's missing cases come from localities that already report
  cases, but new clearings often appear in new places.
- **Publication comes in batches,** so the share known varies from plan to plan and would have to be modelled too.

And with the signal as small as it is for deforestation, there is little to gain. If recent clearing ever matters,
the better options are training on "as known" inputs, or a faster source such as INPE's DETER, which publishes
alerts (including a mining class) within days but is coarser and less validated. The project has no DETER data:
the folder named `predict_defo_deter` holds only Alerta exports.

## Annual layers

Annual MapBiomas layers (forest cover, forest edge, population and the mining map) for year *Y − 1* are treated as
available from January of year *Y*. MapBiomas usually releases them later in the year (often around August), so this
slightly favours the real-time inputs; the layers change slowly, so the effect should be small. Collection 11 also
revises past years with later imagery, so "the 2023 map" is 2023 as seen today.

## Mining

Mining enters both models from the annual garimpo map (previous year's, from January) and from Alerta clearings
labelled illegal mining (past 12 months; in real time, only those published by the 10th). The publication lag above
applies to the Alerta input, and so does mismatch 1; mismatch 2 does not. The Alerta input starts in 2020, the first
year with a full 12-month window. The features, their coverage by state and the runs are in
[mining_ablation.md](mining_ablation.md).
