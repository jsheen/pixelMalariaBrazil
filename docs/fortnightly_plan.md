# Fortnightly plans from the weekly models (idea, not done yet)

## Why

On the weekly page about 15–18% of visits find no cases (1% of localities visited each week, 2024 hold-out,
hindsight), against 1–2% on the monthly page. That is mostly the time unit, not the models: a week is short and
cases come in bursts. Even the 1% of localities with the most cases in 2024, known with hindsight, had no cases in
16% of weeks. Over fortnights that drops to 6%.

| Top 1% of localities by 2024 cases | Week | Fortnight |
|---|---|---|
| Periods with no cases | 16% | 6% |

So a fortnightly plan may waste far fewer visits while reaching a similar share of cases. Weekly plans find about
5 cases per visit, monthly about 23.

## Option A: reuse the weekly predictions (no refit, no cluster run)

Plan each fortnight on its first Monday with that week's existing prediction, which was made with what was known
that day. Score the plan on the cases of all 14 days.

- Out of sample: nothing from inside the fortnight is used.
- Works for INLA and the transformer, in hindsight and in real time with the nowcast. The real-time scoring window is
  two weekly windows joined together, Monday to the Sunday two weeks later: `window_cases` of weeks 2k-1 and 2k in
  `~/pixelMalariaBrazil_secrets/realtime_weekly/inla_realtime_2024.csv.gz`.
- Quick check (transformer, hindsight, 1% of localities): **5%** of visits find no cases, against 15% weekly.
- Weakness: it ranks on the first week's risk only.

## Option B: two-week-ahead predictions (no refit; short GPU run)

Predict each fortnight's second week with its unknown inputs filled in: last week's cases taken from the model's own
week-1 prediction, extended the way the nowcast is.

- Transformer: one forward pass with replaced inputs, with the same machinery as
  `dl/weekly/predict_realtime_weekly.py` (minutes on a GPU).
- INLA: the same term-by-term adjustment of the case-history terms as the real-time nowcast
  (`app/weekly/prepare_realtime_weekly.R`), locally.
- Rank on the expected cases summed over both weeks.

Probably close to A, since the first week's risk dominates. Worth it only if A looks promising.

Not worth it: fitting native fortnightly models, which would mean redoing the long INLA fit.

## Where it would go

A Weekly | Fortnightly comparison (share of the year's cases reached and wasted visits, with bootstrap intervals as
in `dl/weekly/bootstrap_weekly.py`) on the weekly page's Compare tab, rather than a third page. Do A first.
