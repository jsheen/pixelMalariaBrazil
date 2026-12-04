# Tour of the targeting page

Screenshots of the **public version** of the page, live at <https://justin-sheen.net/pixelMalariaBrazil/>.
It shows each model's predictions for every locality and month of the 2024 hold-out year (both models were fitted to
2004–2023), but no case counts. Localities appear as random codes, and each map point is placed at random within its
municipality (see [Privacy](#privacy) below), so the map shows where risk is concentrated by municipality, not where
the villages are. The full page, with observed counts and true locations, runs only on the project's own
machine (`app/index.html` with `app/data/`).

## Targeting tab

![Targeting tab](img/targeting.png)

What you see when the page opens. Each dot is a locality, coloured by its expected cases this month. The orange rings
are the localities a team would visit: each month, the localities with the highest expected cases, up to the budget.
- **Left panel:** pick the model run (INLA or transformer), the month and the budget (share of localities visited per
  month, or a number of visits). You can also rank by the chance of at least *k* cases, restrict the plan to one state
  and export the plan as a CSV.
- **Last month's cases: "Plan on the 10th, with nowcast"**: plans use only what was known on the 10th of each month.
  Last month's cases are as entered in SIVEP by then, plus a nowcast of those still missing.
- **Right panel:**
  - the number of visits;
  - the area to search: the targeted 2 km circles as a share of their municipalities' area;
  - how plans did in the hold-out, from the Compare tab;
  - targeted localities by state, and the ranked list.

### Why is this locality targeted?

Click a dot or a row of the list to see what drives its prediction.

| INLA | Transformer |
|---|---|
| ![INLA locality panel](img/locality_inla.png) | ![Transformer locality panel](img/locality_transformer.png) |

- **INLA** adds up terms on the log scale, so the panel shows each term compared with a typical locality that month,
  plus the full equation. On the public page, the three case-history terms are merged into one.
- **The transformer** isn't a sum of terms. Instead, each group of inputs is set in turn to a typical locality's value
  and the model is re-run. The panel ranks the inputs by how much that changes the locality's expected cases.

### Whole year

![Whole-year view](img/whole_year.png)

**Whole year** sums the plan over the 12 months: total visits and the average search area.

## Compare tab

![Compare tab](img/compare.png)

How well each model targets. Both models predict 2024 out of sample, and each month the top X% of localities by each
rule are visited. The score is the share of the year's cases those visits reach.
- **Planning on the 10th (real time)** uses inputs as known on the 10th and scores on cases notified from the 10th to
  the 9th of the next month.
- **Hindsight** uses final inputs.

The chart shows paired differences between rules (the transformer minus INLA, and each model minus "visit last
month's highest"), with 95% intervals from 2,000 bootstrap resamples of municipalities. The tables give each rule's
score, and how much the nowcast's uncertainty changes each model's plan.

### Area to search

![Area to search](img/compare_area.png)

A team visiting a targeted locality searches the 2 km circle around it (12.6 km²) instead of the whole municipality.
The histogram shows that circle's area as a share of the municipality's area, for every locality. For the median
locality it is 0.1%, about 970 times less ground to cover.

## Effects tab

| INLA | Transformer |
|---|---|
| ![INLA effects](img/effects_inla.png) | ![Transformer effects](img/effects_transformer.png) |

- **INLA:** incidence rate ratios with 95% credible intervals for every term of the fitted model.
- **Transformer:** the effect on expected cases of setting each input to a typical locality's value, across all
  locality-months (blue) and among each month's top 5% (orange), which are the localities a plan would visit. A table
  below the chart lists every input the transformer reads, each tested on its own.

## Delays tab

![Delays tab](img/delays.png)

How long malaria cases take to appear in SIVEP-Malaria after notification, by state. This is why last month's cases
are incomplete on the 10th, and why the real-time plans use a nowcast.

## Privacy

The public page is built by `app/build_public.py`. It has:
- **No case counts:** no observed counts for each locality and month, no counts entered by the 10th, no nowcast and no
  case history. Plans are scored only in aggregate, in the Compare tab.
- **Localities as random codes.** The mapping back to SIVEP localities is kept with the data, outside the repository.
- **No village positions.** Every locality's dot is a random point anywhere in its municipality, so it says no more
  than "a locality in municipality X", which the page states anyway. The point's position within the municipality is
  independent of where the village is.
- **A secret key.** The random points and the codes are derived from a 256-bit secret key (HMAC-SHA256 of each
  locality's id), kept with the data, so they can't be recomputed, and the key can't be found by trying them all.
- **No mining alerts,** because linking alerts, which are public, to localities would show where those localities are.

Predictions are rounded so they can't be inverted exactly to recover counts. They still show, by design, roughly where
risk is concentrated.
