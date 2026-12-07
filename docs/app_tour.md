# Tour of the targeting page

Screenshots of the **public version**, live at <https://justin-sheen.net/pixelMalariaBrazil/>. It shows each
model's predictions for every locality and month of the 2024 hold-out year (both models fitted to 2004–2023, with
the mining inputs of [mining_ablation.md](mining_ablation.md)), with
no case counts, localities as random codes and map points displaced at random ([Privacy](#privacy)). The full page,
with observed counts and true locations, runs only on the project's own machine (`app/index.html` with `app/data/`).
Both pages show only the models with the mining inputs (the runs without mining stay in the data; `MINING_SWITCH` in
`app/index.html` brings back the private page's switch between the two).

## Targeting tab

![Targeting tab](img/targeting.png)

Each dot is a locality, coloured by its expected cases this month. Orange rings mark the localities a team would
visit: each month, those with the highest expected cases, up to the budget.
- **Left panel:** model run (INLA or transformer), month and budget (share of localities, or a number of visits);
  optionally rank by the chance of at least *k* cases, restrict to one state, or export the plan as a CSV.
  **"Plan on the 10th, with nowcast"** uses only what was known on the 10th: last month's cases as entered in SIVEP
  by then, plus a nowcast of those still missing.
- **Right panel:** the number of visits; the area to search (the targeted 2 km circles as a share of their
  municipalities); how plans did in the hold-out; targeted localities by state; the ranked list.

### Why is this locality targeted?

Click a dot or a row of the list.

| INLA | Transformer |
|---|---|
| ![INLA locality panel](img/locality_inla.png) | ![Transformer locality panel](img/locality_transformer.png) |

- **INLA** adds up terms on the log scale: the panel shows each term against a typical locality that month, and the
  full equation. On the public page, the three case-history terms are merged into one.
- **The transformer** isn't a sum of terms: each group of inputs is set in turn to a typical value and the model
  re-run, and the panel ranks the inputs by how much that changes the locality's expected cases.

### Whole year

![Whole-year view](img/whole_year.png)

The plan summed over the 12 months: total visits and the average search area.

## Compare tab

![Compare tab](img/compare.png)

How well each model targets. Each month the top X% of localities by each rule are visited, and the score is the
share of the year's cases those visits reach. **Planning on the 10th (real time)** uses inputs as known on the 10th
and scores on cases notified from the 10th to the 9th of the next month; **hindsight** uses final inputs. The chart
shows paired differences between rules (transformer minus INLA, and each model minus "visit last month's highest"),
with 95% intervals from 2,000 bootstrap resamples of municipalities; the tables give each rule's score and how much
the nowcast's uncertainty changes each plan.

### Area to search

![Area to search](img/compare_area.png)

A team visiting a targeted locality searches its 2 km circle (12.6 km²) instead of the whole municipality. The
histogram shows that circle as a share of the municipality's area for every locality: 0.1% for the median locality,
about 970 times less ground to cover.

## Effects tab

| INLA | Transformer |
|---|---|
| ![INLA effects](img/effects_inla.png) | ![Transformer effects](img/effects_transformer.png) |

- **INLA:** incidence rate ratios with 95% credible intervals for every term.
- **Transformer:** the effect on expected cases of setting each input to a typical value, across all locality-months
  (blue) and each month's top 5% (orange), the localities a plan would visit; a table lists every input, each tested
  on its own.

## Delays tab

![Delays tab](img/delays.png)

How long cases take to appear in SIVEP-Malaria after notification, by state: why last month's cases are incomplete
on the 10th, and why the real-time plans use a nowcast.

## Coverage tab

What share of the year's SIVEP cases the page's localities hold: 77.6% of 2024's 141,515 cases. Nearly all the rest (18.7%)
were infected in localities that are in the SIVEP locality registry but have no coordinates, so they have no 2 km circle or
satellite inputs; 2.2% were infected abroad. Shares of cases reached on the other tabs are shares of the 77.6%. By state,
coverage runs from 89% (Amazonas) to 46% (Mato Grosso). The tab also shows how large the localities are (inhabitants and
buildings from the registry), for those on the page and those without coordinates: the latter are smaller (median 42
inhabitants vs 65) and include a larger share of mining camps (27% of garimpo cases have no coordinates). Summaries only,
on both pages. For the 2,053 localities on the page that were outlined on satellite imagery
(`Localidade_29072025`, mostly Amazonas and Amapá, 26% of the page's 2024 cases), it shows the outlines' areas against
the models' 2 km circle (12.6 km²): median 1.7 km² (middle 80% 0.11–27), 20% larger than the circle, half lying
entirely inside it.

## Privacy

The public page (`app/build_public.py`) has:
- **No case counts:** no observed counts per locality and month, no counts entered by the 10th, no nowcast and no
  case history. Plans are scored only in aggregate: in the Compare tab, and on the Targeting tab (share of cases
  reached, by month, wasted visits, calibration) as totals precomputed at the 12 fixed budgets (0.25–50% of
  localities, at least 38 a month), all states, ranked by expected cases, shares rounded to 0.1%. Any score whose
  target list differs from another published list (another budget, model run, or the plan without nowcast) by fewer
  than 30 localities is withheld, so comparing two scores never isolates a few localities. No per-state or
  per-locality scores.
- **Localities as random codes;** the mapping back to SIVEP localities stays with the data.
- **Map points displaced at random** (adaptive geomasking): each point moves by up to the distance to its
  20th-nearest locality (1–25 km), staying in its municipality, so isolated villages move further; isolated villages
  still closest to their own map point are placed anywhere in their municipality.
- **A secret key:** displacements and codes come from a 256-bit key (HMAC-SHA256 of each locality's id) kept with the
  data, so they can't be recomputed or the key found by trying them all.
- **No mining alerts:** the alerts are public, so linking them to localities would show where the localities are.

Predictions are rounded so they can't be inverted to recover counts; they still show, by design, roughly where risk
is concentrated.
