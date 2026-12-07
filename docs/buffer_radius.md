# Buffer radius: a possible 7 km build (not done)

Every locality input is measured in a 2 km circle (12.6 km²) around the locality's registry point. The satellite
outlines in `Localidade_29072025` (2,053 localities on the page, 13% of them, mostly Amazonas and Amapá; see the
Coverage tab) show that a 2 km circle holds the whole outline for only half of them:

| Radius | Circle area | Outlines fully inside | 2024 cases in those localities |
|---|---|---|---|
| 2 km (current) | 12.6 km² | 50% | 50% |
| 5 km | 79 km² | 75% | 74% |
| 7.5 km | 177 km² | 86% | 88% |
| 10 km | 314 km² | 91% | 92% |

The ones that don't fit are mostly long, thin settlements along rivers and roads (a median 5.5 km long, though only
6.7 km²) or have their point near one end. A bigger circle is mostly surroundings for compact villages (median 0.4 km²).

## What exists

`data/Archive.zip` holds the original Earth Engine exports at a real 7 km radius for every buffered input (climate,
MapBiomas deforestation, Alerta monthly shares, forest, edge, population, roads; forest area tops out at 15,308 ha,
under the 15,394 ha of a 7 km circle). `data/predict_twokm/Archive.zip` is the 2 km set the models use. No new pull is
needed for 7 km. For any other radius, the yearly MapBiomas deforestation (`Buffer7km_Standing_and_Defo`) and road
length exports have no script in the repo (Earth Engine Code Editor exports); the rest can be pulled with `pipeline/`
(`buffer_km` in `config.yml`).

## Steps, if tried

1. **Data:** run `src/data/0_allocate.R` and `1_merge.R` on the 7 km files, with the buffer at `1_merge.R:236`
   (protected and indigenous land) set to 7000, writing to a new folder (e.g. `secrets/sevenkm/merged.csv`).
   Case lags (`cluster/locality_models.R`) and the distance-weighted mining inputs don't depend on the buffer.
2. **Fit:** one INLA run with case lags and mining, trained 2004–2023, predicting 2024, with `DATA_DIR` set to the
   new folder.
3. **Compare** its hold-out targeting score with the 2 km run. Only if 7 km clearly wins: the transformer, the
   real-time inputs and the app. The Targeting tab's search area should probably stay at 2 km either way.

## Status (7 December 2026)

Step 1 is done: `src/data/sevenkm/0_allocate.R` and `1_merge.R` (copies; the 2 km scripts and outputs are untouched)
wrote `~/pixelMalariaBrazil_secrets/sevenkm/`. The build adds 22 localities (Pará, Amapá, Maranhão; 9,256 cases over
all years) that the hand-finished 2 km `merged.csv` leaves out; `merged.csv` keeps the 2 km set of 15,971 localities so
the two fits compare like for like (`merged_all_localities.csv` has all 15,993). Against the 2 km file: same rows and
identical case columns; buffer areas about 10–14× larger (a 7 km circle is 12.25×); climate nearly unchanged
(correlation > 0.99). Protected areas use geobr's conservation units 202402 and indigenous land 2019, as the 2019
layers the 2 km build used can no longer be downloaded (at 2 km they match 84% / 86% of localities), so
`protected_prop` is not quite like for like. `mining_features.csv.gz` is copied from `twokm/` (it doesn't depend on
the buffer).
