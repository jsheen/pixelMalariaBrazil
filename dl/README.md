# Transformer forecaster (PyTorch)

A deep-learning counterpart to the INLA case-lag model. It predicts each locality's cases next month,
is fitted as a hold-out (years ≤ 2023, predicting 2024), and is scored the same way. It shows on the
targeting page as a second model run.

| File | What it does |
|---|---|
| `prepare.py` | `merged.csv` → one dense panel (localities × months × inputs) in `~/pixelMalariaBrazil_secrets/dl/`. Same localities and covariates as the INLA fit; scaling from training years only |
| `model.py` | The model, its hurdle negative binomial likelihood and expected count |
| `train.py` | Stage 1: fit ≤ 2022 and stop early on 2023. Stage 2: refit ≤ 2023 for the best number of epochs, then predict 2024. Outputs use the INLA hold-out file names |
| `compare.py` | INLA vs transformer vs last month's cases on the same 2024 locality-months: monthly-budget capture, likelihood, totals |
| `run_dl.sh` | FASRC GPU job: `cd ~/pixelMalariaBrazil && sbatch dl/run_dl.sh` |
| `environment.yml` | `conda env create -f dl/environment.yml` (env `malaria-dl`) |

## Model

To predict month *t* at a locality, the input is the 25 monthly tokens *t*−24 … *t*:
- **History tokens** (*t*−24 … *t*−1) hold that month's covariates and log(1 + cases).
- **The target token** (*t*) holds month *t*'s covariates, which are all lagged or annual and so known in advance. It has no cases.

Embeddings are added for the calendar month, the position in the window and the state. A 3-layer transformer
encoder (d = 64, 4 heads) reads the sequence.

- **Representation**: the encoder output at the target token, joined to a learned 16-dimensional locality embedding.
  The embedding is the persistent part of each place, the role of INLA's BYM2 locality effect.
  `Forecaster.representation()` returns the joined vector, and `locality_embedding.csv.gz` saves the embeddings
  for maps or clustering.
- **Output**: the same hurdle family as INLA (`zeroinflatednbinomial0`): P(0) = p₀, positive counts zero-truncated NB(μ, size).
  Unlike INLA, p₀ is predicted per locality-month rather than one constant, so the expected count and P(≥ k)
  vary through both parts. Size is one shared parameter.

Differences from the INLA inputs: case history is the raw monthly sequence rather than the three lag summaries.
`population`, `paved_km`, `unpaved_km` and rainfall are log(1 + x) before z-scoring. There is no spatial-neighbour term yet.

## Run

```bash
# local smoke test (Mac, MPS)
python dl/prepare.py --train-end 2023 --limit-locs 1500
python dl/train.py --panel ~/pixelMalariaBrazil_secrets/dl/panel_train2023_small.npz --out /tmp/dl_smoke --epochs 2 --max-steps 20

# full run on FASRC
sbatch dl/run_dl.sh                      # → results/dl/train2023/
TAG=big EXTRA="--d 128 --layers 4" sbatch dl/run_dl.sh   # variants go to results/dl/train2023_<TAG>/
```

Then `app/pull_from_cluster.sh` pulls both hold-outs, rebuilds the page and prints the comparison.
Predictions hold case counts: keep `results/dl/*/holdout_*` local.

## Next steps
- Neighbour attention: attend over each locality's k nearest neighbours (the BYM2 graph) at the target month.
- Masked pretraining: hide random months and covariates and reconstruct them, then fine-tune for forecasting.
- Real-time inputs: score on the nowcast case counts (`app/prepare_realtime_data.R`), as the page does for INLA.
