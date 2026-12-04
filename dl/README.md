# Transformer forecaster (PyTorch)

The deep-learning counterpart to the INLA case-lag model: it predicts each locality's cases next month, is fitted as
a hold-out (years ≤ 2023, predicting 2024), and is scored the same way. It is the second model run on the targeting
page.

| File | What it does |
|---|---|
| `prepare.py` | `merged.csv` → one dense panel (localities × months × inputs) in `~/pixelMalariaBrazil_secrets/dl/`; same localities and covariates as INLA, scaled on training years only. `--mining` adds the mining inputs ([docs/mining_ablation.md](../docs/mining_ablation.md)) |
| `model.py` | The model, its hurdle negative binomial likelihood and expected count |
| `train.py` | Fit ≤ 2022 with early stopping on 2023, refit ≤ 2023 for the best number of epochs, predict 2024 (INLA's hold-out file names) |
| `predict_realtime.py` | The 2024 predictions redone with only what was known on the 10th (inputs from `app/prepare_realtime_data.R`) |
| `explain_holdout.py` | Which inputs drive each prediction (each group set to a typical value in turn), for the page |
| `compare.py`, `bootstrap_compare.py` | INLA vs transformer vs last month's cases on the same locality-months, and bootstrap intervals |
| `nowcast_draws.py` | How much the nowcast's uncertainty moves each model's plan |
| `compare_mining.py` | Mining ablation: each model with vs without the mining inputs, hindsight or `--realtime` |
| `run_dl.sh` | FASRC GPU job: `cd ~/pixelMalariaBrazil && sbatch dl/run_dl.sh` (`MINING=1` for the mining inputs) |
| `environment.yml` | `conda env create -f dl/environment.yml` (env `malaria-dl`) |

## Model

To predict month *t*, the input is the 25 monthly tokens *t*−24 … *t*: history tokens (*t*−24 … *t*−1) hold that
month's covariates and log(1 + cases); the target token (*t*) holds month *t*'s covariates (all lagged or annual, so
known in advance) and no cases. Embeddings are added for calendar month, position and state, and a 3-layer
transformer encoder (d = 64, 4 heads) reads the sequence.

- **Representation:** the encoder output at the target token, joined to a learned 16-dimensional locality embedding
  (the persistent part of each place, the role of INLA's BYM2 effect). `locality_embedding.csv.gz` saves the
  embeddings.
- **Output:** the same hurdle family as INLA (`zeroinflatednbinomial0`): P(0) = p₀ and zero-truncated NB(μ, size)
  for positive counts. Unlike INLA, p₀ is predicted per locality-month; size is one shared parameter.

Differences from INLA's inputs: case history is the raw monthly sequence rather than three lag summaries;
`population`, `paved_km`, `unpaved_km` and rainfall are log(1 + x) before z-scoring; no spatial-neighbour term yet.

## Run

```bash
# local smoke test (needs PyTorch)
python dl/prepare.py --train-end 2023 --limit-locs 1500
python dl/train.py --panel ~/pixelMalariaBrazil_secrets/dl/panel_train2023_small.npz --out /tmp/dl_smoke --epochs 2 --max-steps 20

# FASRC
sbatch dl/run_dl.sh                      # → results/dl/train2023/
MINING=1 sbatch dl/run_dl.sh             # → results/dl/train2023_mining/
TAG=big EXTRA="--d 128 --layers 4" sbatch dl/run_dl.sh   # → results/dl/train2023_big/
```

Then `app/pull_from_cluster.sh` pulls the hold-outs and rebuilds the page. Predictions hold case counts: keep
`results/dl/*/holdout_*` local.

## Next steps

- Neighbour attention over each locality's k nearest neighbours (the BYM2 graph) at the target month.
- Masked pretraining: hide random months and covariates, reconstruct them, then fine-tune for forecasting.
