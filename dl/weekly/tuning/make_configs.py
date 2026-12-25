"""The 20 settings of the weekly transformer's random search -> configs.json (written once, before any run; .json because CI rejects any .csv as possible case data).
    python dl/weekly/tuning/make_configs.py
Setting 0 is the model in use; 1-19 are drawn at random (seed 324). Not varied: 4 attention heads, batch 4096, warm-up 300 steps,
at most 20 epochs, early stopping after 3 epochs without improvement.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N, SEEDS = 20, (324, 325, 326)                                                    # every setting is trained once with each seed
LOG = {"lr": (1e-4, 3e-3), "weight_decay": (1e-5, 1e-1)}                          # log-uniform
PICK = {"dropout": [0.0, 0.1, 0.2, 0.3], "d": [32, 64, 128], "layers": [2, 3, 4], "loc_dim": [4, 8, 16, 32], "window": [52, 104]}
CURRENT = {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1, "d": 64, "layers": 3, "loc_dim": 16, "window": 104}

if __name__ == "__main__":
    out = HERE / "configs.json"
    if out.exists():
        raise SystemExit(f"{out} exists; the settings are fixed before the search and not redrawn")
    rng = np.random.default_rng(324)
    draw = lambda: {**{k: float(f"{np.exp(rng.uniform(np.log(a), np.log(b))):.3g}") for k, (a, b) in LOG.items()},  # noqa: E731
                    **{k: v[rng.integers(len(v))] for k, v in PICK.items()}}
    d = pd.DataFrame([CURRENT] + [draw() for _ in range(N - 1)]); d.insert(0, "config", range(N))
    assert not d.drop(columns="config").duplicated().any()
    out.write_text("[\n" + ",\n".join(" " + r for r in d.to_json(orient="records", lines=True, double_precision=15).split("\n") if r) + "\n]\n"); print(d.to_string(index=False))
