"""Makes dl/bootstrap_compare.py and dl/nowcast_draws.py handle an INLA zeroinflatednbinomial2 run (zinb2), without
editing them: their INLA expected count (hurdle mean with the fit's constant p0) becomes zinb2's E[Y] =
mu (mu/(1+mu))^alpha, and the INLA log-likelihood uses zinb2's per-row zero-probability in hurdle form,
p0 = p + (1-p)(s/(s+mu))^s with p = 1 - (mu/(1+mu))^alpha (app/neighbours/zinb2_page_run.py).
    patch(module, inla_fit_dir)   # call before module.main()
The run is recognised by its NB size, so the transformer's hurdle mean is untouched.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def zinb2_params(fit_dir):
    hp = pd.read_csv(Path(fit_dir) / "All_locality_hyperpar.csv")
    g = lambda pat: float(hp.loc[hp.term.str.contains(pat), "0.5quant"].iloc[0])  # noqa: E731
    return g("^size"), g("alpha")


def patch(mod, fit_dir):
    s_i, alpha = zinb2_params(fit_dir)
    orig = mod.hurdle_mean_np

    def hm(mu, size, p0):
        if abs(float(size) - s_i) < 1e-12:
            mu = np.asarray(mu, dtype=float)
            return mu * (mu / (1 + mu)) ** alpha
        return orig(mu, size, p0)
    mod.hurdle_mean_np = hm
    if hasattr(mod, "row_nll"):
        orig_nll = mod.row_nll

        def row_nll(d, inla_dir, dl_dir):
            _, nll_d = orig_nll(d, inla_dir, dl_dir)
            y = torch.tensor(d.cases.values, dtype=torch.float64)
            mu = np.exp(d.eta_inla.values)
            p = 1 - (mu / (1 + mu)) ** alpha
            p0 = np.clip(p + (1 - p) * (s_i / (s_i + mu)) ** s_i, 1e-12, 1 - 1e-12)
            nll_i = mod.hurdle_nll(y, torch.tensor(d.eta_inla.values), torch.tensor(np.log(p0 / (1 - p0))),
                                   torch.tensor(np.log(s_i), dtype=torch.float64), reduction="none")
            return nll_i.numpy(), nll_d
        mod.row_nll = row_nll
    print(f"zinb2 patch: INLA run {fit_dir} (size {s_i:.3f}, alpha {alpha:.3f})")
