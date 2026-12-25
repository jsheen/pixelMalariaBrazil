"""Numbers for Table 1, Table S2 and Table S3: accuracy of the weekly forecasts in 2024 (final case counts as inputs), as in figureS10.py.
    python3 src/plots/paper/tables.py       writes results/paper/table_accuracy.csv; the Word files are made by tables_docx.py
Average precision and AUC pooled over locality-weeks: whether a locality has at least one case that week, for all locality-weeks
and for new outbreaks (no cases in the locality in the previous 4 weeks); the whole Amazon and each state.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import forecast_performance as P
from common import *  # noqa: F401,F403

UF = {"12": "Acre", "16": "Amapá", "13": "Amazonas", "21": "Maranhão", "51": "Mato Grosso", "15": "Pará", "11": "Rondônia", "14": "Roraima", "17": "Tocantins"}
data, common = P.weekly_2024(); bases = P.W.baseline(common)
C = data[P.INLA]["cases"]; c = C.to_numpy(); new = P.W.new_outbreak_mask(C)
uf = pd.Series(C.index.astype(str)).str[:2].map(UF).to_numpy(); assert not pd.isna(uf).any()
rows = []
for which in ("all", "new"):
    keep = np.asarray(new) if which == "new" else ~np.isnan(c)
    sc = {m: d["expected"].reindex(index=C.index, columns=C.columns).to_numpy() for m, d in data.items()}
    for nm, b in bases[which].items():
        sc["Logistic baseline" if nm.startswith("log") else P.LAST] = b.reindex(index=C.index, columns=C.columns).to_numpy()
    for area in ("Brazilian Amazon", *sorted(set(uf))):
        k = keep & ((uf == area)[:, None] if area != "Brazilian Amazon" else True)
        y = c[k] > 0
        for m, s in sc.items():
            ok = 0 < y.sum() < y.size
            rows.append((which, area, m, k.any(1).sum(), y.size, y.sum(), int(c[k].sum()), average_precision_score(y, s[k]) if ok else np.nan, roc_auc_score(y, s[k]) if ok else np.nan))
T = pd.DataFrame(rows, columns=["set", "area", "model", "localities", "locality_weeks", "with_cases", "cases", "ap", "auc"])
T.to_csv(OUT / "table_accuracy.csv", index=False)
print(T.round(3).to_string())
