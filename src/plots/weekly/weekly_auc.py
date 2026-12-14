# =================================================================
# Per-week discrimination (AUC) of the weekly locality models, 2024 hold-out.
#
# Two measures, for each model:
#   all          every locality each week; label = 1 if it has >= 1 case.
#                Dominated by the stable spatial ordering (which localities
#                have malaria at all), so it sits high and varies little.
#   new-outbreak only localities with zero cases in the preceding LOOKBACK
#                weeks; label = 1 if a case appears this week. Measures
#                whether the model anticipates where transmission appears,
#                which is what the targeting rule needs. Starts at week
#                LOOKBACK + 1, since the file holds 2024 only.
#
# Score is the predicted `expected` count. AUC is the tie-corrected
# Mann-Whitney statistic. Both models are scored on the localities they
# share, so the two columns are comparable.
#
# Writes results/weekly/auc_2024.csv (one row per model, measure and week)
# and prints a summary. Reads only hold-out predictions; no refits.
# =================================================================
import csv
import gzip
import os
from collections import defaultdict

LOOKBACKS = (4, 8)          # weeks of required quiet before a "new outbreak"
RES = os.environ.get("RES_ROOT", "results")
MODELS = {
    "INLA zinb2+nb": f"{RES}/weekly/holdout_2km/train2023_fixrho_zinb2_nb10_4wk/holdout_2024/All_predictions.csv.gz",
    "transformer+nb": f"{RES}/weekly/dl/train2023_mining_nb10_4wk/holdout_2024/All_predictions.csv.gz",
}
OUT = f"{RES}/weekly/auc_2024.csv"


def load(path):
    """(unique_id, week) -> (expected, cases)"""
    d = {}
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            d[(r["unique_id"], int(r["week"]))] = (float(r["expected"]), float(r["cases"]))
    return d


def auc(rows):
    """Tie-corrected Mann-Whitney AUC; rows = [(score, label)]. None if one class is empty."""
    rows = sorted(rows, key=lambda t: t[0])
    n = len(rows)
    npos = sum(l for _, l in rows)
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return None
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and rows[j + 1][0] == rows[i][0]:
            j += 1
        rank = (i + j) / 2 + 1                       # average rank of the tied block
        rank_sum += rank * sum(l for _, l in rows[i:j + 1])
        i = j + 1
    return (rank_sum - npos * (npos + 1) / 2) / (npos * nneg)


def summarise(name, measure, per_week, rows_out):
    vals = [a for _, a, _, _ in per_week]
    if not vals:
        return
    s = sorted(vals)
    npos = sum(p for _, _, p, _ in per_week)
    n = sum(k for _, _, _, k in per_week)
    print(f"{name:>16} {measure:>16}  weeks {len(vals):>3}  "
          f"mean {sum(vals) / len(vals):.4f}  median {s[len(s) // 2]:.4f}  "
          f"min {s[0]:.4f}  max {s[-1]:.4f}  "
          f"positives {npos}/{n} ({100 * npos / n:.2f}%)")
    for wk, a, p, k in per_week:
        rows_out.append({"model": name, "measure": measure, "week": wk,
                         "auc": f"{a:.6f}", "positives": p, "localities": k})


def main():
    data = {m: load(p) for m, p in MODELS.items()}
    ids = [set(uid for uid, _ in d) for d in data.values()]
    common = set.intersection(*ids)
    for m, s in zip(data, ids):
        if len(s) != len(common):
            print(f"note: {m} has {len(s)} localities; {len(common)} shared, scoring those")
    weeks = sorted({wk for _, wk in next(iter(data.values()))})

    rows_out = []
    for name, d in data.items():
        per_week = []
        for wk in weeks:
            rows = [(d[(uid, wk)][0], 1 if d[(uid, wk)][1] > 0 else 0)
                    for uid in common if (uid, wk) in d]
            a = auc(rows)
            if a is not None:
                per_week.append((wk, a, sum(l for _, l in rows), len(rows)))
        summarise(name, "all", per_week, rows_out)

        for lb in LOOKBACKS:
            per_week = []
            for wk in weeks:
                if wk - lb < min(weeks):
                    continue                          # not enough history in this file
                rows = []
                for uid in common:
                    if (uid, wk) not in d:
                        continue
                    prior = [d[(uid, w)][1] for w in range(wk - lb, wk) if (uid, w) in d]
                    if len(prior) < lb or any(c > 0 for c in prior):
                        continue                      # not quiet for the full lookback
                    e, c = d[(uid, wk)]
                    rows.append((e, 1 if c > 0 else 0))
                a = auc(rows)
                if a is not None:
                    per_week.append((wk, a, sum(l for _, l in rows), len(rows)))
            summarise(name, f"new-outbreak {lb}wk", per_week, rows_out)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "measure", "week", "auc", "positives", "localities"])
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nWrote {OUT} ({len(rows_out)} rows)")


if __name__ == "__main__":
    main()
