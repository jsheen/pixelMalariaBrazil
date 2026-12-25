"""Figure S5: Figure 2 for the monthly models: drivers (A, B) and fit for the whole Amazon (C).
    python3 src/plots/paper/figureS5.py
"""
from figure2 import ENV, H, MOVES, W, effects, enlarge, letter, moves
from fits import key, total
from common import *  # noqa: F401,F403

FILE = ROOT / "results/holdout_2km/train2023_zinb2_nb10/caselags/mining/All_locality.csv"
CASES_M = [("log_cases_lag1", "Own cases, last month"), ("log_cases_m12", "Own mean cases, 12 months"), ("zero_lag1", "No own cases last month"),
           ("z_nb10_log_lag1", "Cases within 10 km, last month"), ("z_nb10_change", "Change in cases within 10 km")]
ENV_M = [(t.replace("52wk", "12mo"), lab) for t, lab in ENV]
MOVES_M = MOVES | {"cases_early": "Own cases,\n2–24 months before", "cases_last": "Own cases,\nlast month"}
fig = plt.figure(figsize=(W * MM, H * MM))
box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])  # noqa: E731
moves(box(34, 75, 41, 78), ROOT / "app/data/explain_dl_mining.js", MOVES_M); effects(box(127, 75, 44, 78), FILE, CASES_M, ENV_M, xlim=(0.68, 2.35))
total(box(17, 12, 179, 45), "monthly")
for a, x, y in (("A", 1, 154), ("B", 79, 154), ("C", 1, 58)):
    letter(fig, a, x, y)
key(fig, 0.5, 162.5 / H, fs=9.6)
for line in fig.legends[0].get_lines():
    line.set_linewidth(2.4)
enlarge(fig)
save(fig, "Figs/Supplementary", "FigureS5")
