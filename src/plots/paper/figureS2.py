"""Figure S2: how the weekly transformer turns one locality's past into a forecast (schematic; example counts are made up).
    python3 src/plots/paper/figureS2.py
Drawn from dl/model.py, dl/weekly/train_weekly.py and the fitted run results/weekly/dl/train2023_mining_nb10_4wk (window 104, 3 layers of 4 heads,
64 numbers per week, 16 per locality; last network 80 -> 64 -> 2).
"""
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import MM, ORANGE, plt, save

W, H = 180, 154
RED, PINK, GREEN, SLATE, DARK, SOFT, LINE = "#b5123e", "#d9708a", "#1b7f5c", "#5b6b7a", "#2b2b2b", "#555555", "#9a9a9a"
fig = plt.figure(figsize=(W * MM, H * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")
placed = []
tint = lambda c, k: tuple(1 - k * (1 - v) for v in to_rgb(c))  # noqa: E731


def box(x, y, w, h, fc, ec="none", r=1.2, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, **kw)); return x, y, w, h


def write(x, y, t, inside=None, **kw):
    a = ax.text(x, y, t, **{"fontsize": 8.4, "va": "center", "ha": "center", "linespacing": 1.3, "color": DARK, **kw})
    placed.append((a, inside or (0, 0, W, H)))


def arrow(a, b, c=LINE, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_width=1.7,head_length=3", lw=1.3, color=c, shrinkA=0, shrinkB=0, **kw))


def step(y, n, head, text, size, dy=0):
    write(2, y, f"{n}", ha="left", fontsize=17, weight="bold", color=ORANGE); write(9, y, head, ha="left", fontsize=9.6, weight="bold")
    if text:
        write(2, y - 5, text, ha="left", va="top", fontsize=8, color=SOFT)
    write(2, y - 5 - dy, size, ha="left", va="top", fontsize=8, weight="bold", color=DARK)


# 1: the weeks it reads
CW, TOP, RH = 12.5, 133, 7
cols = [(66, "104", 0), (80, "103", 2), (94, "102", 1), (116, "3", 3), (130, "2", 0), (144, "1", 4)]; TX = 164.5
rows = [("Cases in the locality", RED), ("Cases within 10 km", PINK), ("Surroundings, climate", GREEN), ("Week of year, state", SLATE)]
step(TOP + 11, 1, "Inputs: one locality", "", "105 × 26")
write(105, TOP + 16.5, "Weeks ago", fontsize=8.4, color=SOFT); write(TX, TOP + 14.2, "Week to\npredict", weight="bold", color=ORANGE)
for x, lab, n in cols:
    write(x, TOP + 11, lab, weight="bold")
for i, (lab, c) in enumerate(rows):
    y = TOP - i * RH; write(56.5, y + RH / 2, lab, ha="right", color=c, weight="bold", fontsize=8.2)
    for x, _, n in cols:
        b = box(x - CW / 2, y + 0.5, CW, RH - 1, tint(c, 0.8 if i == 0 else 0.45), r=0.8)
        if i == 0:
            write(x, y + RH / 2, str(n), b, color="white", weight="bold")
    write(105, y + RH / 2, "…", fontsize=11, color=SOFT)
    b = box(TX - CW / 2, y + 0.5, CW, RH - 1, "white" if i == 0 else tint(c, 0.45), r=0.8, ec=ORANGE if i == 0 else "none", lw=1.3)
    if i == 0:
        write(TX, y + RH / 2, "?", b, color=ORANGE, weight="bold", fontsize=10)
low = TOP - 3 * RH

# 2: embedding: each week becomes 64 numbers (6 drawn, shades arbitrary)
EY, EH = 98.5, 6
step(EY + EH + 4, 2, "Embedding", "Each week becomes a\nlist of 64 learned numbers", "105 × 64\n12,416 parameters", 7.7)
shade = [(3, 7, 2, 5, 8, 4), (6, 2, 5, 8, 3, 7), (2, 5, 7, 3, 6, 8), (8, 4, 3, 6, 2, 5), (4, 8, 6, 2, 7, 3), (7, 3, 8, 5, 4, 2), (5, 6, 2, 7, 3, 8)]
for x, v in zip([c[0] for c in cols] + [TX], shade):
    arrow((x, low - 0.3), (x, EY + EH + 0.6))
    for k, u in enumerate(v):
        ax.add_patch(plt.Rectangle((x - CW / 2 + k * CW / 6, EY), CW / 6, EH, fc=tint(ORANGE, u / 9), ec="white", lw=0.8))
write(105, EY + EH / 2, "…", fontsize=11, color=SOFT)

# 3: the three transformer layers, as rows of nodes (one per week) with every week linked to every other
AY, AH, GAP = 50.5, 38, 9.4
step(AY + AH - 4, 3, "Transformer", "3 layers. In each, every\nweek draws on the other\nweeks that matter most\n(attention)", "105 × 64 in every layer\n4 attention heads\n256 feed-forward units\n150,080 parameters", 14.9)
box(58, AY, 116, AH, tint(ORANGE, 0.12))
xs = [c[0] for c in cols] + [TX]; ys = [AY + AH - 4.9 - GAP * k for k in range(4)]
for x in xs:
    arrow((x, EY - 0.4), (x, AY + AH + 0.5))
for k in range(3):
    for a in xs:
        for b_ in xs:
            hot = b_ == TX
            ax.plot([a, b_], [ys[k], ys[k + 1]], color=ORANGE, lw=0.9 if hot else 0.45, alpha=0.85 if hot else 0.35, zorder=2)
    write(56.5, (ys[k] + ys[k + 1]) / 2, f"Layer {k + 1}", ha="right", color=ORANGE, weight="bold", fontsize=8.2)
for k, y in enumerate(ys):
    ax.scatter(xs[:-1], [y] * 6, s=26, color=DARK, zorder=5); ax.scatter([TX], [y], s=42, color=ORANGE, ec=DARK, lw=0.9, zorder=5)
    ax.scatter([103.2, 105, 106.8], [y] * 3, s=3.5, color=DARK, zorder=6)

# 4: summary, locality profile, small network, outputs
CY, CH = 6, 30; MID = CY + CH / 2; UP, DOWN = CY + 23.25, CY + 6.75
step(CY + CH - 1, 4, "Prediction", "A small neural network\ncombines the summary\nwith the locality's own\nembedding", "(64 + 16) → 64 → 2\n5,315 parameters", 14.9)
for head, t, c, y in (("Summary of history", "What the past weeks\nsay about this week", ORANGE, CY + 16.5), ("Locality embedding", "What stays the same\nabout this place", SLATE, CY)):
    b = box(58, y, 33, 13.5, tint(c, 0.14)); write(74.5, y + 10.5, head, b, weight="bold", color=c, fontsize=8.4); write(74.5, y + 4.8, t, b, fontsize=7.8)
bend = CY + CH + 7.5                                                      # the last node of the week to predict becomes the summary
ax.plot([TX, TX, 74.5], [ys[3] - 1.2, bend, bend], color=LINE, lw=1.3, zorder=3, solid_joinstyle="round"); arrow((74.5, bend), (74.5, CY + CH + 0.6))
HX = 103; hidden = [MID + d for d in (-10, -5, 0, 5, 10)]
for h in hidden:
    for y in (UP, DOWN):
        ax.plot([91.2, HX], [y, h], color=LINE, lw=0.7); ax.plot([HX, 114.8], [h, y], color=LINE, lw=0.7)
ax.scatter([HX] * 5, hidden, s=30, color=DARK, zorder=5); write(HX, CY - 2.5, "Hidden layer", fontsize=7.8, color=SOFT)
for t, y in (("Chance of\nno cases", UP), ("Number of cases,\nif there are any", DOWN)):
    b = box(115, y - 6.75, 28, 13.5, tint(DARK, 0.1)); write(129, y, t, b, fontsize=8.2)
arrow((143.6, MID), (149.6, MID))
b = box(150, CY + 5, 28.5, 20, DARK); write(164.25, CY + 19, "Predicted cases", b, weight="bold", color="white", fontsize=8.8); write(164.25, CY + 10.8, "Used to rank the\nlocalities each week", b, color="white", fontsize=7.6)

write(74.5, CY - 2.5, "243,568 parameters", fontsize=8, weight="bold")
write(2, CY - 2.5, "Whole network: 411,379 parameters", ha="left", fontsize=8, weight="bold", color=ORANGE)
fig.canvas.draw(); inv = ax.transData.inverted()
for t, (x, y, w, h) in placed:
    e = t.get_window_extent().transformed(inv)
    if e.x1 > x + w or e.x0 < x or e.y0 < y or e.y1 > y + h:
        print(f"DOES NOT FIT: {t.get_text()[:40]!r}")
save(fig, "Figs/Supplementary", "FigureS2")
