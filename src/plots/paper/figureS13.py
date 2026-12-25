"""Figure S13: the private page's Compare tab. Differences in the share of cases reached between ways of choosing localities (weekly A, B; monthly C, D),
what the late-report adjustment adds (E) and how much its uncertainty changes the list (F).   python3 src/plots/paper/figureS13.py
Input: app/data/weekly/compare_mining.js (bootstrap over the 190 municipalities, 2,000 resamples; 50 draws of the late reports).
"""
import json

import numpy as np

from common import *  # noqa: F401,F403

M = json.loads((ROOT / "app/data/weekly/compare_mining.js").read_text().split("=", 1)[1].strip().rstrip(";"))
PAIR = {("T", "I"): ("Transformer − INLA", "#1b8a5a"), ("T", "L"): ("Transformer − last period's cases", ORANGE), ("I", "L"): ("INLA − last period's cases", BLUE)}
kind = lambda s: "T" if s.startswith("Transformer") else "I" if s.startswith("INLA") else "L" if "last" in s.lower() and "Blend" not in s else "?"  # noqa: E731
FS, W, H = 9, 180, 206
fig = plt.figure(figsize=(W * MM, H * MM))


def panel(x, y, let, title, ylab):
    ax = fig.add_axes([x / W, y / H, 70 / W, 44 / H]); ax.set_xlim(0, 20); ax.set_xticks(range(0, 21, 5)); ax.tick_params(labelsize=FS - 0.6); ax.set_axisbelow(True)
    ax.set_xlabel("Top-ranked localities visited (%)", fontsize=FS); ax.set_ylabel(ylab, fontsize=FS); ax.text(0, 1.03, title, transform=ax.transAxes, fontsize=FS, color="#555", va="bottom")
    fig.text((x - 14) / W, (y + 45) / H, let, fontsize=14, weight="bold", va="bottom")
    return ax


def line(ax, d, c, k=100, est="est", lo="lo", hi="hi", **kw):
    b = 100 * np.array(d["budget"]); q = b <= 20
    ax.fill_between(b[q], k * np.array(d[lo], float)[q], k * np.array(d[hi], float)[q], color=c, alpha=0.18, lw=0); ax.plot(b[q], k * np.array(d[est], float)[q], color=c, lw=1.7, marker="o", ms=3, **kw)


for let, x, y, src, mode, title in (("A", 16, 148, M["modes"], "realtime", "Weekly, data available at the time"), ("B", 107, 148, M["modes"], "hindsight", "Weekly, final case counts"),
                                    ("C", 16, 85, M["monthly"], "realtime", "Monthly, data available at the time"), ("D", 107, 85, M["monthly"], "hindsight", "Monthly, final case counts")):
    ax = panel(x, y, let, title, "Difference in cases\nreached (points)"); ax.axhline(0, color="black", lw=0.9)
    for p, d in src[mode]["share_diff"].items():
        a, b = p.split(" - "); k = (kind(a), kind(b))
        if k in PAIR:
            line(ax, d, PAIR[k][1]); i = d["budget"].index(0.05); print(title, "|", PAIR[k][0], [round(100 * d[v][i], 1) for v in ("est", "lo", "hi")])
    ax.set_ylim(*((-5, 62) if let == "A" else (-5, 28)))
E_ = panel(16, 12, "E", "Weekly, gain from adjusting for late reports", "Difference in cases\nreached (points)"); E_.axhline(0, color="black", lw=0.9)
F_ = panel(107, 12, "F", "Weekly, 50 draws of the late reports", "Localities in common with\nthe list used (%)"); F_.set_ylim(0, 103)
for m, c in (("INLA", BLUE), ("Transformer", ORANGE)):
    d = M["modes"]["realtime"]["share_diff"][f"{m} + nowcast - {m}, no nowcast"]; line(E_, d, c); i = d["budget"].index(0.05); print("adjustment", m, [round(100 * d[v][i], 1) for v in ("est", "lo", "hi")])
    d = M["nowcast"]["models"][f"{m} + nowcast"]; line(F_, d, c, est="overlap_med", lo="overlap_lo", hi="overlap_hi"); print("overlap", m, [round(100 * d[v][i], 1) for v in ("overlap_med", "overlap_lo", "overlap_hi")])
H1 = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=3.5) for _, c in PAIR.values()]
fig.legend(H1, [n for n, _ in PAIR.values()], loc="center", bbox_to_anchor=(0.5, 202 / H), ncol=3, fontsize=FS, frameon=False, handlelength=1.6, columnspacing=1.6)
fig.legend([plt.Line2D([], [], color=c, lw=2, marker="o", ms=3.5) for c in (ORANGE, BLUE)], ["Transformer", "INLA"], loc="center", bbox_to_anchor=(0.5, 68 / H), ncol=2, fontsize=FS, frameon=False, handlelength=1.6)
save(fig, "Figs/Supplementary", "FigureS13")
