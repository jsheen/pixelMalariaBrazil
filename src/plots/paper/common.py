"""Shared style and paths for the paper's figures (src/plots/paper/). Run the scripts from anywhere."""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
for p in ("analysis", "src/plots/weekly"):
    sys.path.insert(0, str(ROOT / p))
PAPER = Path(os.environ.get("PAPER_DIR", Path.home() / "Desktop/pixelMalaria paper"))
OUT = ROOT / "results/paper"                      # tables behind the figures (stay local)
BLUE, ORANGE, GREY, TEXT, GRID = "#257de0", "#f47230", "#777777", "#191919", "#e5e5e5"
MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "text.color": TEXT})


def title(ax, letter, text=""):
    ax.set_title(text, loc="left", y=1.0, pad=5)
    ax.annotate(letter.upper(), (0, 1), xytext=(-20, 6), xycoords="axes fraction", textcoords="offset points",
                fontsize=9, weight="bold", va="bottom", annotation_clip=False)


def save(fig, folder, name):
    """PNG in `folder` (Figs/Main or Figs/Supplementary); PDF in Figs/PDF, which holds every figure's PDF."""
    for d, ext in ((PAPER / folder, "png"), (PAPER / "Figs/PDF", "pdf")):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.{ext}", dpi=450)
        print("Wrote", d / f"{name}.{ext}")
