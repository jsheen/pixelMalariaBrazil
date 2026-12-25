"""Word files of Table 1 (accuracy of the weekly forecasts) and Tables S1 (the methods), S2 (their performance), S3 (AUC by state) and S4 (random search of the transformer's settings).
Reads results/paper: table_accuracy.csv (tables.py), table_last_year.csv (tables_last_year.py), targeting_intervals.csv (figureS9.py), table_counts.csv (tables_counts.py), table_accuracy_intervals.csv (tables_intervals.py);
and results/weekly/dl/tuning/tuning_table.csv (dl/weekly/tuning/compare_tuning.py).
    python src/plots/paper/tables_docx.py       needs python-docx; writes Table1 and TableS1 to TableS4.docx in the paper folder's Tables
"""
import os
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

FONT, SIZE = os.environ.get("TABLE_FONT", "Aptos"), 10
OUT = Path(os.environ.get("PAPER_DIR", Path.home() / "Desktop/pixelMalaria paper")) / "Tables"
T_DIR = Path(__file__).resolve().parents[3] / "results/paper"
T = pd.read_csv(T_DIR / "table_accuracy.csv")
AMAZON, LAST = "Brazilian Amazon", "Last week's cases"


def write(cell, text, bold=False, align="center", size=SIZE):
    for q in cell.paragraphs[1:]:                                          # left over from merging
        q._p.getparent().remove(q._p)
    p = cell.paragraphs[0]; p.alignment = getattr(WD_ALIGN_PARAGRAPH, align.upper())
    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text); r.bold = bold; r.font.size = Pt(size); cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def rule(cell, **edges):
    b = OxmlElement("w:tcBorders")
    for side in ("top", "bottom"):                                        # order set by the schema
        if side in edges:
            e = OxmlElement(f"w:{side}")
            for k, v in (("val", "single"), ("sz", str(edges[side])), ("space", "0"), ("color", "000000")):
                e.set(qn(f"w:{k}"), v)
            b.append(e)
    pr = cell._tc.get_or_add_tcPr(); va = pr.find(qn("w:vAlign"))
    va.addprevious(b) if va is not None else pr.append(b)


def table(name, title, groups, heads, rows, widths, notes, size=SIZE, left=(0,), landscape=False):
    """groups: (label, first column, last column), or none for a single header row; rows: lists of (text, bold); left: left-aligned columns."""
    d = Document(); s = d.styles["Normal"]; s.font.name, s.font.size = FONT, Pt(SIZE); s.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    d.settings.element.find(qn("w:zoom")).set(qn("w:percent"), "100")      # missing in the default template
    sec = d.sections[0]; sec.page_width, sec.page_height = (Inches(11), Inches(8.5)) if landscape else (Inches(8.5), Inches(11)); sec.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT; sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
    p = d.add_paragraph(); a, b = title; p.add_run(a + " ").bold = True; p.add_run(b); p.paragraph_format.space_after = Pt(6); p.paragraph_format.keep_with_next = True
    H = 2 if groups else 1
    t = d.add_table(rows=H + len(rows), cols=len(heads)); t.alignment = WD_TABLE_ALIGNMENT.LEFT; t.autofit = False
    m = OxmlElement("w:tblCellMar")                                         # narrow side margins
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "50"); e.set(qn("w:type"), "dxa"); m.append(e)
    look = t._tbl.tblPr.find(qn("w:tblLook")); look.addprevious(m) if look is not None else t._tbl.tblPr.append(m)
    for c, w in enumerate(widths):
        t.columns[c].width = Inches(w)
        for r in t.rows:
            r.cells[c].width = Inches(w)
    for lab, i, j in groups:
        write(t.cell(0, i).merge(t.cell(0, j)), lab, True, size=size)
    for c, h in enumerate(heads):
        write(t.cell(H - 1, c), h, True, "left" if c in left else "center", size)
    for i, r in enumerate(rows):
        for c, (x, b) in enumerate(r):
            write(t.cell(i + H, c), x, b, "left" if c in left else "center", size)
    n = len(t.rows) - 1
    grouped = {c for _, i, j in groups for c in range(i, j + 1)}
    for c in range(len(heads)):
        if not groups:
            rule(t.cell(0, c), top=12, bottom=6)
        else:
            if c not in grouped:
                rule(t.cell(0, c), top=12)
            rule(t.cell(1, c), bottom=6)
        rule(t.cell(n, c), bottom=12)
    for _, i, _ in groups:
        rule(t.cell(0, i), top=12, bottom=4)
    for r in t.rows:                                                       # no row splits across pages
        r._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for r in t.rows[:-1]:                                                  # short tables stay on one page
        for c in r.cells:
            c.paragraphs[0].paragraph_format.keep_with_next = True
    for r in t.rows[:H]:
        h = OxmlElement("w:tblHeader"); r._tr.get_or_add_trPr().append(h)
    p = d.add_paragraph(); p.paragraph_format.space_before = Pt(6); p.add_run(notes).font.size = Pt(SIZE - 1)
    OUT.mkdir(parents=True, exist_ok=True); d.save(OUT / f"{name}.docx"); print("Wrote", OUT / f"{name}.docx")


def best(values, k):
    top = round(max(v for v in values if pd.notna(v)), k)
    return [("–", False) if pd.isna(v) else (f"{v:.{k}f}", round(v, k) == top) for v in values]


models = ["Transformer", "INLA", "Logistic baseline", LAST]
g = T[T.area == AMAZON].set_index(["set", "model"])
n = {s: g.loc[(s, "INLA")] for s in ("all", "new")}
ly = pd.read_csv(T_DIR / "table_last_year.csv").set_index("set"); ti = pd.read_csv(T_DIR / "targeting_intervals.csv"); ti = ti[ti.budget.isin([0.02, 0.05])].set_index(["setting", "rule", "measure", "budget"]).sort_index()
order = models[:3] + ["Last year's cases", LAST]
acc = [best([ly.loc[s, q] if m.startswith("Last year") else g[q].get((s, m), float("nan")) for m in order], k) for q, k in (("ap", 2), ("auc", 3)) for s in ("all", "new")]


def cell(x, ci=True, sep=" "):
    return f"{x.estimate:.1f}" + (f"{sep}({x.lo95:.0f}–{x.hi95:.0f})" if ci else "")


def share(setting, measure, b, **kw):
    v = [ti.loc[(setting, m, measure, b)] for m in order]; top = (max if measure == "reached" else min)(round(x.estimate, 1) for x in v)
    return [(cell(x, **kw), round(x.estimate, 1) == top) for x in v]


VISITS = [(b, m) for b in (0.02, 0.05) for m in ("reached", "wasted")]
cnt = pd.read_csv(T_DIR / "table_counts.csv").set_index("model")
log = [(f"{cnt.log[m]:.3f}\n({cnt.log_lo[m]:.3f}–{cnt.log_hi[m]:.3f})", cnt.log[m] == cnt.log.min()) if m in cnt.index else ("–", False) for m in order]
iv = pd.read_csv(T_DIR / "table_accuracy_intervals.csv").set_index(["measure", "model"])
ci = lambda q, m, k: f"{iv.estimate[q, m]:.{k}f} ({iv.lo95[q, m]:.{k}f}–{iv.hi95[q, m]:.{k}f})"  # noqa: E731
cols = [[(ci(q, m, k), m == max(order, key=lambda x: iv.estimate[q, x])) for m in order] for q, k in (("ap", 2), ("auc", 3))]
inf = pd.read_csv(T_DIR / "table_information.csv").set_index("model"); un = lambda m, k=0: f"{inf.estimate[m]:.{k}f} ({inf.lo95[m]:.{k}f}–{inf.hi95[m]:.{k}f})"  # noqa: E731
cols.append([(un(m), m == "Transformer") if m in inf.index else ("–", False) for m in order])
gain = lambda q, k: ", ".join(f"{ci(q, 'Transformer - ' + m, k)} over {t}" for m, t in (("INLA", "INLA"), ("Logistic baseline", "the logistic baseline")))  # noqa: E731
table("Table1", ("Table 1.", "Accuracy of the weekly malaria forecasts in 2024, Brazilian Amazon."), [], ["Model", "Average precision\n(95% interval)", "AUC\n(95% interval)", "Uncertainty removed, %\n(95% interval)"],
      [[(q, False)] + [c[i] for c in cols] for i, q in enumerate(order)], [1.4, 1.65, 1.75, 1.7],
      f"Forecasts of whether a locality has at least one case in a given week, for 2024, which was not used to fit the models: {int(n['all'].locality_weeks):,} locality-weeks ({int(n['all'].with_cases):,}, {n['all'].with_cases / n['all'].locality_weeks:.1%}, with cases). "
      f"A random ranking has an average precision of {n['all'].with_cases / n['all'].locality_weeks:.2f} and an AUC of 0.5. All use final case counts as inputs. 95% intervals are from 1,000 resamples of the 190 municipalities, the same for every model, so intervals can overlap even when the "
      f"difference is clear. Gain of the transformer (95% interval): average precision {gain('ap', 2)}; AUC {gain('auc', 3)}; uncertainty removed {un("Transformer - INLA", 1)} percentage points over INLA and {un("Transformer - Logistic baseline", 1)} over the logistic baseline. "
      "Uncertainty removed: share of the entropy explained, that is, how much lower the average log loss of the predicted probability of any case is than when every locality-week is given the average rate of 2023 (5.2%); 0% is no better than that rate and 100% is certainty. "
      "–: gives a ranking, not a probability. "
      "Logistic baseline: regression on the locality's total cases in the past 52 weeks and cases within 10 km in the past 4 weeks, fitted to 2023. Last year's and last week's cases: ranking by that number alone. "
      "AUC: area under the receiver operating characteristic curve; INLA: integrated nested Laplace approximation. Bold: highest value in each column. "
      "Methods: Table S1. New outbreaks and cases reached: Table S2. By state: Table S3.")

three = models[:3]; a = T.set_index(["set", "area", "model"])
areas = [AMAZON] + [x for x in sorted(T.area.unique()) if x not in (AMAZON, "Maranhão", "Tocantins")]
rows = []
for x in areas:
    r = [("All" if x == AMAZON else x, False)]
    for s in ("all", "new"):
        q = a.loc[(s, x, "INLA")]
        r += [(f"{int(q.with_cases):,} ({q.with_cases / q.locality_weeks:.1%})", False)] + best([a.auc[(s, x, m)] for m in three], 3)
    rows.append(r)
short = ["With cases", "Transformer", "INLA", "Logistic"]
plain = lambda *x: [(v, False) for v in x]  # noqa: E731
table("TableS1", ("Table S1.", "Methods compared for ranking localities each week."), [], ["Method", "Type", "Inputs", "Predicts", "Effects of inputs"], [
    plain("Transformer", "Deep learning model for time series, with a hurdle negative binomial outcome", "Weekly cases in the locality and other inputs over the previous 104 weeks; cases within 10 km; forest, mining, climate, population, roads and protected areas; learned locality and state effects", "Number of cases", "Indirect: permutation importance"),
    plain("INLA", "Bayesian regression with a type 2 zero-inflated negative binomial outcome and BYM2 spatial effects", "Cases in the locality last week and on average over 52 weeks; cases within 10 km; forest, mining, climate, population, roads and protected areas; season; locality effects", "Number of cases", "Direct: rate ratios with 95% credible intervals"),
    plain("Logistic baseline", "Logistic regression", "Total cases in the locality over 52 weeks; cases within 10 km over 4 weeks", "Whether there is any case", "Direct: odds ratios"),
    plain("Last year's cases", "Ranking, no model", "Total cases in the locality in 2023", "–", "–"),
    plain(LAST, "Ranking, no model", "Cases in the locality last week", "–", "–")],
    [0.95, 1.45, 2.3, 0.8, 1.0], "The transformer and INLA were fitted to weekly data up to 2023, the logistic baseline to 2023 only. INLA: integrated nested Laplace approximation; BYM2: a spatial random effects model.", size=9, left=range(5))

full = [share(a_, m, b, sep="\n") for a_ in ("at the time", "final counts") for b, m in VISITS]
table("TableS2", ("Table S2.", "Performance of the methods in 2024, Brazilian Amazon."), [("Average precision", 1, 2), ("AUC", 3, 4), ("Visiting 2%, data at the time", 6, 7), ("Visiting 5%, data at the time", 8, 9), ("Visiting 2%, final counts", 10, 11), ("Visiting 5%, final counts", 12, 13)],
      ["Method", "All", "New", "All", "New", "Log score", *["Cases reached (%)", "Visits finding no cases (%)"] * 4],
      [[(q, False)] + [c[i] for c in acc + [log] + full] for i, q in enumerate(order)], [1.12, 0.42, 0.42, 0.48, 0.48, 0.88] + [0.63, 0.67] * 4,
      f"Average precision and AUC (area under the receiver operating characteristic curve): whether a locality has at least one case in a given week, with final case counts as inputs. All: {int(n['all'].locality_weeks):,} locality-weeks; "
      f"New: new outbreaks, the {int(n['new'].locality_weeks):,} of weeks 5–52 with no cases in the locality in the previous 4 weeks, where last week's cases are always zero. Log score: mean of −ln(probability the model gave to the number of cases observed) over all locality-weeks, for the two models that give such probabilities; lower is better. Visiting 2% or 5%: the 305 or 762 localities ranked highest are visited each week; "
      "95% intervals in brackets are from 1,000 resamples of the 190 municipalities, and can overlap even when one method is better in nearly every resample. Data at the time: case reports entered by each Monday, with an adjustment for late "
      "reports in the first three methods. Bold: best value in each column.", size=8.5, landscape=True)
table("TableS3", ("Table S3.", "AUC of the weekly malaria forecasts in 2024, by state."), [("All localities", 1, 4), ("New outbreaks", 5, 8)], ["Area"] + short * 2, rows,
      [0.9, 0.98, 0.82, 0.48, 0.6, 0.9, 0.82, 0.48, 0.6],
      "AUC (area under the receiver operating characteristic curve) for whether a locality has at least one case in a given week, over all locality-weeks of 2024 and over new outbreaks (weeks 5–52, no cases in the "
      "locality in the previous 4 weeks). With cases: number and share of locality-weeks with cases. Logistic: regression on the locality's own cases in the past 52 weeks and cases within 10 km in the past 4 weeks, fitted to 2023. "
      "All use final case counts as inputs. Bold: highest AUC in each row and group. States are listed only if they had enough cases: Maranhão had 7 locality-weeks with cases and Tocantins none; both are included in "
      "All, the whole Brazilian Amazon. Because each AUC compares localities within one area, the value for the whole Amazon is not an average of the states.", size=9)

tu = pd.read_csv(T_DIR.parent / "weekly/dl/tuning/tuning_table.csv"); assert len(tu) == 20 and tu.val_nll.is_monotonic_increasing
num = lambda v: f"{v:.6f}".rstrip("0").rstrip("."); sg = lambda v: f"{1000 * v:.2f}".replace("-", "−").replace("−0.00", "0.00")  # noqa: E731
rows = [[(x, u.config == 0) for x in ("Current" if u.config == 0 else str(int(u.config)), num(u.lr), num(u.weight_decay), num(u.dropout) if u.dropout else "0", str(int(u.d)), str(int(u.layers)), str(int(u.loc_dim)),
          str(int(u.window)), f"{int(u.parameters):,}", f"{u.val_nll:.4f} ({u.seed_sd:.4f})", "–" if u.config == 0 else f"{sg(u.difference)} ({sg(u.lo95)} to {sg(u.hi95)})",
          "–" if u.config == 0 else f"{int(u.seeds_better)} of 3", f"{100 * u.val_capture5:.1f}")] for u in tu.itertuples()]
table("TableS4", ("Table S4.", "Random search of the weekly transformer's settings, scored on 2023."), [],
      ["Setting", "Learning rate", "Weight decay", "Dropout", "Numbers per week", "Layers", "Numbers per locality", "Weeks of history", "Parameters", "Loss, mean (SD)", "Difference in loss × 1,000 (95% interval)", "Seeds better", "Cases reached (%)"],
      rows, [0.6, 0.66, 0.68, 0.6, 0.62, 0.5, 0.62, 0.58, 0.75, 1.0, 1.25, 0.54, 0.6],
      "The 20 settings are the one in use (Current, bold) and 19 drawn at random before any run: learning rate from 0.0001 to 0.003 and weight decay from 0.00001 to 0.1 (log scale), dropout 0 to 0.3, 32, 64 or 128 numbers per week, 2 to 4 layers, 4 to 32 numbers per locality, "
      "and 52 or 104 weeks of history. Each was trained with 3 random seeds on 2006–2022 and scored on 2023, with training stopped after 3 passes without improvement (at most 20 passes); 2024 was not used. Rows are in order of loss. Loss: mean negative log-likelihood of the number of cases per locality-week, "
      "averaged over the seeds (SD: between seeds); lower is better. Difference: from the current setting, negative if better; 95% intervals from 1,000 resamples of the municipalities. Seeds better: seeds with a lower loss than the current setting with the same seed. "
      "Cases reached: share of 2023 cases in the 5% of localities ranked highest each week. Rule set before the search: change the setting only if the one with the lowest loss had an interval entirely below zero and a lower loss with all 3 seeds. None did, so the current setting was kept. "
      "The search was done after the current model had been tested on 2024. Not varied: 4 attention heads, 4,096 locality-weeks per batch.", size=8.5, landscape=True)
