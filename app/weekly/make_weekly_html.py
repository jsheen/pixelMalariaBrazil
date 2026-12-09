"""Make app/weekly.html from app/index.html: the same page, tabs and sections, by epi week instead of month.

    python app/weekly/make_weekly_html.py

index.html is read, never changed. Re-run after changing it, so the two pages stay alike. The weekly data are in
app/data/weekly/ (app/weekly/prepare_weekly_page.py) and app/data/mining_weekly.js; the files that don't depend on the
time unit (states, municipalities, areas, coverage, history, satellite data delays) are the monthly page's.

What changes: periods are the 52 epi weeks of the year (PER = 52, arrays indexed locality * 52 + week - 1); the plan is
made on the week's Monday with last week's cases as entered by then (plus the nowcast) and scored on the cases notified
from that Monday to the following Sunday; the by-period charts are lines; wording says week for month. Each edit must
match index.html exactly (count checked), so a change there that breaks one stops this script instead of slipping through.
"""
import re
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
SRC, DST = APP / "index.html", APP / "weekly.html"


def sub(s, old, new, count=1):
    n = s.count(old)
    if n != count:
        raise SystemExit(f"Expected {count} of {old[:90]!r}, found {n}")
    return s.replace(old, new)


def region(s, start, end, new):
    """Replace from start up to (not including) end."""
    a = s.index(start); b = s.index(end, a)
    return s[:a] + new + s[b:]


def wording(s):
    """month -> week, outside the parts that are about months (satellite data delays, coverage)."""
    keep = []

    def hide(a, b):
        nonlocal s
        i = s.index(a); j = s.index(b, i)
        keep.append(s[i:j]); s = s[:i] + f"\x00{len(keep) - 1}\x00" + s[j:]
    hide('<h1 style="margin-top:28px">Satellite data', '<div id="compare">')
    hide("// satellite inputs: share of MapBiomas", "document.querySelectorAll(\"#mainTabs button\")")
    hide('<div id="coverage">', '<div id="delays">')
    for a, b in [("Last month's", "Last week's"), ("last month's", "last week's"), ("Last month", "Last week"),
                 ("last month", "last week"), ("This month", "This week"), ("this month", "this week"),
                 ("Each month", "Each week"), ("each month", "each week"), ("per month", "per week"), ("a month", "a week"),
                 ("locality-months", "locality-weeks"), ("Locality-months", "Locality-weeks"), ("the month before", "the week before"),
                 ("next month", "next week"), ("past 12 months", "past 52 weeks"), ("previous 12 months", "previous 52 weeks"),
                 ("the 12 months before", "the 52 weeks before"), ("12-month mean", "52-week mean"),
                 ("Mean cases, past 12 months", "Mean cases, past 52 weeks"), ("Compare months", "Compare weeks"),
                 ("compare months", "compare weeks"), ("by month", "by week"), ("Month detected", "Week detected"),
                 ("every month of", "every week of"), ("calendar month's cases", "epi week's cases"),
                 ("month of year", "week of year"), ("Month of year", "Week of year"), ("that month", "that week"),
                 ("and months kept together", "and weeks kept together")]:
        s = s.replace(a, b)
    for k, v in enumerate(keep):
        s = s.replace(f"\x00{k}\x00", v)
    return s


ADAPTER = r'''"use strict";
// ---- weekly page (app/weekly/make_weekly_html.py): sparse arrays out, the year's epi weeks, mining by week ----
(function () {
  const un = o => { if (!o || typeof o !== "object") return o;
    if (Array.isArray(o)) { for (let k = 0; k < o.length; k++) o[k] = un(o[k]); return o; }
    if ("sparse" in o && Array.isArray(o.j)) { const a = new Array(o.sparse).fill(o.fill === undefined ? 0 : o.fill);
      o.j.forEach((j, k) => a[j] = o.v[k]); (o.nulls || []).forEach(j => a[j] = null); return a; }
    for (const k of Object.keys(o)) o[k] = un(o[k]); return o; };
  ["APP_DATA", "REALTIME", "REALTIME_MINING"].forEach(k => un(window[k]));
  const W = window.MINING_WEEKLY;   // the monthly page's MINING, with m = epi week and t = global week
  if (W) window.MINING = { year: W.year, t0: W.t0, i: W.i, y: W.y, m: W.w, t: W.t, ill: W.ill, n: W.n, ha: W.ha, pub: W.pub, g: W.g };
})();
const PER = window.APP_DATA ? APP_DATA.per : 52;
const dShort = s => new Date(s + "T00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
const addDays = (s, n) => { const d = new Date(s + "T00:00Z"); d.setUTCDate(d.getUTCDate() + n); return d.toISOString().slice(0, 10); };
const wkDates = k => { const w = APP_DATA.weeks[k]; return `${dShort(w.start)} – ${dShort(w.end)}`; };
const wkWin = k => { const w = APP_DATA.weeks[k]; return `${dShort(addDays(w.start, 1))} – ${dShort(addDays(w.start, 7))}`; };'''

CHART = r'''function drawLines(svg, rows, series, W, H, top, fmtY, tipFn, diff) {
  // one line per series over the weeks; the selected week marked; optional Δ strip under the axis
  const ml = 34, mb = diff ? 34 : 22, mt = 8, iw = W - ml - 6, ih = H - mt - mb, n = rows.length, bw = iw / n;
  const sx = k => ml + bw * (k + 0.5), sy = v => mt + ih - (v / top) * ih;
  let s = "";
  const step = top <= 0.05 ? 0.01 : top <= 0.2 ? 0.05 : top <= 0.6 ? 0.1 : 0.2;
  for (let v = 0; v <= top + 1e-9; v += step)
    s += `<line x1="${ml}" x2="${W - 4}" y1="${sy(v)}" y2="${sy(v)}" stroke="#ececec"/><text x="${ml - 4}" y="${sy(v) + 4}" font-size="10" fill="#666" text-anchor="end">${Math.round(v * 100)}%</text>`;
  const sel = S.month - 1;
  s += `<rect x="${ml + sel * bw}" y="${mt}" width="${bw}" height="${ih}" fill="#191919" opacity=".07"/>`;
  series.forEach(([, get, col, dash]) => {
    let d = "", on = false;
    rows.forEach((r, k) => { const v = get(r); if (isNaN(v)) { on = false; return; } d += `${on ? "L" : "M"}${sx(k).toFixed(1)},${sy(v).toFixed(1)}`; on = true; });
    s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="1.6" stroke-linejoin="round"${dash ? ' stroke-dasharray="2 3" stroke-linecap="round"' : ""}/>`;
  });
  s += `<line x1="${ml}" x2="${W - 4}" y1="${mt + ih}" y2="${mt + ih}" stroke="#bbb"/>`;
  if (PUB) rows.forEach((r, k) => { if (series.some(([, get]) => isNaN(get(r))) && !series.every(([, get]) => isNaN(get(r))))   // withheld scores
    s += `<text x="${sx(k)}" y="${mt + ih - 3}" font-size="11" fill="#999" text-anchor="middle">–</text>`; });
  [1, 9, 18, 27, 36, 45].concat(rows.length > 50 ? [rows.length] : []).forEach(w =>
    s += `<text x="${sx(w - 1)}" y="${mt + ih + 12}" font-size="10" fill="#666" text-anchor="middle">${w}</text>`);
  if (diff) {
    const vals = rows.map(diff), mx = Math.max(0.05, ...vals.filter(v => !isNaN(v)).map(Math.abs)), y0 = H - 9;
    vals.forEach((v, k) => { if (isNaN(v) || !v) return; const h = Math.max(1, 8 * Math.abs(v) / mx);
      s += `<rect x="${sx(k) - bw / 2 + 0.5}" y="${v > 0 ? y0 - h : y0}" width="${Math.max(1, bw - 1)}" height="${h}" fill="${v > 0 ? "#257de0" : "#ec4647"}"/>`; });
    s += `<line x1="${ml}" x2="${W - 4}" y1="${y0}" y2="${y0}" stroke="#ddd"/>` +
      `<text x="${ml - 4}" y="${y0 + 3}" font-size="9.5" fill="#666" text-anchor="end"><title>Difference: ${modelLab()} minus ${baseLab()} (blue = model ahead)</title>Δ</text>`;
  }
  rows.forEach((r, k) => s += `<rect x="${ml + k * bw}" y="${mt}" width="${bw}" height="${H - mt}" fill="transparent" data-k="${k}"/>`);
  svg.innerHTML = s;
  svg.querySelectorAll("rect[data-k]").forEach(el => { const r = rows[+el.dataset.k];
    el.addEventListener("mousemove", e => showTip(e, tipFn(r)));
    el.addEventListener("mouseleave", hideTip);
    el.addEventListener("click", () => { S.month = r.m + 1; syncMonths(); render(); }); });
}
function drawChart(P, sr, hs) {
  const svg = $("chart"), W = 398, H = 186;
  if (!sr) { svg.innerHTML = `<text x="8" y="20" font-size="12" fill="#666">No observed cases in this run.</text>`; return; }
  const rows = sr.map(r => { const tot = r.tot || NaN;
    const h = hs && hs[r.m], ht = h && h.tot || NaN;
    return { m: r.m, plan: r.chosen / tot, base: r.baseline / tot, n: r.n, tot, raw: P.chosenRaw && r.chosenRaw != null ? r.chosenRaw / tot : NaN,
             hplan: h ? h.chosen / ht : NaN, hbase: h ? h.baseline / ht : NaN }; });
  const live = !!P.chosenRaw;
  const top = Math.ceil(Math.max(0.1, ...rows.flatMap(r => [r.plan, r.base, r.raw, r.hplan, r.hbase]).filter(v => !isNaN(v))) * 10) / 10;
  const series = [[modelLab(), r => r.plan, colModel()], ...(live ? [[rawLab, r => r.raw, getVar("--series-1")]] : []), [baseLab(), r => r.base, getVar("--baseline")],
    ...(hs ? [["Hindsight: model", r => r.hplan, colModel(), true], ["Hindsight: last week's highest", r => r.hbase, "#8a8a85", true]] : [])];
  drawLines(svg, rows, series, W, H, top, pct, r => `<b>${winLab(r.m)}, ${S.year}</b> · ${r.n} visits` +
      `<br>${modelLab()}: ${pctW(r.plan)}` + (live ? `<br>${rawLab}: ${pctW(r.raw)}` : "") + `<br>${baseLab()}: ${pctW(r.base)}<br>Difference: ${pts(r.plan - r.base)}<br>Observed cases: ${isNaN(r.tot) ? "0" : Math.round(r.tot).toLocaleString()}` +
      (hs ? `<br><span style="color:#bbb">Hindsight (final inputs, the week's own cases): model ${pctW(r.hplan)}, last week's highest ${pctW(r.hbase)}</span>` : ""),
    r => r.plan - r.base);
}
// wasted visits: targeted localities with 0 observed cases in the week (or planning window)
function drawWaste(P, sr) {
  const svg = $("waste"), W = 398, H = 170;
  $("wasteTitle").textContent = `Wasted visits (0 observed cases), by ${windowed() ? "planning window" : "week"}`;
  if (!sr) { svg.innerHTML = `<text x="8" y="20" font-size="12" fill="#666">No observed cases in this run.</text>`; $("wasteNote").textContent = ""; return; }
  const live = !!P.chosenRaw;
  const strat = [[modelLab(), "chosen", colModel()], ...(live ? [[rawLab, "chosenRaw", getVar("--series-1")]] : []),
                 [baseLab(), "baseline", getVar("--baseline")], ["Best possible", "oracle", "#191919"]];
  const rows = sr.map(r => ({ m: r.m, v: strat.map(([, key]) => r.w[key] || { w: 0, n: 0 }) }));
  const share = o => o.n ? o.w / o.n : NaN;
  const top = Math.max(0.05, Math.ceil(Math.max(...rows.flatMap(r => r.v.map(share)).filter(v => !isNaN(v)), 0) * 20) / 20);
  drawLines(svg, rows, strat.map(([lab], b) => [lab, r => share(r.v[b]), strat[b][2]]), W, H, top, pct,
    r => `<b>${winLab(r.m)}, ${S.year}</b> · visits with 0 observed cases` +
      r.v.map((o, b) => `<br>${strat[b][0]}: ${isNaN(o.w) ? WITHHELD : `${o.w.toLocaleString()} of ${o.n.toLocaleString()} (${pct(share(o))})`}`).join(""));
  const ms = S.view === "year" ? rows : [rows[S.month - 1]];
  const tot = strat.map((_, b) => ms.reduce((a, r) => ({ w: a.w + r.v[b].w, n: a.n + r.v[b].n }), { w: 0, n: 0 }));
  $("wasteNote").innerHTML = `${S.view === "year" ? "Over the year" : winLab(S.month - 1)}: ` +
    strat.map(([lab], b) => `${lab.toLowerCase()} <b>${isNaN(tot[b].w) ? "–" : tot[b].w.toLocaleString()}</b> (${pct(share(tot[b]))})`).join(" · ") +
    `. Best possible is above 0 only when there are more visits than localities with cases.` +
    (PUB ? ` – = withheld: on this page, a score is left out where its target list differs from another published one by fewer than ${window.PUBLIC_SCORES ? PUBLIC_SCORES.min_group : 30} localities, so no locality's cases can be worked out.` : "");
}
'''


def main():
    s = SRC.read_text()

    # ---- markup -------------------------------------------------------------------------------------------------
    s = sub(s, "<title>Malaria hotspot targeting</title>", "<title>Malaria hotspot targeting · weekly</title>")
    s = sub(s, """<div class="seg" id="unitSeg" style="margin-top:8px"><button class="on">Monthly</button><button onclick="location.href='weekly.html'">Weekly</button></div>""",
            """<div class="seg" id="unitSeg" style="margin-top:8px"><button onclick="location.href='index.html'">Monthly</button><button class="on">Weekly</button></div>""")
    s = sub(s, '<h2>Month</h2>\n    <select id="monthSel" aria-label="Month"></select>', '<h2>Week</h2>\n    <select id="monthSel" aria-label="Week"></select>')
    s = sub(s, "(cases in the month)", "(cases in the week)")
    s = sub(s, '<table id="mnTbl">', '<div style="max-height:260px;overflow-y:auto"><table id="mnTbl">')
    s = sub(s, '<tbody id="mnBody"></tbody></table>', '<tbody id="mnBody"></tbody></table></div>')
    s = sub(s, '<th class="n">In by day 10 of next month</th><th></th><th class="n">In by end of next month</th>',
            '<th class="n">In by the plan day (Monday after the week)</th><th></th><th class="n">In within 4 weeks of it</th>')
    s = sub(s, "lowest and highest share in by day 10 of the next month", "lowest and highest share in by the plan day")
    s = region(s, '<li><b>Which cases.</b>', '  </ol>', '''<li><b>Which cases.</b> Positive malaria exams in SIVEP-Malaria, leaving out cure-verification slides, placed in the epi week they were
      notified (Sunday to Saturday) and the locality where the person was infected.</li>
    <li><b>Delay.</b> For each case, the number of days from notification (<code>DT_NOTIF</code>) to being entered in the system
      (<code>DT_DIGIT</code>). The curve above is the share of cases entered within each number of days.</li>
    <li><b>Completeness of a recent week.</b> From weeks that are already complete, we learn, for each state, what share of a week's
      cases is usually in by a given day. Planning on Monday, only about a third of last week's cases are in, and in Roraima almost none.</li>
    <li><b>Nowcast.</b> Last week's reported cases are scaled up by that share, and the missing cases shared among the state's localities
      in proportion to their reported and recent cases. Weeks before last are as entered by Monday too, each with its own completeness.</li>
''')
    s = sub(s, '''<h2>Share of the year's cases reached (95% interval)</h2>
  <table id="cmpShare"><thead></thead><tbody></tbody></table>''', '''<h2>Share of the year's cases reached (95% interval)</h2>
  <table id="cmpShare"><thead></thead><tbody></tbody></table>
  <div id="cmpMonthlyWrap"><h2>Weekly vs monthly plans</h2>
  <div class="sub" id="cmpMonthlyNote" style="max-width:900px;margin-bottom:6px"></div>
  <table id="cmpMonthly"><thead></thead><tbody></tbody></table></div>''')

    # ---- data files ---------------------------------------------------------------------------------------------
    s = region(s, '<script src="data/app_data.js"></script>', "<script>\n", "".join(f'<script src="data/{f}.js"></script>\n' for f in [
        "weekly/app_data", "states", "munis", "weekly/delays", "data_delays", "weekly/realtime", "weekly/realtime_mining",
        "weekly/explain_dl_mining", "weekly/compare_mining", "mining_weekly", "history", "areas",
        "coverage", "weekly/public_scores", "public"]))

    # ---- script: periods ----------------------------------------------------------------------------------------
    s = sub(s, '"use strict";\nconst D = window.APP_DATA;', ADAPTER + "\nconst D = window.APP_DATA;")
    s = sub(s, 'const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];',
            "const MONTHS = D.weeks.map(w => `Week ${w.w}`);   // period labels (weeks; the name is index.html's)")
    s = sub(s, 'const FULL = ["January","February","March","April","May","June","July","August","September","October","November","December"];',
            "const FULL = D.weeks.map((w, k) => `Week ${w.w} (${wkDates(k)})`);")
    s = sub(s, "const S = { rt: 10,", "const S = { rt: 1,")
    s = sub(s, 'const LAZY_RT_DL = "data/realtime_dl_mining.js";', 'const LAZY_RT_DL = "data/weekly/realtime_dl_mining.js";')
    for pat, rep in [(r"(\b\w) \* 12 \+", r"\1 * PER +"), (r"Math\.floor\((\w+) / 12\)", r"Math.floor(\1 / PER)"),
                     (r"j % 12\b", "j % PER"), (r"length: 12 \}", "length: PER }"), (r"m < 12;", "m < PER;"),
                     (r"Array\(12\)\.keys", "Array(PER).keys"), (r"N \* 12\b", "N * PER")]:
        s, n = re.subn(pat, rep, s)
        if not n:
            raise SystemExit(f"No match for {pat}")
    s = sub(s, "const winLab = m => windowed() ? `${MONTHS[m]} ${RT.window.start_day} – ${MONTHS[(m + 1) % 12]} ${RT.window.start_day - 1}` : MONTHS[m];",
            "const winLab = m => windowed() ? `Week ${m + 1}, plan ${wkWin(m)}` : `Week ${m + 1} (${wkDates(m)})`;")
    s = sub(s, "// cases the plans are scored on. Real time: cases notified from the planning day (the 10th) to the 9th of the\n// next month, at each locality (window m starts in month m). Hindsight: the calendar month's cases.",
            "// cases the plans are scored on. Real time: cases notified from the planning day (the Monday after week m) to the\n// Sunday after it, at each locality. Hindsight: the epi week's cases.")
    s = sub(s, 'const dayTxt = () => `the ${S.rt}${[, "st", "nd", "rd"][S.rt % 10 * (Math.floor(S.rt / 10) !== 1)] || "th"}`;',
            'const dayTxt = () => "Monday";')
    s = sub(s, "if (RT) RT.days.forEach(d => $(\"rtSel\").add(new Option(`Plan on the ${d}th, with nowcast`, d)));",
            "if (RT) RT.days.forEach(d => $(\"rtSel\").add(new Option(\"Plan on Monday, with nowcast\", d)));")
    s = sub(s, '"planning window (10th to 9th)" : "month"', '"planning window (Monday to Sunday)" : "week"')
    s = sub(s, "[...$(\"monthSel\").options].forEach((o, k) => o.textContent = windowed() ? `${FULL[k]} 10 – ${FULL[(k + 1) % 12]} 9` : FULL[k]);",
            "[...$(\"monthSel\").options].forEach((o, k) => o.textContent = windowed() ? `Week ${k + 1}: plan ${wkWin(k)}` : FULL[k]);")
    # mining in the past 52 weeks (global week index)
    s = sub(s, """    const t = +S.year * 12 + S.month, past = {};
    MINING.i.forEach((i, k) => { const d = t - (MINING.y[k] * 12 + MINING.m[k]);
      if (MINING.ill[k] === 1 && d >= 1 && d <= 12 && inState(i))""", """    const t = MINING.t0 + S.month - 1, past = {};
    MINING.i.forEach((i, k) => { const d = t - MINING.t[k];
      if (MINING.ill[k] === 1 && d >= 1 && d <= 52 && inState(i))""")
    s = sub(s, "Localities whose 2 km buffer touches a mining clearing detected that calendar month (MapBiomas Alerta). Few in the rainy season: clouds hide clearings.",
            "Localities whose 2 km buffer touches a mining clearing detected that epi week (MapBiomas Alerta). Few in the rainy season: clouds hide clearings.")
    # real-time note
    s = region(s, '    : `Plans as if made on the ${S.rt === 1 ? "1st" : S.rt + "th"} of each month', '  $("knote")', '''    : `Plans as if made on the Monday after each epi week, for visits until the Sunday after${PUB ? "" : "; scored on the cases notified in that window"}. Every model input is as known on that day. Last week's cases: only part are in by Monday` +
      (F ? ` (${Object.entries(F).map(([k, v]) => `${k} ${pct(v)}`).join(", ")} of a week's cases, by state of infection)` : "") + `. ` +
      `<b>Model + nowcast</b>: the nowcast fills in the missing cases, then the model ranks localities with those counts and its other inputs. <b>Last week's highest</b>: those counts as they stand. The nowcast's entry delays are learnt from ${RT.completeness_from}. ` +
      `The 25 weeks before last are also as entered by Monday (with the nowcast); earlier weeks are almost all in. Forest area, edge and population: ${RT.year - 1} maps. Deforestation and mining: MapBiomas Alerta alerts published by then. Climate: ERA5-Land two weeks back. ` +
      (rtInputs().kind === "dl" ? `The trained transformer is unchanged: it is run again on these inputs, its 104 weeks of case history as entered by then (plus the nowcast) and ${RT.year}'s covariates as known by then.`
        : `The fitted model itself is unchanged (in-sample).`);
''')
    # charts by week
    s = region(s, "function drawChart(P, sr, hs) {", "function getVar(v)", CHART)

    s = sub(s, "  if (!m.contrib) return null;\n  return isMining(m)", "  return isMining(m)")   # weekly INLA has its own real-time file
    # ---- why panel: weekly INLA terms --------------------------------------------------------------------------
    s = sub(s, '''  "c_z_mine_alerta_w10": [''', '''  "c_log_cases_m52": ["Mean cases, past 52 weeks", "Case history", x => `${Math.expm1(x).toFixed(1)} per week`],
  "c_z_deforestation_change_52wk_period_primary": ["52-week change, primary deforestation", "Landscape", z => sd(z)],
  "c_week_control_cosine": ["Season", "Season", () => "week of year"],
  "c_z_mine_alerta_w10": [''')
    s = sub(s, "temp_c_monthly_max_lag1", "temp_c_weekly_max_lag2", count=3)
    s = sub(s, "precip_mm_monthly_total_lag1", "precip_mm_weekly_total_lag2", count=3)
    s = sub(s, '["Temperature (last month)", "Climate"', '["Temperature (two weeks back)", "Climate"')
    s = sub(s, '["Rainfall (last month)", "Climate"', '["Rainfall (two weeks back)", "Climate"')
    s = sub(s, '"c_month_control_cosine": ["Season", "Season", () => "calendar month"],', '"c_month_control_cosine": ["Season", "Season", () => "week of year"],')
    s = sub(s, '["c_(Intercept)", "c_year", "c_month_control_cosine", "c_ONI_grouped"]', '["c_(Intercept)", "c_year", "c_month_control_cosine", "c_week_control_cosine", "c_ONI_grouped"]', count=2)
    s = sub(s, "`\"Cases\" covers the 23 months before last month too;", "`\"Cases\" covers the 103 weeks before last week too;")

    # ---- effects: weekly terms; the monthly fit beside the weekly one --------------------------------------------
    s = sub(s, '''    ["log_cases_m12", "Mean cases, past 12 months", "per unit log(1 + mean cases)"],''',
            '''    ["log_cases_m12", "Mean cases, past 12 months", "per unit log(1 + mean cases)"],
    ["log_cases_m52", "Mean cases, past 52 weeks", "per unit log(1 + mean cases)"],''')
    s = sub(s, '''    ["z_deforestation_change_12mo_period_primary", "12-month change in primary deforestation", "per SD"],''',
            '''    ["z_deforestation_change_12mo_period_primary", "12-month change in primary deforestation", "per SD"],
    ["z_deforestation_change_52wk_period_primary", "52-week change in primary deforestation", "per SD"],''')
    s = sub(s, '["Season", [["month_control_cosine", "Seasonal curve", "per unit of the curve"]]],',
            '["Season", [["month_control_cosine", "Seasonal curve", "per unit of the curve"], ["week_control_cosine", "Seasonal curve", "per unit of the curve"]]],')
    s = sub(s, "  const ms = D.models.filter(m => m.irr && isMining(m) === S.mining);",
            """  const ms = D.models.filter(m => m.irr && isMining(m) === S.mining);
  ms.slice().forEach(m => { const M = m.irr_monthly; if (!M) return;   // the monthly fit's IRRs, on the weekly terms
    ms.push({ label: M.label.replace(/\\s*\\(/, ", monthly ("), train_end: m.train_end, irr: { term: m.irr.term.filter((t, k) => M.v[k]),
      est: M.v.filter(Boolean).map(v => v[0]), lo: M.v.filter(Boolean).map(v => v[1]), hi: M.v.filter(Boolean).map(v => v[2]) } }); });""")
    s = sub(s, "Each input the model reads for each of the ${XD.window} months before the target month",
            "Each input the model reads for each of the ${XD.window} weeks before the target week")
    s = sub(s, "(the month's mean over localities;", "(the week's mean over localities;")
    s = sub(s, "for every locality and month of ${XD.year}.", "for every locality and week of ${XD.year}.")

    # ---- compare --------------------------------------------------------------------------------------------------
    s = sub(s, '''"Transformer, no nowcast": "Transformer, no nowcast" };''', '''"Transformer, no nowcast": "Transformer, no nowcast",
  "INLA (case lags + mining)": "INLA", "Transformer (mining)": "Transformer", "Cases last week": "Last week's cases",
  "Last week's cases, as entered": "Last week's cases, as entered by Monday" };''')
    s = sub(s, 'const CMP_SHORT = { "Cases last month": "last month\'s cases",',
            'const CMP_SHORT = { "Cases last week": "last week\'s cases", "Last week\'s cases, as entered": "last week\'s cases", "Cases last month": "last month\'s cases",')
    s = sub(s, "`<button data-m=\"realtime\">Planning on the 10th (real time)</button>`", "`<button data-m=\"realtime\">Planning on Monday (real time)</button>`")
    s = region(s, "    (rt ? `<b>Real time:</b>", "    ` Each month the top X%", '''    (rt ? `<b>Real time:</b> each epi week is planned on the Monday after it with what was known then: last week's cases as entered by then
      (plus the nowcast of the ones still missing), last year's maps and the deforestation and mining alerts already published.
      The transformer is re-run on those inputs; INLA's terms are updated. A plan is scored on the cases notified from that Monday
      to the Sunday after it, as in the Targeting tab.`
      : `<b>Hindsight:</b> every input is final, as if last week's cases were all in when the week is planned; plans are scored on the
      epi week's cases. This flatters the rules that lean on last week's counts.`) +
''')
    s = sub(s, "Localities visited each month (log scale)", "Localities visited each week (log scale)")
    s = sub(s, "Visiting ${bpct(B[i])} of localities each month", "Visiting ${bpct(B[i])} of localities each week")
    s = sub(s, "<th>Visited each month</th>", "<th>Visited each week</th>", count=2)
    s = sub(s, '<th rowspan="2">Visited each month</th>', '<th rowspan="2">Visited each week</th>')
    s = sub(s, "  // nowcast draws\n", """  drawCompareMonthly(C, M);
  // nowcast draws
""")
    s = region(s, "  $(\"ncLede\").innerHTML = `The real-time plans use one nowcast", "  $(\"ncTable\").querySelector(\"thead\")", '''  $("ncLede").innerHTML = `The real-time plans use one nowcast: a best guess of the cases still missing on Monday.
    Here the missing cases are drawn ${NC.draws} times instead, and each model plans again on each draw.
    <b>Overlap</b>: share of the page's plan that a draw's plan also picks. <b>Robust</b>: share of the page's plan picked in
    at least 90% of draws. <b>Range</b>: share of the year's planning-window cases reached by the draws' plans (5–95%).
    <b>Averaged</b>: ranking by expected cases averaged over the draws.`;
  $("ncMethod").innerHTML = `<b>How the draws are made.</b>
    <b>1. Delay curves.</b> For every ${C.year - 1} case, the days from the start of its notification week to its entry in SIVEP.
    These give, per state, one empirical curve for each ${C.year - 1} epi week with 20 or more cases (no fitted model) of the share of
    a week's cases entered by each day. The page's single nowcast pools the weeks into one curve per state.
    <b>2. A random week.</b> For each draw, state and ${C.year} target week, one of that state's curves is picked at random.
    It sets the completeness F of every week the plan uses: last week at 8 days, the week before at 15, and so on.
    <b>3. How many are missing.</b> Per state and week, a negative binomial with size = cases entered + 0.5 and probability F:
    its mean, (entered + 0.5)(1 − F)/F, is the page's nowcast formula.
    <b>4. Where they are.</b> Whole cases, allocated at random to the state's localities in proportion to entered cases + 0.5 × the
    52-week mean.
    <b>5. Plans.</b> INLA's case-history terms are updated with the drawn counts; the transformer is re-run on them.
    <b>Not covered:</b> a change in reporting speed from ${C.year - 1} to ${C.year}, and delays that move together across states or weeks.`;
''')
    s = sub(s, "// ---- Reporting delay tab ----", r'''// weekly vs monthly plans: share of the year's cases reached at the same share of localities visited per period
function drawCompareMonthly(C, M) {
  const Mo = C.monthly && C.monthly[cmpMode];
  $("cmpMonthlyWrap").style.display = Mo ? "" : "none"; if (!Mo) return;
  const pairs = cmpMode === "realtime" ? [["INLA + nowcast", "INLA + nowcast"], ["Transformer + nowcast", "Transformer + nowcast"]]
    : [["INLA (case lags + mining)", "INLA (case lags)"], ["Transformer (mining)", "Transformer"]];
  const ok = pairs.filter(([w, m]) => M.share[w] && Mo.share[m]);
  $("cmpMonthlyNote").innerHTML = `The same models fitted by month (the monthly page): share of ${C.year}'s cases reached when the same share of localities is
    visited every week (left) or every month (right), with 95% bootstrap intervals over municipalities (${M.reps.toLocaleString()} and ${Mo.reps.toLocaleString()} resamples).
    A weekly plan makes about 4.3 times as many visits a year as a monthly one at the same share, and is scored on each week's cases.`;
  const c = d => `${(100 * d.est).toFixed(1)}% <span class="ci">[${(100 * d.lo).toFixed(1)}, ${(100 * d.hi).toFixed(1)}]</span>`;
  const B = M.share[ok[0][0]].budget;
  $("cmpMonthly").querySelector("thead").innerHTML = `<tr><th>Visited each period</th>${ok.map(([w]) => `<th class="n">${CMP_LAB[w] || w}, weekly</th><th class="n">monthly</th>`).join("")}</tr>`;
  $("cmpMonthly").querySelector("tbody").innerHTML = B.map((b, i) => `<tr><td>${bpct(b)}</td>${ok.map(([w, m]) => {
    const a = M.share[w], k = Mo.share[m].budget.indexOf(b), d = Mo.share[m];
    return `<td class="n">${c({ est: a.est[i], lo: a.lo[i], hi: a.hi[i] })}</td><td class="n">${k < 0 ? "–" : c({ est: d.est[k], lo: d.lo[k], hi: d.hi[k] })}</td>`; }).join("")}</tr>`).join("");
}
// ---- Reporting delay tab ----''')
    s = sub(s, "rule = /transformer/i.test(model().label) ? (rtInputs().live ? \"Transformer + nowcast\" : \"Transformer\") : (rtInputs().live ? \"INLA + nowcast\" : \"INLA (case lags)\");",
            "rule = /transformer/i.test(model().label) ? (rtInputs().live ? \"Transformer + nowcast\" : \"Transformer (mining)\") : (rtInputs().live ? \"INLA + nowcast\" : \"INLA (case lags + mining)\");")

    # ---- delays ---------------------------------------------------------------------------------------------------
    s = sub(s, "s.in_day10", "s.in_plan", count=2)
    s = sub(s, "s.in_next_month", "s.in_4wk")
    s = sub(s, "When a month is predicted, last month's cases are still coming in: this is the gap the nowcast fills.",
            "When a week is planned on the Monday after it, most of its cases are still coming in: this is the gap the nowcast fills.")
    s = region(s, "  $(\"dlNote\").innerHTML = `\"In by day 10", "    Source: ${[].concat(D.files)", '''  $("dlNote").innerHTML = `"In by the plan day" counts from the Sunday that starts the case's epi week to the Monday after the week
    (8 days), so it is the share of a week's cases you would have when planning the next week. The municipality range is across notifying
    municipalities with 200+ cases (count in brackets): delays differ more within some states than between them.
''')

    s = sub(s, '"c_ONI_grouped": ["El Niño (ONI, last month)"', '"c_ONI_grouped": ["El Niño (ONI, recent months)"')
    s = wording(s)
    s = s.replace("baseLab().toLowerCase()", 'baseLab().toLowerCase().replace("monday", "Monday")') \
         .replace("${lab.toLowerCase()}", '${lab.toLowerCase().replace("monday", "Monday")}')
    DST.write_text(s)
    left = [f"{k + 1}: {l.strip()[:150]}" for k, l in enumerate(s.splitlines()) if re.search(r"\b12\b", l) and "<script" not in l]
    print(f"Wrote {DST.relative_to(APP.parent)} ({len(s.splitlines())} lines). Lines still with 12:")
    print("\n".join(left))


if __name__ == "__main__":
    main()
