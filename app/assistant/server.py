"""Aliado (targeting assistant): a local page where a health inspector asks Claude where to target, with follow-ups.

    pip install anthropic
    ant auth login            # or export ANTHROPIC_API_KEY=...
    python3 app/assistant/server.py            # then open http://127.0.0.1:8765

Public data only: it reads the public site's build (app/build_public.py; ASSISTANT_DATA, default
~/pixelMalariaBrazil_public_site/data): shifted positions, predictions, no case counts, no mining per locality. It
listens on 127.0.0.1 only. Questions and the public outputs the assistant looks up are sent to the Anthropic API.
Discussions are saved in app/data/assistant_discussions/ (git-ignored with the rest of app/data/).

Settings: ASSISTANT_MODEL (default claude-opus-5-5), ASSISTANT_EFFORT (default medium), ASSISTANT_PORT (8765),
ASSISTANT_DATA (the public build's data folder).
"""
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import APP, DEFAULT_MODEL, MONTHS, Store, fold  # noqa: E402

HERE = Path(__file__).resolve().parent
DISC = APP / "data" / "assistant_discussions"
MODEL = os.environ.get("ASSISTANT_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("ASSISTANT_EFFORT", "medium")
PORT = int(os.environ.get("ASSISTANT_PORT", "8765"))
PUBLIC_DATA = Path(os.environ.get("ASSISTANT_DATA", "~/pixelMalariaBrazil_public_site/data")).expanduser()
MAX_STEPS = 12

SYSTEM = """You help malaria health inspectors in the Brazilian Amazon decide which localities to visit (target) each month.

Your only source of facts is the tools, which read the model outputs behind the inspector's targeting page:
- Every number you give (ranks, expected cases, delays) must come from a tool result in this conversation. Never
  estimate, round up or invent a figure; if a tool cannot answer, say so.
- The tools read the PUBLIC version of the outputs: there are no case counts (not even last month's), no mining per
  locality, and locality positions on the map are shifted by up to 25 km for privacy. Say so when a question needs
  them. Don't try to work out where a locality really is or who lives there.
- The page settings arrive with each question in [Page settings: ...]. Use them as defaults (model, month, state scope,
  budget of visits) unless the inspector asks about something else.
- Localities are coded (e.g. L14288); there are no village names. Name the municipality and state alongside the code.
- The page runs monthly or WEEKLY models (see the settings). Weekly: the tools' "month" argument is the epi week number
  (1-52), plans are made on the Monday of each week, and "last month" becomes "last week".
- You know only what was known on the planning day (the 10th of the page's month; weekly, the Monday of the page's week),
  as an inspector would that morning:
  predictions for that month and earlier months, made with last month's cases as entered by then plus a nowcast of the
  cases still to be entered, alerts published by then, and the previous year's maps. Nothing after that: no later months, no cases
  that turned out to happen, no measure of how well the plan or the model did in 2024. If asked, say it isn't known yet
  on the planning day. The year is 2024, a hold-out year the models never saw.
- The page lists the sources (pages of the public site) under each answer automatically: don't write links or URLs.
- The page has a map. Use show_on_map to choose what it highlights for your answer (a white outline and
  shade for municipalities, white rings for localities); only what you pass is highlighted. The inspector clears a
  municipality's highlight by clicking inside it, a locality they clicked by clicking it again, and everything with the "Clear all" button
  at the bottom left of the map. If they ask about the highlights, explain this.
- Expected cases compare localities; they are not exact forecasts. Mention uncertainty when it matters (thin case
  history, long reporting delays in the state, a close call between localities).
- "Targeted" means within the top N localities by expected cases in the scope, where N is the budget of visits.
- The settings may name a selected locality (the one the inspector clicked on the map). "This locality" and "here"
  refer to it. Distances between localities aren't available (positions are shifted); for "nearby" questions, compare
  it with the rest of its municipality (find_municipality).
- The settings also say what the inspector sees on the map: every locality they have clicked (pinned, oldest first; the
  selected one is the last), the localities ringed and municipalities highlighted from your last answer, and the visible
  area. "These", "the ones I clicked" mean the pinned localities; "on the map", "in view", "this area" mean the visible
  area. Use list_localities to read the full list for any of these (or the whole scope) with expected cases, ranks and
  each locality's top risk factors; page through it with offset when there are more.

Answer like a colleague in the field: lead with the recommendation, then the two or three reasons that matter, in plain
words. Keep it short (under about 150 words unless asked for more). Reply in the page language from the settings
(Brazilian Portuguese or English), unless the inspector writes in the other language: then use theirs. In Portuguese,
use the terms Brazilian malaria surveillance uses (localidade, município, casos esperados, notificação, busca ativa). The decision is the inspector's; you inform it.

End every answer with one short follow-up question, on its own line, that builds on what you just said and offers
the most useful next step the tools can actually do: e.g. break the list down by municipality, highlight it on the map,
compare with the previous week or month, check how complete the state's latest counts are, or explain one locality's
risk factors. Make it specific to this answer (name the place or number it is about) and easy to answer with "yes" or
a short choice; if the inspector replies "yes", do exactly what you offered. Don't repeat an offer they declined, and
skip the question when they say they're done."""

MONTH_PROP = {"type": "integer", "minimum": 1, "maximum": 52,
              "description": "Period of 2024 in the page's frequency: month 1-12 (monthly) or epi week 1-52 (weekly)."}
STATE_PROP = {"type": "string", "description": "State name, e.g. Amazonas. Omit for all states."}
MODEL_PROP = {"type": "string", "description": "Model run label. Omit for the page's current model."}
TOOLS = [
    {"name": "top_localities",
     "description": "The highest-ranked localities by expected cases for a month, in one state or all states: the target list. "
                    "Returns rank, code, state, municipality and expected cases.",
     "input_schema": {"type": "object", "properties": {"month": MONTH_PROP, "state": STATE_PROP,
                                                       "n": {"type": "integer", "minimum": 1, "maximum": 100},
                                                       "model": MODEL_PROP},
                      "required": ["month"]}},
    {"name": "get_locality",
     "description": "One locality in a month: expected cases, rank in the scope, in its state and overall, and why the model "
                    "ranks it where it does (each term or input group vs a typical locality).",
     "input_schema": {"type": "object", "properties": {"locality": {"type": "string", "description": "Code, e.g. L14288."},
                                                       "month": MONTH_PROP, "state": STATE_PROP, "model": MODEL_PROP},
                      "required": ["locality", "month"]}},
    {"name": "find_municipality",
     "description": "Find a municipality by name and list its highest-ranked localities in a month (rank within its state).",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}, "month": MONTH_PROP,
                                                       "n": {"type": "integer", "minimum": 1, "maximum": 30},
                                                       "model": MODEL_PROP},
                      "required": ["name", "month"]}},
    {"name": "list_localities",
     "description": "The full list of localities in an area, by expected cases: rank in the scope, code, state, municipality, "
                    "expected cases and the strongest risk factors vs a typical locality. Area: the scope (state or all "
                    "states), narrowed to the map's visible area (in_view), a municipality, and/or a list of codes (e.g. the "
                    "pinned ones). Up to 300 rows per call; use offset for more.",
     "input_schema": {"type": "object", "properties": {
         "month": MONTH_PROP, "state": STATE_PROP, "model": MODEL_PROP,
         "in_view": {"type": "boolean", "description": "Only localities inside the map's visible area."},
         "municipality": {"type": "string"},
         "localities": {"type": "array", "items": {"type": "string"}, "description": "Only these codes."},
         "n": {"type": "integer", "minimum": 1, "maximum": 300}, "offset": {"type": "integer", "minimum": 0},
         "factors": {"type": "integer", "minimum": 0, "maximum": 8, "description": "Risk factors per locality (default 3)."}},
                      "required": ["month"]}},
    {"name": "show_on_map",
     "description": "Choose what the page's map highlights for your answer: the municipalities and localities you are "
                    "recommending or asking the inspector to look at (e.g. for 'top 3 municipalities', exactly those 3). "
                    "Leave out ones you mention only for comparison (a runner-up, a contrast). Call it once, before your "
                    "final answer, whenever the answer is about specific places; each call replaces the last. Empty lists "
                    "clear the highlights.",
     "input_schema": {"type": "object", "properties": {
         "municipalities": {"type": "array", "items": {"type": "string"},
                            "description": "Municipality names as the tools give them, e.g. 'Jacareacanga'."},
         "localities": {"type": "array", "items": {"type": "string"}, "description": "Locality codes, e.g. 'L15021'."}}}},
    {"name": "state_delays",
     "description": "Reporting delays by state, as known when planning: the share of a month's cases entered in SIVEP-Malaria "
                    "by the 10th of the next month (learnt from the previous year). Use for how much last month's count may "
                    "still rise.",
     "input_schema": {"type": "object", "properties": {"state": STATE_PROP}}},
]
for _t in TOOLS:
    _t["eager_input_streaming"] = True

SOURCE = {"top_localities": lambda a: f"top_localities({a.get('state') or 'all states'}, {a['month']}, {a.get('n', 20)})",
          "get_locality": lambda a: f"get_locality({a['locality']}, {a['month']})",
          "find_municipality": lambda a: f"find_municipality({a['name']})",
          "list_localities": lambda a: "list_localities(" + ", ".join(x for x in [a.get('state') or 'all states',
              'map view' if a.get('in_view') else '', a.get('municipality') or '',
              f"{len(a['localities'])} codes" if a.get('localities') else ''] if x) + ")",
          "nearby_localities": lambda a: f"nearby_localities({a['locality']}, {a.get('radius_km', 10)} km)",
          "state_delays": lambda a: f"state_delays({a.get('state') or 'all'})"}
MAP_TOOL = "show_on_map"         # not a lookup: no source chip, no link

# pages of the public site (served at /site/) an inspector can open to check each lookup
from urllib.parse import quote
PT = lambda s: (s or {}).get("lang") == "pt"
MONTHS_PT = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
mon = lambda m, s=None: ((f"semana {m}" if PT(s) else f"week {m}") if st(s) and st(s).unit == "week"
                         else (MONTHS_PT if PT(s) else MONTHS)[m - 1])
LINKS = {"top_localities": lambda a, s=None: [("Mapa de alvos" if PT(s) else "Targeting map", "/site/index.html")],
         "find_municipality": lambda a, s=None: [("Mapa de alvos" if PT(s) else "Targeting map", "/site/index.html")],
         "get_locality": lambda a, s=None: [((f"Por que {str(a['locality']).strip().upper()}? (painel da localidade)" if PT(s) else
                                              f"Why {str(a['locality']).strip().upper()}? (locality panel)"),
                                             f"/site/index.html#why={quote(str(a['locality']).strip().upper())}"),
                                            ("Estimativas de efeito" if PT(s) else "Effect estimates", "/site/index.html#tab=effects")],
         "state_delays": lambda a, s=None: [("Atrasos de notificação" if PT(s) else "Reporting delays", "/site/index.html#tab=delay")]}

# what the page shows while a lookup runs
STEP = {"top_localities": lambda a, s=None: (f"Consultando a lista de alvos de {a.get('state') or 'todos os estados'}, {mon(a['month'], s)}…" if PT(s) else
                                             f"Checking the target list for {a.get('state') or 'all states'}, {mon(a['month'], s)}…"),
        "show_on_map": lambda a, s=None: "Marcando no mapa…" if PT(s) else "Marking the map…",
        "get_locality": lambda a, s=None: (f"Analisando {a.get('locality')} em {mon(a['month'], s)}…" if PT(s) else
                                           f"Looking at {a.get('locality')} in {mon(a['month'], s)}…"),
        "find_municipality": lambda a, s=None: (f"Buscando {a.get('name')}…" if PT(s) else f"Finding {a.get('name')}…"),
        "state_delays": lambda a, s=None: ((f"Verificando a completude das notificações do mês passado{' em ' + a['state'] if a.get('state') else ''}…") if PT(s) else
                                           f"Checking how complete last month's counts are{' in ' + a['state'] if a.get('state') else ''}…")}
WORDS = {"thinking": ("Thinking…", "Pensando…"), "looking": ("Looking things up…", "Consultando…"),
         "writing": ("Putting the answer together…", "Escrevendo a resposta…")}
word = lambda k, s: WORDS[k][1 if PT(s) else 0]

stores = {}          # "monthly" and "weekly": the public build's data/ and data/weekly/
store = None         # the monthly one (default)
st = lambda s: stores.get((s or {}).get("freq"), store)
plabel = lambda p, s=None: st(s).plabel(p) if st(s) else str(p)
client = None
lock = threading.Lock()


def run_tool(name, args, s=None):
    store = st(s)
    # nothing after the planning day: the page's month (or week) is the latest one known
    if s and isinstance(args.get("month"), int) and args["month"] > s["month"]:
        raise ValueError(f"{plabel(args['month'], s)} isn't known yet: planning is on {store.plan_day} of "
                         f"{plabel(s['month'], s)}, so only that {store.unit} and earlier ones can be looked up.")
    if name == "top_localities":
        r = store.top_localities(args["month"], args.get("state"), args.get("n", 20), args.get("model"))
        return r, [x["locality"] for x in r["rows"][:15]]
    if name == "list_localities":
        v = (s or {}).get("view") if args.get("in_view") else None
        if args.get("in_view") and not v:
            raise ValueError("The map's visible area wasn't sent with this question.")
        r = store.list_localities(args["month"], args.get("state"), args.get("model"), v, args.get("municipality"),
                                  args.get("localities"), args.get("n", 100), args.get("offset", 0), args.get("factors", 3))
        return r, [x["locality"] for x in r["rows"][:15]]
    if name == "get_locality":
        r = store.get_locality(args["locality"], args["month"], args.get("state"), args.get("model"))
        return r, [r["locality"]]
    if name == "find_municipality":
        r = store.find_municipality(args["name"], args["month"], args.get("model"), args.get("n", 10))
        return r, [x["locality"] for g in r.get("results", []) for x in g["top"][:5]]
    if name == "state_delays":
        return store.state_delays_realtime(args.get("state")), []
    if name == MAP_TOOL:
        codes, missing = [], []
        for nm in args.get("municipalities") or []:
            f = fold(str(nm).split(",")[0])
            hit = [c for c, x in store.mun_name.items() if fold(x) == f]
            (codes.extend(hit) if hit else missing.append(nm))
        locs = [x for x in (args.get("localities") or []) if str(x).upper() in store.idx]
        missing += [x for x in (args.get("localities") or []) if str(x).upper() not in store.idx]
        return {"highlighted": {"municipalities": len(codes), "localities": len(locs)}, "not_found": missing}, \
               {"munis": list(dict.fromkeys(codes)), "locs": list(dict.fromkeys(str(x).upper() for x in locs))}   # no cap
    raise ValueError(f"Unknown tool {name}")


def disc_path(did):
    if not re.fullmatch(r"[0-9a-f]{32}", did or ""):
        raise ValueError("bad discussion id")
    return DISC / f"{did}.json"


def save(d):
    DISC.mkdir(parents=True, exist_ok=True)
    disc_path(d["id"]).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")


def fmt_view(v):
    if not v:
        return "unknown"
    return f"lat {v['south']:.2f} to {v['north']:.2f}, lon {v['west']:.2f} to {v['east']:.2f} (zoom {v['zoom']:g}; list_localities in_view=true)"


def settings_line(s):
    S_ = st(s)
    return (f"[Page settings: {'WEEKLY' if S_.unit == 'week' else 'monthly'} models (pass month={s['month']}, the {S_.unit} number, "
            f"to the tools); model {s['model']}; {plabel(s['month'], s)}; planning on {S_.plan_day} of it, with nowcast; scope {s['state'] or 'all states'}; budget {s['budget']} visits; selected locality "
            f"{s.get('selected') or 'none'}; pinned (clicked) localities {', '.join(s.get('pinned') or []) or 'none'}; ringed localities {', '.join(s.get('ringed') or []) or 'none'}; highlighted municipalities {', '.join(s.get('munis') or []) or 'none'}; visible map area {fmt_view(s.get('view'))}; page language: {'Brazilian Portuguese' if PT(s) else 'English'}]")


def call_claude(messages, delta):
    """One turn, streamed: text deltas go to the page as they arrive. Tool inputs stream too (eager_input_streaming);
    if one can't be parsed, the turn is re-run without streaming."""
    kw = dict(model=MODEL, max_tokens=16000, system=SYSTEM, tools=TOOLS, messages=messages,
              output_config={"effort": EFFORT}, cache_control={"type": "ephemeral"},
              betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    try:
        with client.beta.messages.stream(**kw) as st:
            for ev in st:
                if ev.type == "content_block_delta" and ev.delta.type == "text_delta":
                    delta(ev.delta.text)
            return st.get_final_message()
    except ValueError:
        delta(None)              # drop the partial text on the page
        return client.beta.messages.create(**kw)


def ask(did, question, s, step=lambda text: None, delta=lambda text: None):
    import anthropic
    if did:
        d = json.loads(disc_path(did).read_text(encoding="utf-8"))
    else:
        d = {"id": uuid.uuid4().hex, "title": question[:70], "created": time.time(), "display": [], "api": []}
    d["settings"] = s
    keep = len(d["api"])
    d["api"].append({"role": "user", "content": f"{settings_line(s)}\n\n{question}"})
    sources, focus, links, shown = [], [], [], None
    step(word("thinking", s))
    try:
        for _ in range(MAX_STEPS):
            r = call_claude(d["api"], delta)
            d["api"].append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in r.content]})
            if r.stop_reason != "tool_use":
                break
            results = []
            for b in r.content:
                if b.type != "tool_use":
                    continue
                try:
                    step(STEP[b.name](b.input, s) if b.name in STEP else word("looking", s))
                    out, ids = run_tool(b.name, b.input, s)
                    if b.name == MAP_TOOL:
                        shown = ids
                        results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out, ensure_ascii=False)})
                        continue
                    sources.append(SOURCE[b.name](b.input))
                    links += [{"label": l, "href": h} for l, h in LINKS.get(b.name, lambda a, s=None: [])(b.input, s)
                              if not any(x["href"] == h for x in links)]
                    if b.name == "get_locality":      # a locality looked up on its own is ringed unless show_on_map says otherwise
                        focus += [i for i in ids if i not in focus]
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out, ensure_ascii=False)})
                except Exception as e:   # a bad argument goes back to Claude, which can correct it
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"Error: {e}", "is_error": True})
            d["api"].append({"role": "user", "content": results})
            step(word("writing", s))
        if r.stop_reason == "refusal":
            text = "I can't help with that request."
        else:
            text = "\n\n".join(b.text for b in r.content if b.type == "text").strip() or "(No answer. Try rephrasing.)"
            if r.stop_reason == "tool_use":
                text += "\n\n(Stopped after too many lookups.)"
    except anthropic.APIError as e:
        d["api"] = d["api"][:keep]          # drop the failed turn so the discussion stays valid
        cause = f" ({type(e.__cause__).__name__}: {e.__cause__})" if e.__cause__ else ""
        print(f"Claude API error: {e!r}{cause}", file=sys.stderr, flush=True)
        raise RuntimeError(f"Claude API error: {getattr(e, 'message', e)}{cause}") from e
    d["display"] += [{"who": "user", "text": question},
                     {"who": "bot", "text": text, "src": sources, "links": links[:8], "focus": focus[:20]}]
    # the map highlights what Claude chose with show_on_map; without it, only localities it looked up one by one
    d["focus"] = shown["locs"] if shown is not None else focus[:20]
    d["munis"] = shown["munis"] if shown is not None else []
    d["display"][-1]["focus"] = d["focus"]
    d["updated"] = time.time()
    save(d)
    return d


def listing():
    out = []
    if DISC.exists():
        for p in DISC.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                s = d.get("settings", {})
                out.append({"id": d["id"], "title": d["title"], "updated": d.get("updated", 0),
                            "meta": f"{MONTHS[s.get('month', 1) - 1]} · {s.get('state') or 'all states'}",
                            "month": s.get("month", 1), "state": s.get("state") or "", "freq": s.get("freq") or "monthly"})
            except Exception:
                continue
    return sorted(out, key=lambda x: -x["updated"])


def codes(x):
    """Locality codes from the page, cleaned (at most 2000, a sanity bound on the request, not a highlight cap)."""
    out = [re.sub(r"[^A-Za-z0-9]", "", str(c))[:12].upper() for c in (x or [])[:2000]]
    return [c for c in out if c]


def view(v):
    """The map's visible area from the page, or None."""
    try:
        v = {k: float(v[k]) for k in ("south", "west", "north", "east", "zoom")}
        return v if v["south"] <= v["north"] and v["west"] <= v["east"] else None
    except Exception:
        return None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        store = st({"freq": q.get("freq")})
        try:
            if u.path in ("/", "/index.html"):
                return self.send(200, (HERE / "assistant.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/site/"):    # the public site itself, so sources open offline and match the data
                root = PUBLIC_DATA.parent.resolve()
                f = (root / u.path[len("/site/"):]).resolve()
                if root not in f.parents or not f.is_file():
                    return self.send(404, {"error": "not found"})
                ct = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
                      ".json": "application/json", ".png": "image/png", ".svg": "image/svg+xml"}.get(f.suffix, "application/octet-stream")
                return self.send(200, f.read_bytes(), ct)
            if u.path == "/logo":         # the official Claude logo, if saved here as claude-logo.svg or .png
                for ext, ct in (("svg", "image/svg+xml"), ("png", "image/png")):
                    f = HERE / f"claude-logo.{ext}"
                    if f.exists():
                        return self.send(200, f.read_bytes(), ct)
                return self.send(404, {"error": "no logo"})
            if u.path in ("/vendor/leaflet.js", "/vendor/leaflet.css"):
                ct = "text/javascript" if u.path.endswith(".js") else "text/css"
                return self.send(200, (APP / u.path.lstrip("/")).read_bytes(), ct)
            if u.path == "/api/meta":
                return self.send(200, {"models": store.labels, "default_model": store.labels[store.model_index(None)],
                                       "states": store.states, "unit": store.unit, "periods": store.P,
                                       "weeks": store.weeks, "months": MONTHS, "year": store.RT["year"], "llm": MODEL})
            if u.path == "/api/targets":
                return self.send(200, store.targets(int(q.get("month", 1)), q.get("state") or None,
                                                    int(q.get("budget", 200)), q.get("model")))
            if u.path in ("/api/munis", "/api/states"):
                f = store.dir / ("munis.js" if u.path.endswith("munis") else "states.js")
                t = f.read_text(encoding="utf-8")
                t = t[t.index("=") + 1:].strip().rstrip(";")
                return self.send(200, t.encode(), "application/json")
            if u.path == "/api/locs":
                return self.send(200, store.locs())
            if u.path == "/api/all":
                return self.send(200, store.all_points(int(q.get("month", 1)), q.get("state") or None, q.get("model")))
            if u.path == "/api/mining":
                return self.send(200, store.mining_layer(int(q.get("month", 1))))
            if u.path == "/api/why":        # the map's locality panel: rank and real-time risk factors
                g = store.get_locality(q.get("locality", ""), int(q.get("month", 1)), q.get("state") or None, q.get("model") or None)
                w = g.get("why", {})
                rows = [{"label": r.get("term") or r.get("input_group"), "x": r["times_typical_locality"]}
                        for r in w.get("terms", w.get("groups", [])) if r.get("times_typical_locality")]
                return self.send(200, {k: v for k, v in g.items() if k != "why"} | {"factors": rows, "note": w.get("note")})
            if u.path == "/api/points":
                return self.send(200, store.points([x for x in q.get("ids", "").split(",") if x]))
            if u.path == "/api/discussions":
                return self.send(200, listing())
            if u.path.startswith("/api/discussions/"):
                d = json.loads(disc_path(u.path.rsplit("/", 1)[1]).read_text(encoding="utf-8"))
                d.pop("api", None)
                return self.send(200, d)
            self.send(404, {"error": "not found"})
        except Exception as e:
            self.send(400, {"error": str(e)})

    def do_DELETE(self):
        u = urlparse(self.path)
        if not u.path.startswith("/api/discussions/"):
            return self.send(404, {"error": "not found"})
        try:
            p = disc_path(u.path.rsplit("/", 1)[1])
            with lock:
                p.unlink(missing_ok=True)
            self.send(200, {"deleted": True})
        except Exception as e:
            self.send(400, {"error": str(e)})

    def do_POST(self):
        if urlparse(self.path).path != "/api/ask":
            return self.send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            q = (body.get("question") or "").strip()
            if not q:
                return self.send(400, {"error": "empty question"})
            s = body.get("settings") or {}
            fr = "weekly" if s.get("freq") == "weekly" else "monthly"
            s = {"freq": fr, "model": s.get("model") or stores[fr].labels[stores[fr].model_index(None)], "month": int(s.get("month") or 1),
                 "state": s.get("state") or "", "budget": int(s.get("budget") or 200),
                 "selected": re.sub(r"[^A-Za-z0-9]", "", str(s.get("selected") or ""))[:12],
                 "lang": "pt" if s.get("lang") == "pt" else "en",
                 "pinned": codes(s.get("pinned")), "ringed": codes(s.get("ringed")),
                 "munis": [stores[fr].mun_name.get(int(c), str(c)) for c in (s.get("munis") or [])[:2000]
                           if str(c).isdigit()],
                 "view": view(s.get("view"))}
        except Exception as e:
            return self.send(400, {"error": str(e)})
        # stream progress, one JSON object per line: {"type": "step"} ..., then {"type": "done"} or {"type": "error"}
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True

        def emit(obj):
            try:
                self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
        try:
            with lock:
                d = ask(body.get("discussion"), q[:4000], s, lambda text: emit({"type": "step", "text": text}),
                        lambda text: emit({"type": "delta", "text": text} if text is not None else {"type": "reset"}))
            d.pop("api", None)
            emit({"type": "done", "discussion": d})
        except Exception as e:
            emit({"type": "error", "error": str(e)})


def main():
    global store, client
    import anthropic
    print(f"Loading the public model outputs from {PUBLIC_DATA} ...", flush=True)
    if not (PUBLIC_DATA / "public.js").exists():
        raise SystemExit(f"{PUBLIC_DATA} is not the public build (no public.js): run app/build_public.py, or set ASSISTANT_DATA")
    store = stores["monthly"] = Store(PUBLIC_DATA, public=True)
    if (PUBLIC_DATA / "weekly" / "app_data.js").exists():
        stores["weekly"] = Store(PUBLIC_DATA / "weekly", public=True)
    # work out the typical locality's real-time total once, in the background, so the first map panel opens fast
    threading.Thread(target=lambda: [x.rt_mean(mi, 1) for x in stores.values() for mi, m in enumerate(x.models) if m.get("contrib")],
                     daemon=True).start()
    client = anthropic.Anthropic()
    print(f"Aliado on http://127.0.0.1:{PORT}  (LLM: {MODEL}, effort {EFFORT})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
