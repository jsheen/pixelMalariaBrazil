"""app/weekly/make_weekly_html.py, then the weekly wording of the neighbour inputs: on the weekly page they sum the
last 4 weeks (and compare with the 4 weeks before), so the base script's "last month" -> "last week" is corrected.
    python app/neighbours/make_weekly_html_nb.py
"""
import runpy
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
runpy.run_path(str(APP / "weekly/make_weekly_html.py"), run_name="__main__")
f = APP / "weekly.html"
s = f.read_text()
FIX = [('"Cases in localities within 10 km, last week"', '"Cases in localities within 10 km, last 4 weeks"'),
       ('"Change in cases within 10 km, from the month before"', '"Change in cases within 10 km, from the 4 weeks before"'),
       ('"Change in cases within 10 km, from the week before"', '"Change in cases within 10 km, from the 4 weeks before"'),
       ('"Cases within 10 km, last week"', '"Cases within 10 km, last 4 weeks"'),
       ('"Their change from the month before"', '"Their change from the 4 weeks before"'),
       ('"Their change from the week before"', '"Their change from the 4 weeks before"'),
       ("cases in the localities within 10 km (last week and its change;", "cases in the localities within 10 km (last 4 weeks and their change;"),
       ("cases in the localities within 10 km (last month and its change;", "cases in the localities within 10 km (last 4 weeks and their change;")]
n = 0
for a, b in FIX:
    if a in s:
        s = s.replace(a, b); n += 1
f.write_text(s)
print(f"Neighbour wording for weeks: {n} fixes")
