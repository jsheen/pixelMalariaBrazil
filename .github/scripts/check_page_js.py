"""Writes the inline scripts of app/index.html to one file for `node --check` (syntax only)."""
import re, sys
html = open("app/index.html", encoding="utf-8").read()
js = [m.group(1) for m in re.finditer(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)]
if not js:
    sys.exit("no inline scripts found in app/index.html")
open(sys.argv[1], "w", encoding="utf-8").write("\n;\n".join(js))
print(f"{len(js)} inline scripts, {sum(map(len, js)):,} characters")
