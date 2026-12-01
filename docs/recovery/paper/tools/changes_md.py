"""changes.json (from make_verified.py) -> Markdown change table with the
section of every edited paragraph, located from the ORIGINAL draft's text.

    python changes_md.py <original.docx> <changes.json> <out.md>
"""
import html
import json
import re
import sys
import zipfile

src, log, out = sys.argv[1:4]
x = zipfile.ZipFile(src).read("word/document.xml").decode("utf-8")
body = x[x.index("<w:body>"):]
items = re.split(r"(<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>)", body, flags=re.S)[1::2]
WT = re.compile(r"<w:t(?: [^>]*)?>([^<]*)</w:t>")
texts = [html.unescape("".join(WT.findall(i))).strip() for i in items]

SEC = re.compile(r"^([IVX]+)\.\s*[A-Z][A-Z ,&\-]+$")
SUB = re.compile(r"^([A-H])\.\s+[A-Z][\w ,\-]{2,60}$")


def section(k):
    t = texts[k]
    if k <= 5 and t.startswith("Abstract"):
        return "Abstract"
    if t.startswith("Index Terms"):
        return "Index Terms"
    m = re.match(r"(?:\[IMG\]\s*)?(Fig\. \d+)\.", t)
    if m:
        return f"{m.group(1)} caption"
    if re.match(r"^\[\d+\] ", t):
        return "References"
    sec, sub = None, None
    for j in range(k, -1, -1):
        s = texts[j]
        if sub is None and SUB.match(s) and len(s) < 70:
            sub = s
        if SEC.match(s):
            sec = s
            break
    if sec is None:
        return "Front matter"
    num = SEC.match(sec).group(1)
    name = sec.split(".", 1)[1].strip().title()
    if sub and texts.index(sub) > texts.index(sec):
        return f"{num}-{sub[0]} {sub[3:].strip()}"
    return f"{num} {name}"


def cell(s):
    return (s or "-").replace("|", "\\|").replace("\n", " ")


changes = json.load(open(log, encoding="utf-8"))
rows = ["| # | Section | Kind | Previous claim | New claim | Reason | Evidence | Status |",
        "|---|---|---|---|---|---|---|---|"]
for n, c in enumerate(changes, 1):
    k = c["item"]
    if k == 199:
        sec = "Table II"
    else:
        sec = section(k)
    rows.append(f"| {n} | {cell(sec)} | {c['kind']} | {cell(c['old'])} | {cell(c['new'])} | "
                f"{cell(c['why'])} | {cell(c['evidence'])} | {c['status']} |")
open(out, "w", encoding="utf-8").write("\n".join(rows) + "\n")
print(len(changes), "rows ->", out)
