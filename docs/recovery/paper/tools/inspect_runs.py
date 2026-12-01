import re, sys, zipfile, html
src = sys.argv[1]; want = [int(a) for a in sys.argv[2:]]
x = zipfile.ZipFile(src).read("word/document.xml").decode("utf-8")
body = x[x.index("<w:body>"):]
parts = re.split(r"(<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>)", body, flags=re.S)
items = parts[1::2]
pats = (("B", r'<w:b(?: w:val="(?:1|true|on)")?/>'), ("I", r'<w:i(?: w:val="(?:1|true|on)")?/>'), ("V", r"w:vertAlign"))
for k in want:
    runs = re.findall(r"<w:r[ >].*?</w:r>", items[k], flags=re.S)
    out = []
    for r in runs:
        t = html.unescape("".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", r)))
        if not t: continue
        m = re.search(r"<w:rPr>.*?</w:rPr>", r, flags=re.S); rpr = m.group(0) if m else ""
        f = "".join(n for n, p in pats if re.search(p, rpr)) or "-"
        out.append(f"{f}:{t[:38]!r}")
    print(f"[{k}] {len(out)} runs | " + " | ".join(out[:8]) + (" ..." if len(out) > 8 else "") + " || last: " + (out[-1] if out else ""))
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", items[k], flags=re.S)
    print("     pPr rPr bold/italic:", bool(ppr and re.search(r"<w:b/>|<w:i/>", ppr.group(0))), "| pStyle:", (re.search(r'w:pStyle w:val="([^"]+)"', items[k]) or [None, "-"])[1])
