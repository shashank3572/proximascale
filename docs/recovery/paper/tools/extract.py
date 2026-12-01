import re, sys, zipfile
src, out = sys.argv[1], sys.argv[2]
x = zipfile.ZipFile(src).read("word/document.xml").decode("utf-8")
body = x[x.index("<w:body>"):]
parts = re.split(r"(<w:tbl>.*?</w:tbl>|<w:p[ >].*?</w:p>)", body, flags=re.S)
items = parts[1::2]
def text_of(xml):
    return "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml))
with open(out, "w", encoding="utf-8") as f:
    for i, it in enumerate(items):
        if it.startswith("<w:tbl>"):
            rows = re.findall(r"<w:tr[ >].*?</w:tr>", it, flags=re.S)
            f.write(f"[{i}] TABLE ({len(rows)} rows)\n")
            for r in rows:
                cells = re.findall(r"<w:tc>.*?</w:tc>", r, flags=re.S)
                f.write("    | " + " | ".join(text_of(c).strip() for c in cells) + " |\n")
        else:
            t = text_of(it).strip()
            style = re.search(r'<w:pStyle w:val="([^"]+)"', it)
            math = " [MATH]" if "<m:oMath" in it else ""
            img = " [IMG]" if "<w:drawing" in it or "<v:imagedata" in it else ""
            if t or math or img:
                f.write(f"[{i}] ({style.group(1) if style else '-'}){math}{img} {t}\n")
print(len(items), "items")
