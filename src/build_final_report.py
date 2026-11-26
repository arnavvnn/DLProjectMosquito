"""Render report/Final results.md (+ figures) to a continuous-flow PDF.
   python src/build_final_report.py <markdown> <out.pdf>"""
import re, sys, os, markdown, weasyprint
src = open(os.path.join(os.path.dirname(__file__), "build_report.py")).read()
css = re.search(r'css = """(.*?)"""', src, re.S).group(1).replace("max-height: 52mm", "max-height: 70mm")
md = open(sys.argv[1]).read(); out = []
for l in md.split("\n"):
    m = re.match(r"^( +)([-*]|\d+\.)\s", l)
    if m: l = " " * (len(m.group(1)) * 2) + l.lstrip()
    if re.match(r"^\s*([-*]|\d+\.)\s", l) and out and out[-1].strip() and not re.match(r"^\s*([-*]|\d+\.)\s", out[-1]) and not out[-1].startswith("  "):
        out.append("")
    out.append(l)
html = markdown.markdown("\n".join(out), extensions=["tables", "sane_lists"])
weasyprint.HTML(string=f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{html}</body></html>",
                base_url=os.path.dirname(os.path.abspath(sys.argv[1])) + "/").write_pdf(sys.argv[2])
print("wrote", sys.argv[2])
