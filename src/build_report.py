"""Insert result tables into the progress report and render the PDF (continuous flow)."""
import os, re, markdown, weasyprint
ROOT = os.environ.get("MOSQ_ROOT", ".")
md = open(f"{ROOT}/report/Progress report.md").read()
summ = open(f"{ROOT}/results/summary.md").read()
det = summ.split("## Species")[0].replace("## Detection (HumBugDB official split)\n\n", "")
det = det.replace("### PR-AUC on Test A", "**PR-AUC on Test A").replace("(5 seeds)\n", "(5 seeds)**\n")
md = md.replace("CNN_TABLE_PLACEHOLDER", det.strip())
open(f"{ROOT}/report/Progress report (final).md", "w").write(md)
lines, out = md.split("\n"), []
for l in lines:   # python-markdown needs a blank line before lists and doubled nested indents
    m = re.match(r"^( +)([-*]|\d+\.)\s", l)
    if m: l = " " * (len(m.group(1)) * 2) + l.lstrip()
    if re.match(r"^\s*([-*]|\d+\.)\s", l) and out and out[-1].strip() and not re.match(r"^\s*([-*]|\d+\.)\s", out[-1]) and not out[-1].startswith("  "):
        out.append("")
    out.append(l)
html = markdown.markdown("\n".join(out), extensions=["tables", "sane_lists"])
css = """@page { size: A4; margin: 14mm 14mm; @bottom-center { content: counter(page); font-size: 8pt; color: #777; } }
body { font-family: 'DejaVu Sans', sans-serif; font-size: 8.8pt; line-height: 1.36; color: #1a1a1a; }
h1 { font-size: 14pt; color: #123; margin: 0 0 4pt; } h2 { font-size: 11.5pt; color: #123; border-bottom: 1px solid #ccd; margin: 10pt 0 4pt; }
h3 { font-size: 10pt; margin: 8pt 0 3pt; } p, li { margin: 2pt 0; } ul, ol { margin: 2pt 0 2pt 14pt; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0; font-size: 7.6pt; }
th, td { border: 1px solid #c8ccd4; padding: 2pt 3.5pt; vertical-align: top; text-align: left; } th { background: #eef1f6; }
img { display: block; max-width: 100%; max-height: 52mm; width: auto; margin: 3pt auto; } code { font-size: 7.8pt; }"""
weasyprint.HTML(string=f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{html}</body></html>",
                base_url=f"{ROOT}/report/").write_pdf(f"{ROOT}/report/Progress report.pdf")
print("pdf written")
