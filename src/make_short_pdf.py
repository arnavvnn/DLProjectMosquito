"""Short PDF of the viva findings: python3 src/make_short_pdf.py <repo root> results/VIVA_FINDINGS_SHORT.pdf (macOS Arial fonts)."""
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                Image, KeepTogether, PageBreak)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PImage

root = sys.argv[1]
out = sys.argv[2]
F = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Ar", F + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("ArB", F + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("ArI", F + "Arial Italic.ttf"))
from reportlab.pdfbase.pdfmetrics import registerFontFamily
registerFontFamily("Ar", normal="Ar", bold="ArB", italic="ArI", boldItalic="ArB")

INK = colors.HexColor("#1f2933"); MUTED = colors.HexColor("#5f6b7a")
ACC = colors.HexColor("#1d4e89"); LINE = colors.HexColor("#d5dbe3"); HI = colors.HexColor("#e8f0fa")
title = ParagraphStyle("t", fontName="ArB", fontSize=16, leading=20, textColor=INK, spaceAfter=4)
sub = ParagraphStyle("s", fontName="Ar", fontSize=9, leading=12, textColor=MUTED, spaceAfter=10)
h1 = ParagraphStyle("h1", fontName="ArB", fontSize=12, leading=15, textColor=ACC, spaceBefore=10, spaceAfter=5)
body = ParagraphStyle("b", fontName="Ar", fontSize=9, leading=12.5, textColor=INK, spaceAfter=4)
bul = ParagraphStyle("bu", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)
cell = ParagraphStyle("c", fontName="Ar", fontSize=8, leading=10, textColor=INK)
cellb = ParagraphStyle("cb", parent=cell, fontName="ArB")
cap = ParagraphStyle("cap", fontName="ArI", fontSize=8, leading=10, textColor=MUTED, spaceAfter=8)

W = A4[0] - 3.6 * cm

def tbl(rows, widths, bold_rows=(), hi_rows=()):
    data = [[Paragraph(str(c), cellb if (i == 0 or i in bold_rows) else cell) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for r in hi_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), HI))
    t.setStyle(TableStyle(st))
    return t

def fig(name, caption, frac=1.0):
    p = f"{root}/figures/{name}"
    w, h = PImage.open(p).size
    iw = W * frac
    return KeepTogether([Image(p, width=iw, height=iw * h / w), Paragraph(caption, cap)])

s = []
s.append(Paragraph("Viva findings: semi-supervised learning at 30% labels and noise-VAE conditioning", title))
s.append(Paragraph("Mosquito detection on HumBugDB · LoRA AST (r 8) · 3 seeds per method · short version of "
                   "results/VIVA_COMPLETE_FINDINGS.md", sub))

s.append(Paragraph("Setup", h1))
for t in [
    "HumBugDB official split; H0 recipe (10 epochs × 600 steps, batch 16, lr 3e-4). The final epoch is evaluated "
    "and temperature is fitted on validation only, so there is no model selection on test data.",
    "Primary metric: <b>Test B PR-AUC</b> (unseen UK lab domain). Low-label arms use 30% of training recordings "
    "(1,377 recordings, 12,623 windows labelled; 28,557 windows unlabelled).",
    "Significance: paired bootstrap over the 163 Test B recordings on seed-averaged predictions. "
    "Single-seed noise is about 0.02 PR-AUC, so smaller single-seed differences are not interpreted.",
]:
    s.append(Paragraph(t, bul, bulletText="•"))

s.append(Paragraph("Headline findings", h1))
for t in [
    "<b>Unweighted KL consistency is the best semi-supervised method</b>: 0.927 Test B PR-AUC vs 0.893 for "
    "supervised 30%: Δ +0.022 [+0.002, +0.045].",
    "<b>With 30% labels it beats the model trained on 100% labels</b> (0.909): Δ +0.026 [+0.007, +0.050], "
    "higher in 3/3 seeds.",
    "<b>FixMatch and FlexMatch do not collapse at −10 dB.</b> Both are significantly above supervised 30% there "
    "(+0.026 [+0.004, +0.043] and +0.026 [+0.003, +0.043]). Their pseudo-labels come from the clean view and are "
    "98% correct whatever the strong view's SNR.",
    "<b>SNR weighting hurts</b>: SNR-weighted KL vs unweighted KL is −0.026 [−0.049, −0.007], repeating the "
    "21 Nov supervised result. Down-weighting buried views discards signal the encoder can use.",
    "<b>The noise-VAE latent does not help the classifier</b>: −0.015 [−0.024, −0.008] vs the standard head. "
    "The head barely uses it (z = 0 gives 0.902 vs 0.895), and the latent alone detects mosquitoes "
    "(ROC-AUC 0.909), so it is not a pure noise code.",
]:
    s.append(Paragraph(t, bul, bulletText="•"))

s.append(Paragraph("Track 1: semi-supervised benchmark (mean ± sd over 3 seeds)", h1))
rows = [["Method", "Test B PR-AUC", "Test B ROC-AUC", "Test A PR-AUC", "Test B ECE (temp.)", "PR-AUC at −10 dB"],
        ["Supervised, 30% labels", "0.893 ± 0.033", "0.895 ± 0.042", "0.959 ± 0.004", "0.102 ± 0.017", "0.790 ± 0.023"],
        ["Self-training (2018)", "0.913 ± 0.019", "0.917 ± 0.023", "0.963 ± 0.005", "0.090 ± 0.015", "0.805 ± 0.011"],
        ["FixMatch (τ 0.90)", "0.919 ± 0.015", "0.922 ± 0.019", "0.965 ± 0.004", "0.083 ± 0.003", "0.821 ± 0.017"],
        ["FlexMatch", "0.923 ± 0.017", "0.928 ± 0.021", "0.962 ± 0.003", "0.078 ± 0.003", "0.821 ± 0.013"],
        ["SNR-weighted KL", "0.896 ± 0.034", "0.898 ± 0.042", "0.965 ± 0.006", "0.096 ± 0.016", "0.808 ± 0.023"],
        ["Unweighted KL consistency", "0.927 ± 0.015", "0.933 ± 0.019", "0.962 ± 0.005", "0.080 ± 0.006", "0.812 ± 0.016"],
        ["Supervised, 100% labels", "0.909 ± 0.011", "0.913 ± 0.019", "0.960 ± 0.008", "0.101 ± 0.003", "0.812 ± 0.004"]]
s.append(tbl(rows, [0.27, 0.146, 0.146, 0.146, 0.146, 0.146], bold_rows=(6,), hi_rows=(6,)))
s.append(Spacer(1, 6))

s.append(Paragraph("Key paired comparisons (Test B PR-AUC, 95% CI)", h1))
rows = [["Comparison", "Δ [95% CI]", "Verdict", "Seeds won"],
        ["KL vs supervised 30%", "+0.022 [+0.002, +0.045]", "significantly higher", "3/3"],
        ["KL vs supervised 100%", "+0.026 [+0.007, +0.050]", "significantly higher", "3/3"],
        ["KL vs FixMatch", "+0.008 [+0.002, +0.015]", "significantly higher", "3/3"],
        ["KL vs FlexMatch", "+0.008 [+0.000, +0.018]", "significantly higher", "2/3"],
        ["SNR-weighted KL vs KL", "−0.026 [−0.049, −0.007]", "significantly lower", "0/3"],
        ["FixMatch vs supervised 30%", "+0.014 [−0.007, +0.040]", "not significant", "3/3"],
        ["Supervised 100% vs 30%", "−0.004 [−0.016, +0.006]", "not significant", "1/3"]]
s.append(tbl(rows, [0.36, 0.26, 0.24, 0.14]))
s.append(Paragraph("On Test B, going from 30% to 100% labels barely helps (+0.016 on seed means, inside seed noise), "
                   "so “share of the gap recovered” is undefined there. At −10 dB the gap is +0.022 and FlexMatch "
                   "recovers about 142% of it.", body))

s.append(PageBreak())
s.append(fig("ssl_benchmark_comparison.png", "Figure 1. Test B PR-AUC per method (mean and per-seed points)."))
s.append(fig("ssl_snr_breakdown.png", "Figure 2. PR-AUC across the controlled SNR sweep (Test A re-mixed with held-out background noise)."))
s.append(fig("ssl_pseudolabel_diagnostics.png", "Figure 3. Pseudo-label accuracy and mask rate by strong-view SNR: the targets stay correct at low SNR."))

s.append(Paragraph("Track 2: noise VAE and noise-conditioned classifier", h1))
for t in [
    "Conv VAE (d<sub>z</sub> 64) trained on 12,000 background-only windows (HumBugDB pool_train + ESC-50); it never saw "
    "the noise used in the SNR sweep. It explains 86% of the variance beyond the mean spectrogram, with all 64 units active.",
    "AST + noise latent (100% labels): Test B PR-AUC 0.895 ± 0.016 vs 0.909 ± 0.011 for the standard head; "
    "Δ −0.015 [−0.024, −0.008]. Across the SNR sweep the two are within 0.003.",
    "Reliance check: 0.895 with true z, 0.902 with z = 0, 0.897 with z shuffled, so the head barely uses z. "
    "A probe on z alone predicts mosquito presence (Test B ROC-AUC 0.909), so the latent is not purely noise.",
]:
    s.append(Paragraph(t, bul, bulletText="•"))
s.append(fig("vae_vs_standard_roc.png", "Figure 4. Standard AST head vs AST + noise-VAE latent."))

s.append(Paragraph("Caveats", h1))
for t in [
    "Supervised 30% seed 1 was unusually weak (0.850), which drives much of the mean SSL gain; KL still wins in every seed.",
    "The 100%-label run reproduces the 21 Nov H0 result for seed 0 (0.916), so the new training code matches the old recipe.",
]:
    s.append(Paragraph(t, bul, bulletText="•"))


import re, os
doc_md = open(f"{root}/results/VIVA_COMPLETE_FINDINGS.md").read()
k = doc_md.find("## Follow-up (27 Nov)")
if k >= 0:
    fu = doc_md[k:]
    def md_rows(sec):
        a = fu.find(sec); b = fu.find("###", a + 4); blk = fu[a:b if b > 0 else None]
        rows = [[c.strip().replace("**", "") for c in l.strip().strip("|").split("|")] for l in blk.splitlines() if l.startswith("|")]
        return [r for r in rows if not set("".join(r)) <= set("-")]
    md = lambda t: re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t).replace("-0.", "−0.")
    s.append(PageBreak())
    s.append(Paragraph("Follow-up (27 Nov): fair comparison grid and further SSL variants", h1))
    for t in ["<b>KL / FixMatch with 100% labels</b>: every clip labelled, and the same clips (labels ignored) also form the unlabelled pool.",
              "<b>Equal compute</b>: a semi-supervised step processes about 2.5× as many clips, so supervised 100% is also trained for 2× steps.",
              "<b>FixMatch + KL</b>: hard loss on confident clips plus KL on all. <b>Mean teacher</b>: KL with the target from an EMA copy of the model."]:
        s.append(Paragraph(t, bul, bulletText="•"))
    r1 = md_rows("### F.1")
    r1 = [r1[0]] + [r for r in r1[1:] if r[1] != "0"]
    s.append(Spacer(1, 4)); s.append(tbl([[md(c) for c in r] for r in r1], [0.35, 0.08, 0.15, 0.15, 0.13, 0.14]))
    r2 = md_rows("### F.2")
    if len(r2) > 1:
        s.append(Paragraph("Paired comparisons (Test B PR-AUC, 95% CI)", h1))
        s.append(tbl([[md(c) for c in r[1:5]] for r in r2], [0.36, 0.08, 0.30, 0.26]))
    a3 = fu.find("### F.3")
    if a3 >= 0:
        s.append(Paragraph("What this shows", h1))
        for l in fu[a3:].splitlines()[1:]:
            m = re.match(r"\d+\. (.+)", l)
            if m: s.append(Paragraph(md(m.group(1)), bul, bulletText="•"))
    s.append(Paragraph("Runs with one seed show a direction only: single-seed noise is about 0.02 PR-AUC.", cap))
    if os.path.exists(f"{root}/figures/ssl_fair_grid.png"):
        s.append(fig("ssl_fair_grid.png", "Figure 5. Fair comparison grid (bars = mean, dots = seeds, n = seeds)."))

def footer(c, d):
    c.saveState(); c.setFont("Ar", 7.5); c.setFillColor(MUTED)
    c.drawString(1.8 * cm, 1.1 * cm, "Viva findings, 27 Nov 2026")
    c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"{d.page}")
    c.restoreState()

doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                        topMargin=1.6 * cm, bottomMargin=1.8 * cm, title="Viva findings (short)")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
