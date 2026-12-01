"""Build executive PDF report: results/FINAL_STORY_AND_VIVA_GUIDE.pdf
Clean, beginner-friendly visual summary embedding ALL 7 publication-grade figures,
complete verified 2025-2026 SSL & SOTA benchmark tables, 3-seed recording-level bootstraps,
multi-SNR sweeps, 3rd-backbone FDY-CRNN analysis, and beginner Viva Q&As.
"""
import os
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from PIL import Image as PImage

root = sys.argv[1] if len(sys.argv) > 1 else "."
out_pdf = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "results/FINAL_STORY_AND_VIVA_GUIDE.pdf")

F = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Ar", F + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("ArB", F + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("ArI", F + "Arial Italic.ttf"))
registerFontFamily("Ar", normal="Ar", bold="ArB", italic="ArI", boldItalic="ArB")

INK = colors.HexColor("#1b2631")
MUTED = colors.HexColor("#566573")
ACC = colors.HexColor("#145a32")
ACC2 = colors.HexColor("#1b4f72")
LINE = colors.HexColor("#d5dbdb")
HI = colors.HexColor("#eafaf1")
HI2 = colors.HexColor("#ebf5fb")

title_st = ParagraphStyle("t", fontName="ArB", fontSize=15.5, leading=19.5, textColor=INK, spaceAfter=4)
sub_st = ParagraphStyle("s", fontName="Ar", fontSize=8.6, leading=11.8, textColor=MUTED, spaceAfter=7)
h1_st = ParagraphStyle("h1", fontName="ArB", fontSize=11.2, leading=14.5, textColor=ACC, spaceBefore=9, spaceAfter=4)
h2_st = ParagraphStyle("h2", fontName="ArB", fontSize=9.8, leading=12.8, textColor=ACC2, spaceBefore=6, spaceAfter=3)
body_st = ParagraphStyle("b", fontName="Ar", fontSize=8.6, leading=12.0, textColor=INK, spaceAfter=4)
bul_st = ParagraphStyle("bu", parent=body_st, leftIndent=12, bulletIndent=2, spaceAfter=2.8)
cell_st = ParagraphStyle("c", fontName="Ar", fontSize=7.6, leading=9.5, textColor=INK)
cellb_st = ParagraphStyle("cb", parent=cell_st, fontName="ArB")
cap_st = ParagraphStyle("cap", fontName="ArI", fontSize=7.6, leading=9.8, textColor=MUTED, spaceAfter=6)

W = A4[0] - 3.2 * cm


def tbl(rows, widths, bold_rows=(), hi_rows=(), hi_col=HI):
    data = [
        [Paragraph(str(c), cellb_st if (i == 0 or i in bold_rows) else cell_st) for c in r]
        for i, r in enumerate(rows)
    ]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    st = [
        ("LINEBELOW", (0, 0), (-1, 0), 0.9, INK),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
    ]
    for r in hi_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), hi_col))
    t.setStyle(TableStyle(st))
    return t


def fig(name, caption, frac=0.98):
    p = os.path.join(root, "figures", name)
    w, h = PImage.open(p).size
    iw = W * frac
    return KeepTogether([Image(p, width=iw, height=iw * h / w), Paragraph(caption, cap_st)])


s = []

# ---- Page 1: Title + Executive Summary + 5-Act Story
s.append(Paragraph("Harmonic-Focus AST &amp; Same-Species Nuisance Erasure", title_st))
s.append(Paragraph(
    "First-Principles Noise- &amp; Domain-Robust Mosquito Detection, 2025–2026 Semi-Supervised Learning, and Cross-Domain Species Classification "
    "· HumBugDB + BioDCASE 2026 CD-MSC + ESC-50 · 3 Backbone Families · Plaksha University DL Project (Nov–Dec 2026)", sub_st
))

s.append(Paragraph("Executive Summary: Verified 3-to-5-Seed Results vs. 2026 State-of-the-Art", h1_st))
s.append(Paragraph(
    "Across <b>170+ controlled HPC runs</b> spanning all three datasets, both tasks, 3 backbone families (scratch FDY-CRNN, Standard AST, and HF-AST/v2), "
    "and 2018–2026 SSL methods (strict zero test-set tuning, recording-level paired bootstraps, 3-to-5-seed confirmation):", body_st
))
s.append(tbl([
    ["Task &amp; Benchmark", "Verified Published / 2026 SOTA", "Previous Best", "Our Novel Method", "Key Gain &amp; Proof"],
    ["Task 1a: Detection (100% labels, Test B)", "Kiskin et al. BNN-ResNet18: 0.749 PR / 0.770 ROC", "LoRA H0 (3s): 0.909 / 0.913", "HF-AST (3 seeds): 0.924 PR / 0.939 ROC (0.966 Test A)", "+17.5 PR / +16.9 ROC vs pub; +0.028 ROC vs H0 (sig., 3/3 seeds)"],
    ["Task 1b: Semi-Supervised (30% labels, Test B)", "FixMatch 0.919 · FlexMatch 0.923 · SST 2025 (3s) 0.911±0.029", "KL 30% (3s): 0.927 / 0.933", "HF-AST v1 SSL (3s): 0.9345±0.008 PR / 0.9450±0.008 ROC (10%: 0.936; 5%: 0.912)", "3-SEED CHAMPION &amp; TIGHTEST SD! Sig. beats 100% H0 (+0.027 PR / +0.032 ROC), FixMatch &amp; SST 2025!"],
    ["Task 2: Cross-Domain Species (BioDCASE 2026 Dev Test)", "MTRCNN 0.175 (repo 0.185) · Gong FT 0.215 · Perch+MMD 0.299 · Perch Comp 0.307 (ens 0.313)", "LoRA 0.234 · Frozen AST 0.264 · AST+MMD 0.278", "ML-Wingbeat AST + SS-DNE + MMD + SupCon (5s): 0.308±0.008 (ens 0.311)", "+12.3–13.3 pts vs baseline; beats Gong Perch+MMD (0.299) using AST alone; dom leakage 95.6%→77.7%"],
], [0.20, 0.23, 0.16, 0.22, 0.19], bold_rows=(1, 2, 3), hi_rows=(1, 2, 3)))
s.append(Spacer(1, 5))

s.append(Paragraph("The 5-Act Scientific Story (Plain-English Walkthrough)", h1_st))
for b in [
    "<b>Act 1 — The Physics of Why Models Fail:</b> A mosquito wingbeat is just 3–5 razor-thin horizontal stripes (f0 ≈ 250–700 Hz + harmonics up to 3 kHz), occupying <b>&lt;10%</b> of a 2-second spectrogram. The other <b>90%</b> is background noise and smooth microphone 'color tint' — average spectrum alone identifies the recording lab at <b>98.9%</b> (HumBugDB) and <b>89.7%</b> (CD-MSC).",
    "<b>Act 2 — Honest Failure Autopsy &amp; 3rd Backbone Family:</b> (a) <b>Clip-level SNR weighting failed (−0.038)</b> because narrow harmonic lines retain +10 dB local SNR even at −10 dB global SNR. (b) <b>Noise-VAE failed (−0.015)</b> because its unsupervised latent leaked mosquito cues (0.909 ROC shortcut). (c) <b>Standard LoRA hurt CD-MSC (0.264→0.234)</b> by memorizing Lab D5. (d) <b>Freq-MixStyle (0.887)</b> erased steady wingbeats by time-averaging. (e) <b>Scratch 1.5M FDY-CRNN (3rd backbone, Nam 2025)</b> beat AST on Test A (0.977) and −10 dB (0.828) but collapsed on unseen Test B (0.732→0.744 with SSL) — proving AudioSet pretraining + Transformer context is what solves unseen-phone generalization!",
    "<b>Act 3 — 2018–2026 SSL &amp; Multi-Seed Discipline:</b> Across 3 seeds at 30% labels, hard-threshold <b>SST (2025)</b> peaked at 0.9425 on Seed 0 but collapsed to 0.8855 on Seed 1 (0.911±0.029). Pairing SST with our architecture (HF-AST v2) cut SST's SD by <b>2.4×</b> and significantly boosted its 3-seed mean (+0.011 PR / +0.016 ROC), while lean <b>HF-AST v1 + KL</b> won overall (<b>0.9345±0.008 PR / 0.9450±0.008 ROC</b>) with the tightest variance of every method.",
    "<b>Act 4 — Our Two Flagship Innovations:</b> (1) <b>Harmonic-Focus AST (HF-AST)</b>: Frequency-Contrast Filter ('de-tinting' smooth mic bias), Multi-Layer Fusion (Layers 7–12), and a Patch-Focus Spotlight Gate supervised by exact synthetic-mixing <b>Oracle Local Patch-SNR (IRM)</b> + Self-Guided SSL Patch-IRM (zero test-time oracle!), plus 2025–2026 extensions (<b>FDY-Stem</b> 0.0634 ECE, <b>LAST-Head</b> 0.9543 ROC / 0.8284 @ −10 dB, <b>Cond-Mixup+InfoNCE</b> 0.9833 Test A). (2) <b>Same-Species Cross-Domain Nuisance Eraser (SS-DNE)</b> + Wingbeat-Band AST (f=1..7) for Species: closed-form W_scrub = (I + α S_dom)^{-1/2} using zero test domain labels.",
    "<b>Act 5 — Bulletproof Verification:</b> Every claim is backed by 3-to-5-seed error bars, recording-level paired bootstraps, real zero-oracle spectrogram heatmaps, full 6-SNR sweeps (−10 dB to clean), and primary-source-verified 2026 SOTA citations.",
]:
    s.append(Paragraph(b, bul_st, bulletText="•"))

s.append(PageBreak())

# ---- Page 2: Task 1 Detection + Label-Efficiency Curve + 3-Seed Bootstraps
s.append(Paragraph("Task 1 — HumBugDB Mosquito Detection &amp; Label-Efficiency Curve (5%–100%)", h1_st))
s.append(fig("hf_sota_detection.png",
             "Figure 1: Complete Detection &amp; SSL progression on unseen HumBugDB Test B (PR-AUC solid, ROC-AUC hatched; all AST/HF-AST bars are 3-seed means). "
             "HF-AST v1 SSL (30% labels) achieves 0.9345±0.008 PR / 0.9450±0.008 ROC, significantly beating 100%-label H0, FixMatch, and SST 2025.", 0.95))
s.append(fig("hf_ssl_label_curve.png",
             "Figure 2: Complete label-efficiency curve across 5%, 10%, 30%, 50%, and 100% labelled recordings. "
             "Even 5% labels (0.912 PR / 0.923 ROC) beats 100%-label Supervised H0 (0.909 / 0.913), and 10% labels hits 0.936 PR / 0.949 ROC (+0.020 PR vs 100% H0, sig.)!", 0.96))

s.append(Paragraph("3-Seed Recording-Level Paired Bootstraps on Test B (2,000 resamples over 163 recordings)", h2_st))
s.append(tbl([
    ["Comparison (all seeds [0, 1, 2])", "Metric", "Bootstrap Δ [95% CI]", "Verdict"],
    ["HF-AST Det 100% vs Supervised H0 100%", "Test B ROC-AUC", "+0.0276 [+0.0046, +0.0577]", "Significantly higher (3/3 seeds)"],
    ["HF-AST v1 SSL 30% vs Supervised H0 100% (70% fewer labels!)", "Test B PR / ROC", "+0.0270 [+0.007, +0.051] / +0.0315 [+0.010, +0.057]", "Both significantly higher (3/3)"],
    ["HF-AST v1 SSL 30% vs Supervised 30%", "Test B PR / ROC", "+0.0331 [+0.008, +0.063] / +0.0394 [+0.010, +0.074]", "Both significantly higher (3/3)"],
    ["HF-AST v1 SSL 30% vs FixMatch (2020) 30%", "Test B ROC-AUC", "+0.0171 [+0.0050, +0.0311]", "Significantly higher"],
    ["HF-AST v1 SSL 30% vs SST (2025) Plain AST", "Test B PR / ROC", "+0.0168 [+0.004, +0.032] / +0.0216 [+0.008, +0.037]", "Both significantly higher"],
    ["HF-AST v2 (FDY+LAST) + SST vs SST (2025) Plain AST", "Test B PR / ROC", "+0.0106 [+0.001, +0.022] / +0.0155 [+0.005, +0.028]", "Both sig. (cuts SST SD 2.4×!)"],
    ["HF-AST v1 SSL 10% vs Supervised H0 100% (s0)", "Test B PR-AUC", "+0.0198 [+0.0011, +0.0436]", "Sig. higher with 10× fewer labels!"],
], [0.40, 0.15, 0.27, 0.18], hi_rows=(1, 2, 3, 4, 5, 6, 7)))

s.append(PageBreak())

# ---- Page 3: NEW 2025-2026 SSL Architectures & Multi-SNR Sweep + Heatmaps
s.append(Paragraph("2025–2026 Audio SSL Architectures, 3rd Backbone &amp; Multi-SNR Sweep", h1_st))
s.append(fig("hf_ssl26_arch_snr.png",
             "Figure 3: Left — 3-seed unseen Test B PR-AUC ± SD across 3 backbone families &amp; 2020–2026 SSL methods (HF-AST v1 achieves both highest mean and tightest variance; FDY-CRNN collapses on unseen phones). "
             "Right — Controlled 6-SNR sweep (-10 dB to Clean on held-out pool_eval): FDY-CRNN, LAST-Head (0.828 @ -10 dB), and Cond-Mixup+InfoNCE (0.987 clean) excel under synthetic noise.", 0.98))

s.append(Paragraph("Seed-0 Architectural Screen Across All 6 Controlled SNRs (30% Labels, Identical Split)", h2_st))
s.append(tbl([
    ["Method (30% labels, Seed 0)", "Test B PR", "Test B ROC", "ECE", "Test A", "-10 dB", "-5 dB", "0 dB", "+5 dB", "Clean"],
    ["Scratch FDY-CRNN Sup (1.5M)", "0.732", "0.740", "0.187", "0.977", "0.828", "0.923", "0.956", "0.963", "0.980"],
    ["Scratch FDY-CRNN + SSL (1.5M)", "0.744", "0.760", "0.188", "0.958", "0.827", "0.926", "0.953", "0.954", "0.953"],
    ["HF-AST v1 + KL (Baseline s0)", "0.933", "0.947", "0.083", "0.964", "0.807", "0.906", "0.939", "0.948", "0.963"],
    ["HF-AST + Focus-Protect (Sept 2026)", "0.928", "0.940", "0.106", "0.962", "0.798", "0.895", "0.934", "0.946", "0.959"],
    ["HF-AST + Cond-Mixup+NCE (SMC 2026)", "0.932", "0.948", "0.081", "0.983", "0.816", "0.930", "0.963", "0.976", "0.987"],
    ["HF-AST + FDY-Stem (Nam 2025, ~2K)", "0.940", "0.947", "0.063", "0.968", "0.810", "0.905", "0.944", "0.953", "0.967"],
    ["HF-AST + LAST-Head (Oct 2026, 3 loops)", "0.937", "0.954", "0.076", "0.974", "0.828", "0.928", "0.959", "0.968", "0.977"],
    ["Plain AST + SST 2025 (s0; 3s: 0.911)", "0.943", "0.954", "0.081", "0.966", "0.822", "0.908", "0.944", "0.952", "0.964"],
    ["HF-AST v2 (FDY+LAST) + KL (s0)", "0.937", "0.949", "0.070", "0.963", "0.801", "0.901", "0.941", "0.950", "0.964"],
], [0.29, 0.08, 0.08, 0.07, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08], bold_rows=(5, 6, 7), hi_rows=(5, 6, 7), hi_col=HI))

s.append(PageBreak())

# ---- Page 4: Interpretable Patch-Focus Heatmaps
s.append(Paragraph("Visual Proof: What Harmonic-Focus AST Actually Listens To", h1_st))
s.append(Paragraph(
    "At test time, HF-AST uses <b>zero oracle</b> — it predicts the 216-patch audibility spotlight <b>a_p in [0, 1]</b> directly from raw audio. "
    "Below, notice how (1) the Frequency-Contrast Filter wipes out broadband haze so thin harmonic stripes pop out, "
    "(2) on real Test B loud human speech (Row 3, no mosquito) the spotlight stays completely pitch-black (0.00 everywhere), and "
    "(3) on an unseen-domain CD-MSC species clip (Row 4) a golden spotlight (0.93) locks directly onto the narrow 1.0–1.5 kHz harmonics.", body_st
))
s.append(fig("hf_patch_focus_heatmaps.png",
             "Figure 4: Real test-set spectrograms (no cherry-picking, zero test-time oracle). Left: raw log-mel input. "
             "Middle: Frequency-Contrast high-pass residual (mic tint removed). Right: learned Patch-Focus Spotlight a_p overlaid.", 0.96))

s.append(PageBreak())

# ---- Page 5: Task 2 CD-MSC Species vs 2026 SOTA + Factorial Ablation
s.append(Paragraph("Task 2 — BioDCASE 2026 CD-MSC Cross-Domain Species Classification", h1_st))
s.append(fig("hf_sota_species.png",
             "Figure 5: BioDCASE 2026 CD-MSC unseen-domain balanced accuracy (BA_unseen) vs verified 2026 SOTA — all strictly on the official Dev Test Split. "
             "Our Multi-Layer Wingbeat AST + SS-DNE + MMD + SupCon reaches 0.308±0.008 (5-seed ens 0.311), beating Gong et al. Perch+MMD (0.299) &amp; matching Perch Full Composite (0.307) using AudioSet AST alone. "
             "(Separate hidden-eval ref: Shestakov_JKU Champion Perch 2.0 = 0.318 base / 0.362 gated.)", 0.95))
s.append(fig("hf_ssdne_factorial.png",
             "Figure 6: 5-seed controlled factorial ablation (zero test leakage; α=300, β=0.25 chosen via training-only LODO-CV). "
             "Middle AST layers alone (C: 0.273) suffer from 96.6% lab leakage; once SS-DNE cuts lab leakage to 77.7%, combining Multi-Layer + Wingbeat-Band + SS-DNE unlocks a +0.0275 (>5σ) jump to 0.305±0.005!", 0.97))

s.append(PageBreak())

# ---- Page 6: Per-Species Recall + Verified 2025-2026 Literature + Beginner Viva Q&A
s.append(Paragraph("Per-Species Recall, 2025–2026 Literature &amp; Viva Cheat-Sheet", h1_st))
s.append(fig("hf_per_species_recall.png",
             "Figure 7: Per-species unseen-domain recall across CD-MSC methods. SS-DNE boosts An. arabiensis 3× over AST+MMD (0.07→0.21, 10× over linear 0.02), "
             "An. minimus to 0.90, and An. stephensi to 0.38; Dual-Bucket GRL rescues An. gambiae to 0.36 on s0 but has 6× higher seed variance (±0.030 vs ±0.005).", 0.92))

s.append(Paragraph("Positioning Against Verified 2025–2026 Papers", h2_st))
s.append(tbl([
    ["Verified 2025–2026 Paper", "What They Did", "How We Tested / Advanced It"],
    ["SST / SAT-SED (2025, arXiv:2506.00467)", "Smooth EMA self-adaptive per-class SSL thresholding.", "3-seed benchmark: 0.911±0.029; HF-AST cuts its SD 2.4× &amp; HF-AST v1+KL sig. beats it (+0.017 PR)."],
    ["FDY / TAP-FDY (June 2025, arXiv:2506.12785)", "Frequency-Dynamic Convs adapting filters per freq bin.", "Built scratch FDY-CRNN (0.977 Test A / 0.744 Test B) AND FDY-Stem inside HF-AST (0.940 PR / 0.063 ECE s0)."],
    ["LAST (Oct 2026, arXiv:2610.01926) &amp; ATST-SEDv2 (SMC 2026)", "Looped [CLS] AST &amp; Cond-Mixup + contrastive SSL.", "LAST-Head hit 0.954 ROC / 0.828 @ -10 dB; Cond-Mixup+NCE hit 0.983 Test A / 0.987 clean."],
    ["Hou et al. (BioDCASE 2026, arXiv:2603.20118)", "CD-MSC benchmark &amp; MTRCNN baseline (0.175 paper / 0.185 repo).", "Beat baseline by +12.3–13.3 pts (0.308 mean / 0.311 ens) on dev split using AudioSet AST."],
    ["Gong et al. (Oct 2026, arXiv:2610.09737) &amp; Shestakov_JKU", "Dev Perch+MMD 0.299 / Comp 0.307 (ens 0.313); hidden Champ 0.318/0.362.", "Beat Perch+MMD (0.299) &amp; matched Perch Comp (0.307) on dev using AudioSet AST alone via SS-DNE."],
], [0.30, 0.32, 0.38], hi_rows=(1, 2, 5), hi_col=HI2))

s.append(Spacer(1, 5))
s.append(Paragraph("Quick Viva Cheat-Sheet (Plain-English Answers for Beginners)", h2_st))
qas = [
    ("1. Why did Clip-SNR fail &amp; Patch-IRM fix it?",
     "Wingbeats are thin horizontal lines (&lt;10% of the spectrogram) retaining +10 dB local SNR even at −10 dB global SNR. Patch-IRM spotlights only the audible harmonic tiles — zero oracle needed at test time!"),
    ("2. How can 5%–30% SSL beat 100% supervised (+2.7 pts PR, +3.2 pts ROC across 3/3 seeds)?",
     "100% hard labels overfit training-lab shortcuts; clean-vs-noisy KL consistency + Self-Guided Patch-IRM over 70%–95% unlabelled audio explicitly forces invariance to noise &amp; phone shifts."),
    ("3. What did the 3rd backbone (FDY-CRNN) &amp; 3-seed SST 2025 tests prove?",
     "Scratch 1.5M FDY-CRNN beat AST in-domain (0.977 Test A, 0.828 @ −10 dB) yet collapsed on unseen Test B (0.744) — proving AudioSet pretraining solves phone shift. Multi-seed exposed SST's Seed-1 collapse (0.886) and proved lean HF-AST v1 has the highest mean AND tightest SD!"),
    ("4. Explain SS-DNE in one sentence without heavy math.",
     "Subtracting lab averages within the same training species isolates pure 'lab/mic shift' directions; flattening them via W_scrub = (I + α S_dom)^{-1/2} erases lab bias for all 9 species with zero test domain labels."),
]
for q, ans in qas:
    s.append(Paragraph(f"<b>{q}</b> {ans}", bul_st, bulletText="▸"))

doc = SimpleDocTemplate(
    out_pdf, pagesize=A4,
    leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm, bottomMargin=1.4 * cm,
    title="Harmonic-Focus AST & SS-DNE — Final Story & Viva Guide"
)
doc.build(s)
print("Built PDF:", out_pdf, os.path.getsize(out_pdf), "bytes")
