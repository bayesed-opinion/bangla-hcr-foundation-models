"""Supplementary material (anonymous) for the submission: settings and complete result tables.

  python scripts/build_supplement.py   -> paper/submission/supplementary_material.docx

S1 settings (checkpoints, learning rates, LoRA, CNN, schedules, seeds); S2 full-data in-domain results for all
21 systems (mean ± sd over seeds, 95% CI, macro-F1); S3 all six directed cross-dataset transfers;
S4 stroke-width ablation. Numbers are read from runs/ (nothing is typed by hand).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_docx import set_fonts  # noqa: E402
from src.backbones import SPECS  # noqa: E402

DS = ["banglalekha", "ekush", "aibangla"]
NAMES = {"banglalekha": "BanglaLekha", "ekush": "Ekush", "aibangla": "AIBangla"}
SHORT = {"banglalekha": "BL", "ekush": "Ek", "aibangla": "AI"}
MODEL = {"resnet50_in1k": "ResNet-50 (IN-1k)", "vitb16_in21k": "ViT-B/16 (IN-21k)", "dinov2_s14": "DINOv2-S/14",
         "dinov2_b14": "DINOv2-B/14", "clip_b16": "CLIP ViT-B/16", "siglip_b16": "SigLIP ViT-B/16",
         "mae_b16": "MAE ViT-B/16", "cnn_scratch": "Small CNN (scratch)"}
ORDER = list(MODEL)[:-1]


def name(s: str) -> str:
    if "+" in s:
        m, meth = s.split("+")
        return f"{MODEL[m]}, {'full FT' if meth == 'ft' else 'LoRA'}"
    return MODEL[s] + ("" if s == "cnn_scratch" else ", frozen probe")


def systems() -> list[str]:
    return ORDER + ["cnn_scratch"] + [f"{m}+{x}" for m in ORDER for x in ("ft", "lora") if not (m.startswith("resnet") and x == "lora")]


def table(doc, rows, size=8.0, widths=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j)
            c.text = ""
            par = c.paragraphs[0]
            par.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            run = par.add_run(str(v))
            run.font.size = Pt(size)
            run.bold = i == 0
            if j > 0:
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if widths:
                c.width = Inches(widths[j])
    doc.add_paragraph()


def heading(doc, text):
    p = doc.add_paragraph()
    p.add_run(text).bold = True


def para(doc, text):
    p = doc.add_paragraph(text)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_after = Pt(4)


def main() -> None:
    doc = Document()
    set_fonts(doc)
    doc.styles["Normal"].paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.7))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Supplementary Material: Do Vision Foundation Models Read Bangla Handwriting?").bold = True

    # ---------- S1 settings ----------
    heading(doc, "S1. Models and training settings")
    lrs = json.loads((ROOT / "runs" / "ft_lrs.json").read_text())
    rows = [["Model", "Checkpoint", "Pretraining", "Parameters (M)", "LR full FT", "LR LoRA"]]
    for k in ORDER:
        s = SPECS[k]
        rows.append([MODEL[k], s.hub_id, s.pretraining if hasattr(s, "pretraining") else "", f"{s.params_m:g}" if hasattr(s, "params_m") else "",
                     f"{lrs.get(k + '+ft', ''):g}" if k + "+ft" in lrs else "–",
                     f"{lrs[k + '+lora']:g}" if k + "+lora" in lrs else "– (no attention layers)"])
    table(doc, rows, widths=[1.5, 3.2, 2.2, 0.9, 0.8, 1.2])
    for line in [
        "Input: canonical 28 × 28 image (white ink on black), bicubic resize to 224 × 224, replicated to three channels, each checkpoint's own normalisation. Features: [class token; mean of patch tokens] (ResNet-50: global average pooling).",
        "Frozen probe: features standardised; multinomial logistic regression trained with L-BFGS; weight decay chosen from {1e-1, …, 1e-7} on the full validation split.",
        "Full fine-tuning and LoRA: head = LayerNorm + Linear on the pooled features; AdamW, 10 % linear warm-up then cosine decay, batch 64, label smoothing 0.1, gradient clipping 1.0, fp16 mixed precision; steps = max(400, min(5 epochs, 2,500)); backbone weight decay 0.05 (full FT) / 0 (LoRA), head learning rate 1e-3, head weight decay 1e-4; best of five evaluations on 40 validation images per character. Augmentation: rotation ±10°, scale 0.9–1.1, shear ±5°, shift ±2 px. Gradient checkpointing (identical results, checked) for DINOv2-B and CLIP full FT.",
        "LoRA: rank 16, alpha 16, dropout 0.1 on the attention projections (query/key/value/output; timm ViT: qkv and proj) of every block; the encoder is otherwise frozen.",
        "Learning rates: pilot on BanglaLekha, 50 images per character, 400 steps; grids FT {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3}, LoRA {2e-4, 6e-4, 2e-3, 6e-3}; every chosen value has a worse value on each side.",
        "Small CNN (0.29 M parameters): three stages of [3×3 conv – BatchNorm – ReLU] × 2 then 2×2 max-pool, with 32 / 64 / 128 channels; global average pooling; dropout 0.3; linear layer to 50 classes. AdamW, one-cycle schedule, learning rate 2e-3, weight decay 5e-4, batch 128, 30 epochs (at least 2,000 steps), label smoothing 0.1, same augmentation; best checkpoint on the full validation split (evaluated every 250 steps).",
        "Label budgets k ∈ {1, 2, 5, 10, 20, 50, 100, 200, 500} per character, plus the full training set; draws seeded by (dataset, k, seed) and shared by all methods. Seeds: probes and CNN 0–4 per budget; fine-tuning 0–2; full-data CNN and fine-tuning 0–2.",
        "Software: PyTorch 2.11, transformers 5.27.1, timm 1.0.32. Hardware: a single NVIDIA A100 (80 GB) and Kaggle T4 GPUs.",
    ]:
        para(doc, line)

    # ---------- S2 in-domain ----------
    heading(doc, "S2. Full training set, in-domain test accuracy (%): mean ± sd over seeds [95 % CI of the seed-0 model] and macro-F1")
    ind = pd.read_csv(ROOT / "runs" / "v5" / "tables" / "indomain.csv")
    rows = [["System"] + [NAMES[d] for d in DS]]
    for s in systems():
        cells = []
        for d in DS:
            r = ind[(ind.system == s) & (ind.dataset == d)].iloc[0]
            sd = f" ± {100 * r.acc_sd:.2f}" if r.n_seeds > 1 else ""
            cells.append(f"{100 * r.acc:.2f}{sd} [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}]; F1 {100 * r.macro_f1:.2f}")
        rows.append([name(s)] + cells)
    table(doc, rows, size=7.5, widths=[2.4, 2.6, 2.6, 2.6])

    # ---------- S3 cross-dataset ----------
    heading(doc, "S3. Full training set, accuracy (%) on every train → test pair (trained systems: mean over three seeds)")
    cr = pd.read_csv(ROOT / "runs" / "v5" / "tables" / "cross.csv").set_index(["model", "train_ds"])
    pairs = [(t, e) for t in DS for e in DS]
    rows = [["System"] + [f"{SHORT[t]}→{SHORT[e]}" for t, e in pairs]]
    for s in systems():
        rows.append([name(s)] + [f"{100 * cr.loc[(s, t), e]:.1f}" for t, e in pairs])
    table(doc, rows, size=7.5, widths=[2.4] + [0.85] * 9)
    para(doc, "BL = BanglaLekha, Ek = Ekush, AI = AIBangla. Diagonal pairs (BL→BL, Ek→Ek, AI→AI) are in-domain.")

    # ---------- S4 stroke ablation ----------
    heading(doc, "S4. Stroke-width normalisation: accuracy change (normalised − original, points) per train → test pair, with 95 % paired bootstrap CI")
    sw = pd.read_csv(ROOT / "runs" / "sw" / "tables" / "stroke_ablation.csv")
    sw_sys = [s for s in systems() if s in set(sw.system)]
    rows = [["System"] + [f"{SHORT[t]}→{SHORT[e]}" for t, e in pairs]]
    for s in sw_sys:
        g = sw[sw.system == s].set_index(["train", "test"])
        rows.append([name(s)] + [f"{100 * g.loc[(t, e), 'delta']:+.1f} [{100 * g.loc[(t, e), 'ci_lo']:+.1f}, {100 * g.loc[(t, e), 'ci_hi']:+.1f}]"
                                 for t, e in pairs])
    table(doc, rows, size=7.0, widths=[2.0] + [0.9] * 9)

    cp = doc.core_properties
    cp.author = ""
    cp.last_modified_by = ""
    cp.title = "Supplementary material"
    out = ROOT / "paper" / "submission" / "supplementary_material.docx"
    doc.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
