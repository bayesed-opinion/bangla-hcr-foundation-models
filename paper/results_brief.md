# Results brief (read this first, 28 Dec)

Everything below comes from corrected (v5) data, all 39 fine-tuning tasks (1,170 runs, none collapsed),
the frozen-probe and CNN runs, and the stroke-width ablation. Exact tables: `runs/v5/tables/`
(in-domain with CIs: `indomain.md`; key comparisons: `pairs_key.md`; cross-dataset: `cross.md`;
label budgets: `budgets.csv`), errors: `runs/v5/tables/errors/`, ablation: `runs/sw/tables/stroke_ablation.md`.
Figures: `runs/v5/figures/` (paper figure: `label_efficiency_main.pdf`).

## The five findings

1. **Frozen foundation models are not enough.** Used frozen with a linear classifier, the best model
   (MAE: 92.5 / 95.1 / 86.6 % on BanglaLekha / Ekush / AIBangla) is significantly below a 0.29M-parameter
   CNN trained from scratch (96.1 / 97.7 / 93.6 %), by 2.6–7.1 points. All foundation models beat
   frozen ImageNet ResNet-50 (87.1 / 91.0 / 77.6), so Khatun et al.'s "weak ImageNet transfer" holds for
   frozen CNN features.

2. **Fine-tuning closes the gap; the objective then barely matters.** Every fine-tuned model reaches
   95.8–96.4 / 97.6–97.9 / 92.8–94.7 %. Best: ImageNet-21k ViT-B full FT (96.4 / 97.9 / 94.7), +0.4* / +0.1 /
   +1.1* over the CNN (* = significant). Fine-tuned ResNet-50 equals the CNN. LoRA (1.1–2.8 % of weights trained)
   is within 0.5 points of full FT on the scans and ~1 point on AIBangla.

3. **Few labels: foundation models matter most.** Mean over datasets at 5 labels per character:
   DINOv2-B FT 79.9, SigLIP FT 78.1, ImageNet ViT-B FT 73.8, ResNet-50 FT 73.9, CNN 64.4, best frozen probe
   (SigLIP) 54.5. At 10: 87.0 / 85.7 / 83.8 / 83.7 / 77.7 / 64.5. By 500 labels all trained systems are
   within ~1 point (94.8–95.9). DINOv2-B with 5 labels beats the CNN with 10.

4. **Across datasets, pretrained transformers generalise best.** Mean accuracy on the other two datasets
   (full training data): fine-tuned transformers 91.8–92.6 % (96 % of in-domain retained), ResNet-50 FT 91.1
   (95 %), CNN 90.5 (94 %), frozen probes 71.9–83.4 (84–92 %). Scans → AIBangla is hardest: 84.9–86.0 for
   fine-tuned transformers vs 82.0 for the CNN. Transfer is asymmetric: AIBangla → scans ~95 %.

5. **Errors are shared; preprocessing matters.** All 21 systems confuse the same pairs (per-class error
   correlation median 0.85–0.90; ণ–ন, ড–ভ, খ–থ in every system's top ten; hardest: য খ ভ ম স). Stronger
   systems concentrate errors on these pairs (33–38 % of errors in the top-10 pairs vs 22–27 % for probes).
   Our first preprocessing erased the nukta dot (ড় ঢ় য়) in up to 41 % of AIBangla images; fixing it raised
   every AIBangla result by 1.2–2.4 points.

## Stroke-width ablation (RQ4 follow-up)
Redrawing all characters with one pen width (`src/stroke.py`): in-domain accuracy drops 1.6–1.9 points for
every system except ResNet-50; cross-dataset accuracy rises for frozen ResNet-50 (+4.0) and slightly for
image-only frozen transformers (~+1), not for CLIP/SigLIP, and falls for the CNN (−1.4).
Fine-tuned DINOv2-B LoRA: −2.0 in-domain, −2.2 across datasets, −3.2 scans → AIBangla (all 9 pairs significant).
Rule: normalisation helps only frozen, thickness-sensitive features; it hurts every model trained on the task.
→ Stroke width is not the main cause of the scans ↔ photographs gap.

## Caveats to state in the paper
- 28 × 28 resolution (Ekush's only size) may hide fine detail and could change rankings at higher resolution.
- AIBangla has no writer IDs: random split, in-domain accuracy may be slightly optimistic.
- Ekush splits use form IDs (~4,460) rather than verified writer IDs (paper reports 3,086 writers).
- Learning rates were tuned on one dataset (BanglaLekha, 50 labels/class); every choice was bracketed.
- Only the 50 basic characters; no compound characters or digits.
- Probes at full data are a single deterministic fit; CIs come from the writer-clustered bootstrap.

## Numbers you might quote
- Models trained in total: ~2,300 (966 probes, 144 CNNs, 1,170 fine-tuned networks, ablation runs).
- GPU: a single NVIDIA A100 (80 GB) and Kaggle T4 GPUs.
- Seeds: probes 5 label draws per budget; CNN 5 per budget, 3 at full data; fine-tuning 3.
