# Experiment log

## 2026-12-19 — Frozen-feature setup and pilot

### Backbones (src/backbones.py)

| key | weights | pretraining | params |
|---|---|---|---|
| resnet50_in1k | timm `resnet50.tv_in1k` | supervised ImageNet-1k (closest to Khatun et al. 2025's ResNet50) | 25.6M |
| vitb16_in21k | timm `vit_base_patch16_224.augreg2_in21k_ft_in1k` | supervised ImageNet-21k→1k (architecture-matched control for the ViT FMs) | 86.6M |
| dinov2_s14 / dinov2_b14 | `facebook/dinov2-small` / `-base` | self-distillation, LVD-142M | 22.1M / 86.6M |
| clip_b16 | `openai/clip-vit-base-patch16` | image–text contrastive, WIT-400M | 86.2M |
| siglip_b16 | `google/siglip-base-patch16-224` | image–text sigmoid, WebLI | 92.9M |
| mae_b16 | `facebook/vit-mae-base` (mask_ratio=0 at feature time) | masked autoencoding, ImageNet-1k | 86.4M |

Input: canonical 28×28 → bicubic to 224×224 → 3 channels → each model's own mean/std.
Stored per image: `cls` (CLS; CLIP post-LN CLS; SigLIP MAP-head output) and `mean` (final patch tokens); ResNet `gap`.

### Pilot (BanglaLekha, 60 train/class; 20/class of val pick weight decay, another 20/class score)

Accuracy (1,000 scored images, so ±~1.3 pt standard error):

| model | pool | white-on-black | black-on-white |
|---|---|---|---|
| siglip_b16 | cat | 0.795 | 0.800 |
| mae_b16 | cat | 0.786 | 0.781 |
| dinov2_b14 | cat | 0.784 | 0.764 |
| clip_b16 | cat | 0.771 | 0.783 |
| dinov2_s14 | cat | 0.756 | 0.753 |
| vitb16_in21k | cat | 0.743 | 0.761 |
| resnet50_in1k | gap | 0.689 | 0.698 |

Full table: `runs/pilot_probes.csv`.

**Decisions**
- **Polarity:** no consistent effect (mean difference −0.04 pt; black-on-white better in 8/19 model×pool cells, all within noise) → keep images as stored (white ink on black); one fewer transformation. Possible robustness footnote in the paper.
- **Pooling:** `cat` = [CLS ; mean-patch] is best or tied for every ViT → used for all ViTs (also DINOv2's standard linear-eval protocol). ResNet: global average pool.
- Early signal (not a result yet): every FM ≈ 75–80% with 60 labels/class vs 69–70% for the ImageNet ResNet.

### Compute
- GTX 1650 (laptop, 50 W): fp32 only. **fp16 autocast gives NaN features on GTX 16xx** (known Turing-16xx issue) and is slower. Measured ViT-B ≈ 20–35 img/s, so full extraction (333k images × 7 models) ≈ 20 h locally → run on Kaggle T4×2 with fp16. `extract_features.py --amp` checks fp16 against fp32 on the first batch (min cosine > 0.995) and aborts otherwise. Verified the check fires on the GTX 1650.
- Determinism: re-extracting the pilot through the Kaggle job wrapper reproduced features to within fp16 rounding (max |Δ| = 0.0039).

### Probe protocol (src/probe.py, scripts/run_probes.py)
- Multinomial logistic regression, features standardised with train statistics, full-batch L-BFGS (strong Wolfe, ≤300 iterations per penalty), L2 penalty from {1e-1 … 1e-7}, chosen by validation accuracy, warm-started from strong to weak.
- Sanity check on synthetic data: separable → 99.6%, shuffled labels → 2.8% (chance 2%).
- `full`: whole train split. `budget`: k ∈ {1, 2, 5, 10, 20, 50, 100, 200, 500} per class × 5 seeds. Draw depends only on (dataset, k, seed), so every backbone sees the same images (paired comparison).
- Weight decay is chosen on the full validation split even at small k (same for every method). State this in the paper.
- Every probe is scored on the test split of all three datasets → in-domain and cross-dataset from one run.
- Full-probe test predictions are saved, for bootstrap CIs (writer-clustered where writers exist) and error analysis.

## 2026-12-21 — Kaggle runs and CNN baseline

### Kaggle
- Private dataset `antareepghosh/bhcr-processed` (3 npz, 71 MB). Kernel `bhcr-extract` (T4×2, fp16, 4 h cap) pushed.
- Kaggle environment: torch 2.11.0+cu130, transformers 5.20.2, timm 1.0.30 (local: transformers 5.27.1, timm 1.0.32). fp16 check passes: min cosine 0.99998 (DINOv2-B), 0.99999 (CLIP).
- Windows quirk: Kaggle CLI 2.2.5 fails on `-p some/relative/path` (it builds a temp file name from the path). Run it from inside the folder with `-p .`.
- The token lives in `D:\SELF_PROJECTS\research\kaggle_token.txt` (outside the project). Commands read it into `KAGGLE_API_TOKEN`.

### CNN from scratch (src/cnn.py, scripts/run_cnn.py) — local GTX 1650
- VGG-style, 3 stages (32/64/128), GAP, dropout 0.3: 293k params. Native 28×28 input.
- Training: AdamW lr 2e-3, wd 5e-4, one-cycle schedule, batch 128, label smoothing 0.1, GPU random affine (rot ±10°, scale 0.9–1.1, shear ±5°, shift ±2 px). Length max(2000 steps, 30 epochs). Best-val checkpoint, evaluated every 250 steps.
- Same budget draws as the probes. Full data: seeds 0–2.
- Smoke test, BanglaLekha k=10 seed 0: val 80.5%, test 82.7% (→Ekush 80.5%, →AIBangla 53.7%). 62 s.
  **Already above the frozen-FM probes at 60/class in the pilot (~78%).** If this holds, the fair FM comparison is fine-tuning with the same augmentation, not only linear probes. Planned for Kaggle.
- Caveat for every method: model selection uses the full validation split even at small k. State it in the paper. Possibly add a "small-val" variant later.
