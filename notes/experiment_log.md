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

## 2026-12-21 — Linear-probe results (Kaggle `bhcr-probes` v2; tables in runs/tables/)
v1 crashed: the dataset lookup matched the extract kernel's feature files of the same name. Fixed by requiring the parent folder `bhcr-processed`.
2,898 rows = 7 models × 3 datasets × 46 probes × 3 eval sets. Extraction took 56 min on T4×2; probes about 1.5 h.

**Full data, in-domain test accuracy % [writer-clustered 95% CI]**

| Backbone | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| ResNet-50 (IN-1k) | 86.81 [85.55, 87.92] | 91.03 [90.25, 91.81] | 75.88 [75.13, 76.66] |
| ViT-B/16 (IN-21k) | 89.96 [88.92, 91.02] | 93.78 [93.16, 94.39] | 82.48 [81.84, 83.17] |
| DINOv2-S/14 | 89.93 | 93.53 | 81.65 |
| DINOv2-B/14 | 90.55 | 94.12 | 82.74 |
| CLIP ViT-B/16 | 91.23 | 94.46 | 83.69 |
| SigLIP ViT-B/16 | 91.55 | 94.29 | 83.53 |
| MAE ViT-B/16 | **92.34** [91.48, 93.21] | **95.11** [94.60, 95.62] | **85.18** [84.58, 85.78] |
| *CNN from scratch, 28×28 (3 seeds, mean ± sd)* | *96.10 ± 0.02* | *97.74 ± 0.08* | *91.99 ± 0.07* |

Macro-F1 ≈ accuracy everywhere (within 0.05 pt).

**Findings so far**
1. RQ1: every ViT beats the ImageNet ResNet-50 by 3–9 pt. But the *supervised* ViT-B (IN-21k) is as good as DINOv2-S/B (differences −0.8 to +0.6 pt). The architecture and pretraining scale matter more than "foundation model" per se. CLIP/SigLIP/MAE add a further +0.5 to +2.7 pt (significant).
2. RQ2: **MAE is the best frozen backbone with full data on all three datasets, significantly** (paired cluster bootstrap): +0.8–1.7 pt over SigLIP/CLIP, +1.0–2.4 over DINOv2-B. This supports Garrido-Muñoz & Calvo-Zaragoza (2026). Notable because MAE is usually *weak* under linear probing on natural images.
3. RQ3: at small budgets the ranking flips. **SigLIP is best for k ≤ 20–50** (e.g. BanglaLekha k=1: 30.4 vs MAE 23.4), and MAE overtakes from about k=100. Draw-to-draw variation is tiny (narrow min–max bands).
4. RQ4 (full-data probes, mean over the 6 off-diagonal pairs): SigLIP keeps the most across datasets (82.3% cross vs 89.8% in-domain, 92% retained). MAE 80.7 (89%), ResNet 70.9 (84%). AIBangla (photographed) is the hardest target and source.
5. **The CNN from scratch beats every frozen probe at every budget ≥ 5/class**, by a lot. BanglaLekha k=10: CNN 82.2 vs best probe 67.1. k=50: 92.1 vs 81.6. Full: 96.1 vs 92.3. Frozen FMs win only at k = 1–2 (SigLIP 30.4 vs CNN 27.1 at k=1). The CNN also transfers better (BanglaLekha→Ekush 96.4, →AIBangla 80.0).
   ⇒ Frozen features are not competitive for this task. The fair test of "do FMs help?" is fine-tuning (full and LoRA) with the same augmentation. Next on Kaggle.

### CNN baseline complete (runs/cnn.csv, 432 rows; about 3 h on the GTX 1650)
In-domain accuracy %, mean of 5 draws (full: 3 seeds):

| k | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 500 | full |
|---|---|---|---|---|---|---|---|---|---|---|
| BanglaLekha | 27.1 | 43.7 | 69.4 | 82.2 | 88.6 | 92.1 | 93.4 | 94.3 | 95.3 | 96.1 |
| Ekush | 31.0 | 46.2 | 74.2 | 85.7 | 91.9 | 94.6 | 95.6 | 96.4 | 97.1 | 97.7 |
| AIBangla | 15.6 | 26.5 | 47.7 | 63.0 | 74.1 | 81.1 | 85.0 | 87.2 | 90.3 | 92.0 |

Cross-dataset, full data (rows = train, cols = test): AIBangla→BanglaLekha 92.5 / →Ekush 94.3; BanglaLekha→AIBangla 80.0 / →Ekush 96.3; Ekush→AIBangla 79.6 / →BanglaLekha 94.4.
Mean cross 89.5 vs in-domain 95.3 (94% retained, the best of all methods).
**Asymmetry:** training on the varied, photographed AIBangla transfers well to the clean scans. Scans → photos loses about 16 pt. This is a candidate discussion point (training-data diversity > quantity).
Figure: notes/figures/label_efficiency.png now includes the CNN (black).

## 2026-12-21 — Fine-tuning setup (src/finetune.py, scripts/run_finetune.py)
- Head: [CLS ; mean-patch] → LayerNorm → Linear(50). Same input pipeline as the CNN: 28×28 random affine → bicubic to 224 → model normalisation. fp16 autocast + GradScaler, grad-clip 1.0, AdamW (wd 0.05 on backbone weights for FT; 0 for LoRA), head LR 1e-3, 10% warmup + cosine, batch 64, label smoothing 0.1.
- LoRA: own implementation, rank 16, α=16, dropout 0.1, on all attention projections of the 12 blocks (q, k, v, out; timm fused qkv + proj). The count of targeted layers is asserted per family (24 timm, 48 HF).
- Checkpoint selection: best of 5 evaluations on a fixed val subset (40/class = 2,000 images).
- Steps: max(400, min(5 epochs, cap)). Cap 2,000 in the main runs.
- **transformers 5 "hub kernels"**: on by default; they download and run layer code from the Hub when a model enters training mode (blocked locally by its trust check). Disabled via `USE_HUB_KERNELS=NO`, `use_kernels=False` at load time, and an assertion. Pilot features re-extracted with kernels off are identical to the stored ones.

### LR pilot v1 (BanglaLekha, k=50, 400 steps, val accuracy on the 2,000-image subset)

| model | FT 1e-5 | 3e-5 | 1e-4 | LoRA 2e-4 | 6e-4 | 2e-3 | FT img/s | FT peak GB |
|---|---|---|---|---|---|---|---|---|
| DINOv2-B | 90.5 | 92.2 | 92.9 | 88.1 | 90.0 | 92.5 | 72 | 8.7 |
| MAE | 84.2 | 88.1 | 91.8 | 84.1 | 87.9 | 90.5 | 96 | 6.8 |
| SigLIP | 89.9 | 91.6 | 92.3 | 88.2 | 90.2 | 91.3 | 87 | 6.8 |
| ViT-B IN-21k | 88.9 | 90.7 | 92.6 | 86.8 | 88.7 | 90.7 | 99 | 6.2 |

Every best LR was at the top of the grid → extended the grid (FT 3e-4, 1e-3; LoRA 6e-3, 2e-2) before the main runs.
A trimmed main-run budget (fewer seeds, 2,000-step cap) was briefly configured and reverted: the user rules out shrinking the plan.
Already at k=50 every fine-tuned model (90–93% val) is far above its frozen probe (76–82% test) and close to the CNN (92.1% test).

### LR pilot v2 (grid extended upward)
- Diverged (loss → non-finite, val ≈ chance): DINOv2-B FT 3e-4 and 1e-3; LoRA 6e-3 for DINOv2-B, MAE and ViT-B; ViT-B LoRA 2e-2.
- MAE FT peaks at **3e-4** (92.6) > 1e-4 (91.8) > 1e-3 (90.4). ViT-B FT: 1e-4 (92.6) > 3e-4 (91.2) > 1e-3 (88.1).
- Bracketed optimum: FT 1e-4 (DINOv2-B, ViT-B), 3e-4 (MAE). LoRA 2e-3 (DINOv2-B, MAE, ViT-B).
- **Bug:** a diverged run raised an exception and killed that GPU's process, so SigLIP's higher LRs never ran. Fixed: train() now records `diverged=True` and the job continues (unit-checked). SigLIP FT 3e-4 / LoRA 6e-3 rerun as ftpilot v3.
- ftpilot v3 (SigLIP only): FT 3e-4 → 92.2 (vs 1e-4 92.3, a tie within noise); LoRA 6e-3 diverged (2.95%). The divergence fix worked: the job completed and exited 0.
- **Chosen LRs** (runs/ft_lrs.json, all now bracketed): FT 1e-4 (DINOv2-B, SigLIP, ViT-B), 3e-4 (MAE); LoRA 2e-3 (all four).
- Still to tune if the full grid runs: DINOv2-S, CLIP, ResNet-50 (FT). If the main runs move to an A100 in bf16, spot-check the chosen LRs there (they were chosen under fp16).

### LR pilot v4 (2026-12-22): DINOv2-S, CLIP, ResNet-50
Grid FT {3e-5,1e-4,3e-4,1e-3,3e-3}, LoRA {6e-4,2e-3,6e-3}; BanglaLekha k=50, 400 steps, val acc.
Code change: FineTuner head now concatenates all pooled features (ViTs [cls;mean] unchanged, ResNet gap); LoRA skipped for ResNet.
- DINOv2-S FT: 3e-5 91.45; 1e-4 and above collapse to ~3-6% (finite loss, NOT caught by the diverged flag). LoRA: 6e-4 90.45, 2e-3 90.85, 6e-3 collapses.
- CLIP FT: 3e-5 91.70, 1e-4 91.25, 3e-4+ collapse. LoRA: 6e-4 89.95, 2e-3 91.55, 6e-3 collapses.
- ResNet-50 FT: 3e-5 83.2, 1e-4 89.25, 3e-4 91.5, 1e-3 91.8, 3e-3 90.9 -> 1e-3.
- Throughput T4: DINOv2-S ~180 img/s (4.2 GB), CLIP ~85 (7.6 GB), ResNet-50 ~199 (3.6 GB).
- DINOv2-S and CLIP FT best at grid edge (3e-5) -> v5 tests 1e-5.
- Note for the paper: too-high LRs collapse to chance rather than producing NaN; report this, and check main-run val curves for collapse.

### LR pilot v5 (2026-12-22): lower edge for DINOv2-S and CLIP FT
- DINOv2-S FT 1e-5: 89.15 (< 91.45 at 3e-5); CLIP FT 1e-5: 90.45 (< 91.70 at 3e-5). Both 3e-5 choices now bracketed.
- runs/ft_lrs.json is FINAL for all 13 model+method pairs (6 ViTs x {ft, lora} + ResNet-50 ft).

## Move to a shared A100 80 GB (2026-12-22)
- The fine-tuning grid runs on a single shared A100: `scripts/a100_grid.py` (scheduler), `scripts/setup_server.sh`, handoff in `CLAUDE.md`.
- Grid, nothing trimmed: 13 model+method pairs x 3 datasets x budgets {1,2,5,10,20,50,100,200,500,full} x seeds {0,1,2} = 1170 runs. Budget runs are tested in-domain; full-data runs on all 3 test sets.
- Memory: the sum of hard per-process caps (BHCR_GPU_MEM_GB -> set_per_process_memory_fraction; 1.15 x pilot peak + 1 GB) stays <= 17.5 GB, with at most 3 processes, nice 19, and a free-memory check before each start. Cap verified on the laptop (OOM at exactly the set limit).
- Precision unchanged (fp16 autocast + GradScaler, as in the LR pilots), so the LRs carry over.

### A100 setup and checks (2026-12-22)
- Server: A100-SXM4-80GB (driver 550, MIG off; other users hold ~25-45 GB), 256 CPU cores under heavy shared load. Env: uv venv, Python 3.12.16, torch 2.11.0+cu128 (same torch as laptop/Kaggle), transformers 5.27.1, timm 1.0.32.
- Smoke (50 steps): ViT-B LoRA 433 img/s, peak 4.6 GB; DINOv2-B FT 298-319 img/s, peak 8.8 GB (cap 11). Both under their caps. DINOv2-B FT stays at chance in 50 steps (too few steps; main runs use >= 400).
- Reproduction of Kaggle pilot runs (BanglaLekha k=50, 400 steps, lr 1e-4): DINOv2-B FT val 92.75 (Kaggle T4: 92.85); ViT-B FT 92.10 (Kaggle: 92.60). Differences are 2 and 10 of 2000 val images -> LRs carry over.
- CPU threads: the default 256 torch threads on the loaded node made a 100-step run take 1.7 min vs 0.4 min with OMP_NUM_THREADS=8 (similar img/s) -> the scheduler sets 8 threads per task. One earlier run dropped to 56 img/s under contention: throughput depends on how busy the node is.
- Budget (2026-12-22): the user's whole container must stay <= 20 GB, so the project budget lives in runs/a100/BUDGET_GB (user-set; lowering it stops the newest tasks immediately, and they resume). Each process counts as its cap + 1 GB (CUDA context measured 0.49-0.52 GB on quiet readings). Scheduler logic tested with dummy tasks (budget 20 -> 8 -> 20); this found and fixed an endless-loop bug in the stop path.
- Time estimate from A100 speeds (~4.5x T4): 48 GPU-hours with one process at a time (my earlier 30-40 h figure was too low).
- Project budget set to 10 GB by the user (2026-12-22). DINOv2-B FT (footprint 12.0 GB) and CLIP FT (10.8 GB) only fit with gradient checkpointing (src/finetune.py, --grad-ckpt / BHCR_GRAD_CKPT; recorded per row in the grad_ckpt column). The scheduler enables it only for a pair that doesn't fit the budget otherwise.
- Checkpointing equivalence (BanglaLekha k=50, 400 steps, lr 1e-4): DINOv2-B FT val 92.70 (no ckpt on A100 92.75, Kaggle 92.85), peak 3.7 GB (vs 8.7), 315 vs 409 img/s; CLIP FT val 91.45 (Kaggle 91.25), peak 3.6 GB (vs 7.6). Same results within run-to-run noise. Peaks -> runs/a100_ckpt_peaks.json.
- A first checkpointing test hung ~10 min in Lustre I/O wait (cl_sync_io_wait) while paging in torch's .so files from the shared home filesystem; it recovered by itself. A stall only pauses a run.

## 23 Dec 2026: container restart, CPU starvation fix, AIBangla dot fix (v5 preprocessing)
- The lab restarted all containers on 22 Dec ~11:31 (clearing cache; this happens from time to time). Everything stopped; only one grid run had finished. `scripts/resume_grid.sh` now (re)starts the grid; restarts are logged in runs/a100/restarts.log.
- Speed: the first grid run trained at 44 img/s (18.4 min/run). Cause: CPU starvation at nice 19 with 8 threads on the busy node (GPU idle). Benchmark (DINOv2-S LoRA, 60 steps, batch 32): nice 19 + 8 threads 5.1 min wall; nice 19 + 1 thread 1.5 min; nice 0 + 1 thread 0.2 min (train img/s ~330 in all three). Grid now runs at normal priority with 1 thread per process: DINOv2-B FT (checkpointing) runs take ~1 min at ~470-565 img/s.
- Error analysis (scripts/error_analysis.py) found AIBangla's top confusions were nukta pairs (ড–ড়, ঢ–ঢ়, য–য়). scripts/check_dots.py on the raw photos: the v4 speck filter (components < 0.2% of the image) erased the dot in 27.5% (ড়), 36.4% (ঢ়), 41.3% (য়) of test images vs 7.8/10.1/17.3% for the dotless partners (median dot = 0.07-0.11% of the image). notes/figures/dot_check.png shows raw vs v4 vs v5.
- v5 filter (src/preprocess.py speck_filter): additionally keep a component >= 1% of the character's ink, compact (aspect <= 3), off the image edge, centred within the character box grown by 35%. First version (without the compact/off-edge rule) also rescued box-border fragments and shrank characters -> rejected. Final: dotted letters lose a mark in 10.6/11.7/8.5% vs partners 6.5/6.3/14.7% (no class-specific bias left). On 3,000 AIBangla images: 15.2% change; near-empty 0.73% -> 0.77%, blobs 0.10% -> 0.10%; most-changed classes ঁ 50%, ঢ় 39%, য় 37%. Residual box-border fragments (present in v4 too) remain: a known limitation.
- AIBangla rebuilt with v5, keeping each image's split (`build_arrays.py --keep-splits-from`): 79,835 kept, 72 now fail QC, 42 newly pass. Test 12,024 images. Old array kept as data/processed/aibangla_v4_dotloss.npz (+ splits/aibangla_splits_v4_dotloss.csv.gz). verify_arrays: all checks passed.
- BanglaLekha/Ekush: v5 must leave them unchanged (check pending: BanglaLekha raw re-download stalled; Ekush is native 28x28).
- Re-runs queued as scheduler extra jobs (runs/a100/extra_tasks.json, within the 10 GB budget via scripts/capped.py): features for all 7 backbones x 3 datasets, probes -> runs/v5, CNN -> runs/v5. Fine-tuning: AIBangla tasks held (runs/a100/HOLD) until now; BanglaLekha/Ekush full-data models save weights (runs/a100/<task>/ckpt) for re-scoring on the new AIBangla test.
- BanglaLekha check: v5 changes 1,342 of 98,950 images (1.36%; mean |diff| 5/255; QC rates identical; most-changed ষ ঈ ঝ উ ড় য় ট ঢ় at 2-3%). So BanglaLekha was rebuilt with v5 too (keep-splits; old array kept as banglalekha_v4.npz): all datasets share one pipeline. Ekush is provably unchanged (native 28x28: v4 only drops components < 1.6 px, v5 rescues only >= 4 px).
- Bug found by verify_arrays: keep-splits assigned the 5 newly-QC-passing BanglaLekha images at random, putting a writer in two splits. Fixed (a new image joins its writer's split); rebuilt; ALL CHECKS PASSED. No job had read the bad file.
- The one fine-tuning task trained on v4 BanglaLekha (dinov2_b14+ft banglalekha, 16 of 30 runs) was stopped and moved to runs/a100_v4_superseded/; it reruns on v5. Re-runs (features, probes, CNN on v5 for all datasets) started 04:59 as extra jobs.
- 23 Dec 05:35: AIBangla hold released (data fixed and verified); AIBangla tasks still run last.
- v5 CNN results (23 Dec, A100): AIBangla in-domain 91.99 -> 93.57 (+1.6); BanglaLekha->AIBangla 80.02 -> 82.27, Ekush->AIBangla 79.56 -> 81.72 (+2.2); AIBangla k=10 63.0 -> 65.4; BanglaLekha/Ekush in-domain unchanged (96.10 -> 96.10, 97.74 -> 97.66). The v4 dot loss cost ~1.5-2.5 points on every AIBangla result.
- v5 probes (23 Dec, A100 features): Ekush unchanged for all 7 backbones (|diff| <= 0.02 pts: confirms the A100 feature re-extraction reproduces Kaggle), BanglaLekha +0.06 to +0.28, AIBangla +1.24 to +1.75 (e.g. MAE 85.18 -> 86.56, DINOv2-B 82.74 -> 84.49). Rankings unchanged: MAE best probe in-domain, SigLIP best probe cross-dataset (92% retained), CNN above all probes (95.8 mean in-domain, 94% retained).
- v5 error analysis: on AIBangla the nukta pairs dropped from the top confusions (MAE: ঢ–ঢ় 13.7% -> 4.7%, ড–ড় 11.5% -> 4.4%, য–য় out of the top 10); the top pairs are now the same as in the scans (ড–ভ, ণ–ন, খ–থ). MAE per-class error correlation Ekush–AIBangla 0.48 -> 0.60.
- First fine-tuning task (DINOv2-S LoRA, BanglaLekha): k=10 86.3 (CNN 82.2, DINOv2-S probe ~67), full 96.1 (CNN 96.10), BanglaLekha->AIBangla 85.9 (CNN 82.3). No collapsed runs.

## 24 Dec 2026: grid restart, stroke-width ablation set up
- ~04:14 UTC the bhcr-grid tmux session and the user's other jobs were killed (not a container restart; cause unknown). Resumed at 04:23. The scheduler now skips already-complete tasks at start-up (was relaunching each finished task just to skip its runs).
- GPU now time-shared with another heavy job (100% utilisation, ~45 GB used by others): our throughput drops ~2-5x at times; nothing to do on our side.
- Stroke-width normalisation (src/stroke.py, scripts/build_stroke_norm.py): canonical 28x28 -> 112 bicubic -> Otsu -> skeletonize -> dilate (disk radius 2) -> blur -> 28. Calibrated radius 2: median ink BanglaLekha 0.130 -> 0.121, Ekush 0.154 -> 0.142, AIBangla 0.085 -> 0.116 (spread 0.069 -> 0.026). Also equalises stroke brightness; side effect: residual box-border fragments in some AIBangla images become solid lines. Arrays in data/processed_sw/ (same labels, splits, QC); preview notes/figures/stroke_norm_preview.png.
- Ablation queued as extra jobs: sw_features (7 backbones), sw_probes (full data, all test sets) and sw_cnn (full data, 3 seeds) -> runs/sw/. A fine-tuned model is added once the grid shows which is best.
- Stroke-width ablation, CNN (full data, 3 seeds): normalisation lowers accuracy everywhere. Mean in-domain 95.8 -> 94.0, mean cross-dataset 90.5 -> 89.1 (retained 94% -> 95%), scans->AIBangla 82.0 -> 80.3, AIBangla->scans 94.1 -> 92.7, AIBangla in-domain 93.6 -> 90.5. Stroke width does not explain the scans <-> AIBangla gap; redrawing strokes at 28x28 loses shape detail (and solidifies residual box fragments).
- Stroke-width ablation, probes (full data, one fit each): in-domain drops for every backbone (-0.1 ResNet to -2.0 DINOv2-B); cross-dataset mean rises for ResNet-50 (71.9 -> 75.9; scans->AIBangla 59.0 -> 64.5) and ViT-B (+1.1), changes by <= ~1 point for the foundation models (DINOv2-B +0.2, CLIP -0.2, SigLIP -0.8, MAE +0.9). The ~20-point scans->AIBangla gap for frozen features remains. Conclusion: stroke width explains a small part of the gap, mainly for weak (ImageNet ResNet) features; CIs still to be computed.
- Stroke ablation with paired writer-clustered bootstrap CIs (scripts/analyze_stroke.py -> runs/sw/tables/stroke_ablation.md): in-domain drop -1.6 to -1.9 for every system except ResNet-50 (-0.1), all significant. Cross-dataset: ResNet-50 +4.0 (6/6 pairs significant), ViT-B +1.1, DINOv2-S +0.8, MAE +0.9 (4-5/6 significant), DINOv2-B +0.2, CLIP -0.2, SigLIP -0.7, CNN -1.4 (6/6). Image-text models (CLIP, SigLIP) are already insensitive to stroke width; normalisation trades in-domain accuracy for small transfer gains only in thickness-sensitive features.
- 24 Dec: fine-tuned systems ranked by full-data mean cross-dataset accuracy are within 0.8 points (DINOv2-B LoRA 92.61 ... CLIP LoRA 91.84; CNN 90.5). DINOv2-B LoRA chosen for the stroke-width ablation (full data, 3 seeds, all datasets) -> runs/sw, queued as extra job sw_ft_dinov2b_lora.

## 24-25 Dec: grid complete (39/39 tasks, 1,170 runs, 0 collapsed), final analysis
- Merged -> runs/v5/finetune.csv (1,404 rows). analyze.py -> runs/v5/tables/{indomain,pairs_key,cross,budgets}, figures label_efficiency_main (paper), label_efficiency_ft (supplement), cross_retention.
- Frozen probes: MAE best in-domain (92.5/95.1/86.6), SigLIP best cross-dataset (92% retained); all probes 2.6-7.1 points below the CNN (significant).
- Fine-tuning: every FT/LoRA system 95.8-96.4 (BL), 97.6-97.9 (Ek), 92.8-94.7 (AI). Best (ViT-B IN-21k full FT) vs CNN +0.36* / +0.09 / +1.09*. ResNet-50 full FT = CNN. Full FT vs LoRA within 0.5 on scans, ~1 on AIBangla (FT better, mostly significant). After fine-tuning the pretraining objective barely matters in-domain.
- Label efficiency (mean over datasets): k=5 DINOv2-B FT 79.9, SigLIP FT 78.1, ViT-B IN-21k FT 73.8, ResNet-50 FT 73.9, CNN 64.4, best probe 54.5; k=10: 87.0 / 85.7 / 83.8 / 83.7 / 77.7 / 64.5; k=500 all 94.8-95.9.
- Cross-dataset (full data): fine-tuned transformers 91.8-92.6 mean cross, 96% retained; ResNet-50 FT 91.1 (95%); CNN 90.5 (94%); scans->AIBangla 84.9-86.0 vs CNN 82.0, ResNet-50 FT 83.0.
- Stroke ablation, fine-tuned DINOv2-B LoRA (full data, 3 seeds, runs/sw): in-domain 96.0 -> 94.0, cross 92.6 -> 90.5, scans->AIBangla 86.0 -> 82.8, AIBangla->scans 95.8 -> 93.9; all 9 pairs significant (-1.0 to -3.4). Conclusion: stroke normalisation helps only frozen, thickness-sensitive features (ResNet-50 probe +4.0 cross); it hurts every model trained on the task (CNN -1.4, DINOv2-B LoRA -2.2 cross).
- ALL EXPERIMENTS COMPLETE (24 Dec 22:30 UTC).

## 28 Dec 2026: external review (ChatGPT) addressed
- A: Table 1 lists QC exclusions (73 / 76 / 526) so counts reconcile. B: abstract no longer claims writer-disjoint splits for all datasets (Ekush by form, AIBangla random). C: the dot fix was found on test predictions but is a label-free rule chosen by inspection/ink statistics; re-checked on AIBangla validation images (`check_dots.py --split 1`): dotted 25.6–37.6% -> 8.2–11.0%, dotless 9.5–13.0% -> 8.1–9.1% (same as test). D: budgets = training labels; model selection uses validation labels (full split for probes/CNN, 40/class for fine-tuning), stated in method and limitations. E: MAE result described as consistent with, not caused by, its objective. F: method states the bootstrap units (writers/forms; images for AIBangla), seed-0 models, max seed SD 0.24, no multiple-comparison adjustment; key CIs in the text. Data availability statement added. Draft 3,082 words.
- Not adopted: the reviewer's own revised manuscript (adds references we could not verify and edits numbers without access to results).
- 28 Dec, second review round: fixed abstract claim (fine-tuned models within 0.8 points of the CNN, not 0.3: CLIP LoRA on AIBangla 92.84 vs 93.57); LoRA stated as transformer-only; contributions sentence qualifies splits; Ahamed et al.'s 1/5/10-shot and cross-dataset results acknowledged; added Raquib et al. (arXiv 2604.09717) and Islam et al. (BornoDrishti, EACL 2026 Industry, pp. 278-86), both verified; removed the claim that validation budgets favour the CNN/probes; "objective no longer matters" -> "differences become much smaller"; CI scope (one seed, test sampling; AIBangla image-level may be too narrow) and the test-set provenance of the dot fix added to the text/limitations. New: scripts/build_supplement.py -> paper/submission/supplementary_material.docx (S1 settings, S2 all 21 systems, S3 all train-test pairs, S4 stroke ablation). Draft 3,250 words.
- 29 Dec, third review round: verified in code that SigLIP uses the MAP-head pooled output + mean of all tokens (no CLS token assumed) and CLIP the post-layer-norm CLS; MAE loaded with mask_ratio=0.0 and an identity patch order (documented in S1). LoRA trainable share counted from the adapted models (runs/lora_param_counts.json): ViT-B 1.03 %, DINOv2-B 1.36 %, CLIP 1.37 %, SigLIP 1.27 %, MAE 1.37 % of the backbone, DINOv2-S 2.67 % (head included: 1.11–2.78 %); "under 2 %" claim replaced by 1.1–2.8 %. DINOv2-B LoRA stroke-ablation cross mean delta is exactly -2.156 (reviewer's -2.13 came from rounded table values). Claims narrowed: best frozen model (MAE) for the 2.6–7.1 gap; "checkpoints reach similar accuracy"; stroke harm stated for the two trained models tested; Ekush difference "not distinguishable from zero"; "shared visual difficulty". Supplement: S1 pooling/MAE/preprocessing/stroke parameters, S1b LoRA counts, S5 label-budget tables + supplementary_S5_label_budgets.csv (567 rows). Draft 3,285 words.
- 29 Dec 2026: submitted to Spectrum (paper + supplementary material). Copyright form to follow from the journal.
