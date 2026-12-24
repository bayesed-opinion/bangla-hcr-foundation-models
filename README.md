# Do Vision Foundation Models Read Bangla Handwriting?

Frozen features, fine-tuning (full and LoRA) and cross-dataset generalisation of vision foundation models
(DINOv2, CLIP, SigLIP, MAE) vs ImageNet baselines and a small CNN trained from scratch, for isolated
Bangla handwritten character recognition on the 50 basic characters shared by BanglaLekha-Isolated,
Ekush and AIBangla.

## Questions
- **RQ1** With frozen features and a linear probe, do foundation models transfer to Bangla characters
  better than ImageNet models, and than a small CNN trained from scratch?
- **RQ2** Which pretraining objective (self-distillation, masked reconstruction, image–text) transfers best?
- **RQ3** How do frozen, LoRA-adapted and fully fine-tuned models compare from 1 labelled image per
  character up to the full training set?
- **RQ4** How much accuracy is lost when training on one dataset and testing on another, and does
  stroke-width normalisation reduce the gap?

## Data
| Dataset | Source | Licence |
|---|---|---|
| BanglaLekha-Isolated v2 | Mendeley Data, doi:10.17632/hf6sf8zrkc.2 | CC BY 4.0 |
| Ekush | rabby.dev/ekush (Google Drive) | CC BY-NC-SA 4.0 (annotations) |
| AIBangla (basic characters) | Mendeley Data, doi:10.17632/hf2tt9kxkn.1 | CC BY 4.0 |

The datasets are **not** redistributed here. `scripts/download_data.py` fetches them (checksums verified
where published); `splits/` contains our exact train/val/test assignment for every image (writer-disjoint
for BanglaLekha and Ekush, stratified random for AIBangla, which has no writer IDs).

## Reproducing the results
Linux, one CUDA GPU (results were produced on a single NVIDIA A100 80 GB and Kaggle T4 GPUs).
```bash
bash scripts/setup_server.sh                    # .venv with pinned packages; checks the GPU
. .venv/bin/activate
python scripts/download_data.py                 # ~1.8 GB
python scripts/build_arrays.py                  # canonical 28x28 arrays -> data/processed/, splits/
python scripts/verify_arrays.py                 # consistency checks ("ALL CHECKS PASSED")

# frozen features + linear probes (all budgets, 5 label draws), small CNN baseline
python scripts/extract_features.py --subset full --amp
BHCR_RUNS=runs/v5 python scripts/run_probes.py
BHCR_RUNS=runs/v5 python scripts/run_cnn.py

# fine-tuning grid: 6 ViTs x {full FT, LoRA} + ResNet-50 full FT, 3 datasets, 10 budgets, 3 seeds
# (learning rates in runs/ft_lrs.json, chosen by scripts/run_finetune.py --mode pilot + choose_ft_lr.py)
echo 10 > runs/a100/BUDGET_GB                   # GPU memory budget for the scheduler (GB)
python scripts/a100_grid.py                     # resumable; bash scripts/resume_grid.sh after interruptions
python scripts/a100_grid.py --merge --out runs/v5

# tables, figures, error analysis
BHCR_RUNS=runs/v5 python scripts/analyze.py     # -> runs/v5/tables, runs/v5/figures
BHCR_RUNS=runs/v5 python scripts/error_analysis.py

# stroke-width normalisation ablation
python scripts/build_stroke_norm.py             # -> data/processed_sw/
BHCR_DATA=data/processed_sw BHCR_FEATURES=features_sw python scripts/extract_features.py --subset full --amp
BHCR_DATA=data/processed_sw BHCR_FEATURES=features_sw BHCR_RUNS=runs/sw python scripts/run_probes.py --skip-budgets
BHCR_DATA=data/processed_sw BHCR_RUNS=runs/sw python scripts/run_cnn.py --skip-budgets
```

## Preprocessing note
All images are brought to 28 × 28 (Ekush's only resolution) by the same pipeline (`src/preprocess.py`).
An earlier version of the speck filter erased small marks such as the nukta dot of ড় ঢ় য় in AIBangla
photographs; `scripts/check_dots.py` measures this, and the current filter keeps compact marks next to
the character. All reported results use the corrected (v5) data; `runs/v4/` keeps the earlier results
for comparison.

## Layout
```
src/       preprocessing, backbones, linear probe, CNN, fine-tuning (full / LoRA), stroke normalisation
scripts/   one script per step (download, build, extract, probes, CNN, fine-tuning grid, analysis)
splits/    per-image split assignment (released)
runs/      results: v5/ (main), sw/ (stroke-width ablation), a100/ (fine-tuning per task), v4/ (pre-fix)
notes/     literature review, data notes, experiment log (every decision and number), figures
paper/     draft
```
`scripts/kaggle_job.py` is how the frozen-feature runs were first executed on Kaggle; it is not needed
to reproduce the results.
