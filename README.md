# Do Vision Foundation Models Read Bangla Handwriting?

Label efficiency and cross-dataset generalisation of frozen foundation-model features (DINOv2, CLIP, SigLIP, MAE) vs. supervised CNNs for isolated Bangla handwritten character recognition.

Target venue: *Spectrum* (Prasanta Chandra Mahalanobis Mahavidyalaya), the first paper in a planned series.

## Research questions
See `notes/literature_review.md` §4.
- **RQ1:** Do modern foundation models get past the weak ImageNet transfer reported by Khatun et al. (2025)?
- **RQ2:** Does pixel-reconstruction pretraining (MAE) beat DINOv2, CLIP and SigLIP on Bangla characters?
- **RQ3:** How does accuracy change from 1 labelled image per class up to the full dataset?
- **RQ4:** How much accuracy is lost when training on one of BanglaLekha, Ekush or AIBangla and testing on another?

## Datasets

| Dataset | Source | Licence | Used for |
|---|---|---|---|
| BanglaLekha-Isolated v2 | Mendeley, DOI 10.17632/hf6sf8zrkc.2 | CC BY 4.0 | all RQs |
| Ekush | rabby.dev/ekush (Google Drive) | CC BY-NC-SA 4.0 (annotations) | all RQs |
| AIBangla (basic) | Mendeley, DOI 10.17632/hf2tt9kxkn.1 | CC BY 4.0 | all RQs |

The shared label space is the 50 basic characters (11 vowels + 39 consonants).

## Setup
```bash
uv venv --system-site-packages .venv          # reuses the system CUDA torch
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
# if uv pulls in a CPU torch, remove it so the system CUDA build is used:
uv pip uninstall --python .venv/Scripts/python.exe torch torchvision
.venv/Scripts/python.exe scripts/download_data.py      # ~1.3 GB from Mendeley + Ekush from Drive
.venv/Scripts/python.exe scripts/extract_data.py
```

## Layout
```
scripts/   data download / extraction / preparation
src/       models, feature extraction, training, evaluation
notes/     literature review, experiment log, paper drafts
data/      raw + processed data (git-ignored)
```
