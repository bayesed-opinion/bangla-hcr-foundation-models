# Data notes (becomes the paper's Datasets & Preprocessing section)

*Last updated 19 Dec 2026.*

## 1. Sources (all downloaded and verified)

| Dataset | Archive | Verified | 50 basic classes | Native format | Writer info |
|---|---|---|---|---|---|
| BanglaLekha-Isolated v2 | `BanglaLekha-Isolated.zip` (197 MB) | sha256 ✔ | folders 1–50; **98,950** images; 1,941–1,988 per class | PNG, grey, white-on-black, ~149×149 (63–243) | filename = district_institution_gender_age_date_formserial_class; **1,990 form IDs** → writer-disjoint splits possible |
| Ekush ("Full Ekush Dataset") | `dataset.zip` (524 MB, Google Drive) | size ✔ (no published hash) | folders 10–59; **154,824** images; 2,806–4,067 per class | JPG, grey, white-on-black, **28×28 only** | filename = gender_hometown_age_education_serial; **~4,500 IDs**, each ≈ one form (≈117 classes) → writer-disjoint splits possible |
| AIBangla (basic) | `basic_characters.zip` (1.03 GB) | sha256 ✔ | folders 1–50; **80,403** images; 1,531–1,753 per class | JPG, grey/RGB **photos of forms**, dark-on-light, ~294×225, box borders visible | **none** (filename = class_index) → random stratified split only |

- Ekush class map (`metaData_img.csv`): 0–9 vowel signs, **10–20 vowels, 21–59 consonants** (incl. ড় ঢ় য় ৎ ং ঃ ঁ), 60–111 compounds, 112–121 digits.
- **Label alignment verified visually** for all 50 classes (`figures/label_alignment_01-25.png`, `_26-50.png`): BanglaLekha k = AIBangla k = Ekush k+9, for k = 1..50.
- The other Ekush Drive folder is **MatriVasha** (a compound-character dataset), not Ekush.
- CMATERdb 3.1.2 (basic characters) is not downloadable from the official archive; only 3.1.1 (digits) and 3.1.3.x (compounds) are.

## 2. Differences between datasets (source of cross-dataset shift)

1. **Resolution:** Ekush is only 28×28. → canonical size 28×28 for all (lowest common resolution).
2. **Polarity and medium:** AIBangla is photos (dark ink on grey/white paper, shading, printed box edges); the others are clean white-on-black scans.
3. **Stroke width:** AIBangla is mostly thin pen; BanglaLekha and Ekush have thick, marker-like strokes. Visible as lower ink fraction (AIBangla median 0.085 vs 0.13–0.15). **Kept as a genuine domain difference**; candidate ablation: stroke-width normalisation.

## 3. Canonical preprocessing (`src/preprocess.py`)

Shared steps for every image:
1. grayscale
2. ink mask
3. crop to the ink bounding box (specks < 0.2% of the image area ignored)
4. pad to a square with a 12% margin
5. area-resize to 28×28
6. ink intensities stretched to a common 0–255 scale

Ink mask:
- **Scans (BanglaLekha, Ekush):** global Otsu threshold.
- **Photos (AIBangla):**
  1. Flatten the paper background (max-filter background estimate, divided out).
  2. Ink must be darker than its local neighbourhood (adaptive Gaussian threshold) **and** dark globally (Otsu on the flattened image).
  3. Remove printed box edges (long straight lines in the outer 20% band only, so the Bangla headline *matra* is kept).
  4. Remove border-touching components that are line-like or span ≥85% of a side.

### Design iterations (all measured with `scripts/qc_preprocessing.py`, 1,500 random images per dataset)

| Version | AIBangla near-empty (<1% ink) | AIBangla over-inked (> clean-scan p99.5) | Problem found |
|---|---|---|---|
| v1: line removal on all datasets | — | — | erased the Bangla matra (headline) in BanglaLekha |
| v2: AIBangla-only cleanup, global Otsu, drop all border components | ~1% | 3.0% | shaded box interiors became "ink"; edge-touching characters erased |
| v3: + background flattening + adaptive threshold | 3.4% | 0.2% | contrast-stretch black level (bg p95) clipped real ink to 0 |
| **v4 (current):** adaptive ∧ global Otsu, black level = bg median | **0.5%** | **0.6%** | residual box-line fragments; some hollow thick strokes |
| v4 with flatten window min/6 instead of min/12 | 2.2% | 0.3% | rejected: 4× more empty outputs |

Reference: BanglaLekha and Ekush give 0.0–0.1% near-empty and 0.4–0.6% over-inked.

**QC rule (to apply when building arrays):** exclude canonical images with ink fraction < 0.01 (near-empty) or > 0.30 (blob), for all datasets. Report the excluded counts per dataset in the paper.

## 4. Final processed data (`scripts/build_arrays.py`, verified by `scripts/verify_arrays.py`)

Decisions (approved 19 Dec 2026): canonical 28×28 for all datasets; stroke width kept as-is (stroke-width normalisation to be run later as an ablation).

Writer IDs:
- **BanglaLekha:** district_institution_gender_age_date_formserial, giving 1,990 forms.
- **Ekush:** (gender, serial), giving 4,464 forms of exactly ~50 images each. Variant filename stems differ only by "-err"/"-mis" tags. The Ekush paper reports 3,086 writers; the extra IDs are likely separate collection batches (e.g. zero-padded serials). **Caveat:** if one person filled two forms under different serials, a small cross-split leak is possible and cannot be ruled out from the filenames.

QC rule: keep 0.01 ≤ ink fraction ≤ 0.30.

| Dataset | Total | QC excluded | Train | Val | Test | Split | Writers (tr/va/te) |
|---|---|---|---|---|---|---|---|
| BanglaLekha | 98,950 | 75 (0.08%) | 69,173 | 14,840 | 14,862 | writer-disjoint 70/15/15 | 1,393 / 298 / 299 |
| Ekush | 154,824 | 76 (0.05%) | 107,476 | 24,346 | 22,926 | writer-disjoint 70/15/15 | 3,124 / 669 / 670 |
| AIBangla | 80,403 | 496 (0.62%) | 55,913 | 11,965 | 12,029 | stratified random 70/15/15 | n/a |

- Seed 20261219. Verified: all 50 classes in every split, no writer in two splits, QC-excluded items have split −1, split CSVs match the arrays, no duplicate files.
- Ekush classes are imbalanced (train 1,942–2,842 per class) → report **macro-F1** alongside accuracy.
- Writer-disjoint splits are an improvement over prior Bangla HCR work, which uses random splits. AIBangla has no writer IDs, so its random split may overestimate accuracy (writer leakage); this is a limitation to state.
- Files: `data/processed/{banglalekha,ekush,aibangla}.npz` (20 / 40 / 14 MB compressed; arrays: images, labels, groups, files, ink, qc, split); `splits/*_splits.csv.gz` (to release with the code).
- Figure: `figures/dataset_samples.png` (candidate Figure 1).
