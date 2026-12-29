# Writing kit for Spectrum

## Format (from the 2021 call for papers; check the current call)
- ≤ 3,500 words **including footnotes**; MLA 8th edition (in-text: (Author) / (Author et al.); Works Cited).
- Author details on a **separate page** (the paper itself must not identify you: blind review).
- Copyright transfer form.
- Bilingual journal: a Bangla abstract is optional but would suit it.
- AI assistance: Spectrum has no AI-disclosure requirement and no ban on AI-written text (confirmed by the author, 28 Dec). A voluntary one-line acknowledgement is optional.

## Files
- **File to submit:** `paper/submission/Bangla_Handwriting_Foundation_Models_Paper.docx` (author page first, then the paper; the
  editor removes page 1 for blind review). Plus the signed copyright form. A two-file version is in
  `paper/submission/if_asked_separately/` in case the journal ever asks for it.
  Optional but recommended (reviewer suggestion): `paper/submission/Bangla_Handwriting_Foundation_Models_Supplementary_Material.docx` (settings,
  all 21 systems, every train-test pair, stroke ablation; anonymous) as a second attachment. Rebuild after editing
  `paper/draft.md`: `python scripts/build_docx.py`. Open once in Word to check layout and Bangla letters.
- `paper/draft.md`: complete first draft (≈2,750 words + tables). Rewrite it in your own voice.
- `paper/results_brief.md`: findings, exact numbers, caveats.
- `paper/works_cited.md`: MLA list; ⚠ entries need checking (especially Khatun et al. on IEEE Xplore).
- Figures: `runs/v5/figures/label_efficiency_main.pdf` (Figure 1); optional `notes/figures/dot_check.png`
  (the erased dot), `notes/figures/dataset_samples.png` (examples), `runs/v5/figures/cross_retention.png`.

## Outline and word budget (current draft counts in brackets)
| Section | Budget | Content |
|---|---|---|
| Title + abstract | 180 | question, setup, 3 findings, dot lesson |
| 1 Introduction | 450 | Bangla script; saturated single-dataset results; two gaps; RQs; contributions |
| 2 Related work | 380 | Bangla HCR; transfer and few labels (Khatun et al.); foundation models, LoRA |
| 3 Data | 380 | 3 datasets, shared 50 classes, splits, preprocessing, the dot (Table 1) |
| 4 Method | 600 | 7 encoders + CNN; probe / full FT / LoRA; budgets and seeds; evaluation, bootstrap |
| 5 Results | 850 | 5.1 frozen; 5.2 fine-tuned (Table 2); 5.3 few labels (Figure 1); 5.4 across datasets; 5.5 errors; 5.6 stroke width |
| 6 Discussion | 420 | what changes vs Khatun et al.; which pretraining when; 28 × 28 limits; limitations |
| 7 Conclusion | 140 | recommendation for practitioners |
| Works Cited | (not counted, usually) | 17 entries |

## Figure and table captions
- **Table 1.** Datasets after preprocessing (50 basic characters): medium, images, writers, split sizes, split type.
- **Table 2.** Test accuracy (%) with the full training set, on the same dataset and averaged over the six
  train–test pairs across datasets. Trained systems are means of three seeds.
- **Figure 1.** Test accuracy against labelled images per character on BanglaLekha, Ekush and AIBangla.
  Foundation-model lines are means over DINOv2-S/B, CLIP, SigLIP and MAE (shaded: range across models);
  the small CNN and fine-tuned ResNet-50 are references. Right-most points: full training set.
- (Optional) **Figure 2.** The nukta dot of ড়, ঢ় and য় in raw AIBangla photographs (top), erased by the first
  preprocessing (middle) and kept by the corrected filter (bottom).

## Author page (separate sheet)
Title · Antareep [surname] · Independent Researcher · email · (optional) ORCID.
Do not name the lab or the university anywhere in the paper.

## Checklist before submitting
- [ ] Rewrite the draft in your own words; keep every number as in `results_brief.md`.
- [x] References verified (28 Dec); in-text citations match the Works Cited.
- [ ] Word count ≤ 3,500 including footnotes.
- [ ] Figures embedded at readable size (Figure 1 is wide: full page width).
- [x] Manuscript anonymised (blind review): "code will be released on publication"; add the GitHub link
      only in the final, accepted version.
- [x] Author page (`paper/submission/Bangla_Handwriting_Foundation_Models_Author_Details.docx`).
- [ ] Copyright form: get it from the journal office; Claude can fill it in, you sign it.
