# Writing kit for Spectrum

## Format (from the 2021 call for papers; check the current call)
- ≤ 3,500 words **including footnotes**; MLA 8th edition (in-text: (Author) / (Author et al.); Works Cited).
- Author details on a **separate page** (the paper itself must not identify you: blind review).
- Copyright transfer form.
- Bilingual journal: a Bangla abstract is optional but would suit it.
- Check whether Spectrum asks authors to disclose AI assistance; if it does (or if unsure), add a short
  acknowledgement such as: "An AI assistant was used for code development and to help draft parts of the text;
  all experiments, analyses and final wording were checked by the author."

## Files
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
- [ ] Verify ⚠ references; make in-text citations match the Works Cited exactly.
- [ ] Word count ≤ 3,500 including footnotes.
- [ ] Figures embedded at readable size (Figure 1 is wide: full page width).
- [ ] Remove identifying details from the main file (blind review); code link: use an anonymised mirror
      (anonymous.4open.science) for review, the GitHub link after acceptance.
- [ ] AI-assistance disclosure if required.
- [ ] Copyright form, author page.
