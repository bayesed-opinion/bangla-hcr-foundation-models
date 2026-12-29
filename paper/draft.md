<!--
FIRST DRAFT, written by Claude for Antareep to rewrite in their own words. Not for submission as is.
Spectrum: <= 3,500 words including footnotes; MLA 8th edition; author details on a separate page.
Spectrum has no AI-disclosure requirement (checked 28 Dec).
All numbers are final (checked against runs/v5/tables and runs/sw/tables on 24 Dec).
Word budget: abstract 180 | intro 450 | related 380 | data 380 | method 600 | results 850 | discussion 420 | conclusion 140  (~3,400)
-->

# Do Vision Foundation Models Read Bangla Handwriting? Frozen Features, Fine-Tuning and Generalisation Across Datasets

## Abstract

Large vision models pretrained on hundreds of millions of images are now routinely reused for new recognition tasks, but it is unclear what they offer for a script such as Bangla. We compare five such "foundation models" (DINOv2-S and -B, CLIP, SigLIP and MAE) with two ImageNet models and a small convolutional network (CNN) trained from scratch, on the 50 basic characters shared by three public datasets: BanglaLekha-Isolated, Ekush and AIBangla. Each pretrained model is used frozen with a linear classifier and fully fine-tuned, and the six transformers are also fine-tuned with LoRA, at ten training-label budgets from one example per character to the full training set, with writer- or form-disjoint splits where the data allow and repeated runs (about 2,300 trained models). The best frozen features (MAE) fall 2.6–7.1 points short of the small CNN. Once fine-tuned, every pretrained model comes within 0.8 points of it or slightly beats it (up to 96.4, 97.9 and 94.7 % accuracy on the three datasets); the advantage of foundation models appears with few training labels (about 80 % against 64 % for the CNN at five examples per character) and on unseen datasets (85–86 % against 82 % from scanned to photographed handwriting). We also show that a routine clean-up step erased the dot that distinguishes ড় from ড, costing up to 2.4 points, and that normalising stroke width does not close the gap between scanned and photographed handwriting.

## 1. Introduction

Bangla, the first language of more than 230 million people, is written in an abugida with 50 basic characters, many of which differ only by a small stroke, a loop or a dot. Recognising isolated handwritten characters is the first step towards digitising forms, exam scripts and archives, and it has been studied for more than two decades. On individual datasets the problem looks close to solved: recent convolutional and transformer models report 95–98 % accuracy (Saha and Rahman; Chowdhury et al., "BornoViT").

Two questions are left open by that literature. First, almost every model is trained and tested on the same dataset, with random train–test splits. We therefore know little about how well a recogniser trained on one collection of handwriting works on another, written by different people with different pens and digitised differently. Second, the field has not yet asked what the large pretrained vision models that now dominate computer vision bring to the problem. Khatun et al. found that ImageNet-pretrained CNNs transfer poorly to Bangla characters and concluded that natural images are a weak starting point. Since then, models trained with self-supervision on far larger and more varied data (DINOv2, MAE) or with image–text pairs (CLIP, SigLIP) have become standard, and work on Latin handwriting suggests that the pretraining objective matters (Garrido-Munoz and Calvo-Zaragoza).

This paper asks four questions:

1. Do frozen foundation-model features recognise Bangla characters better than ImageNet features, and better than a small network trained from scratch?
2. Which pretraining objective transfers best?
3. How do frozen, LoRA-adapted and fully fine-tuned models compare when only a few labelled examples per character are available?
4. How much accuracy is lost when a model trained on one dataset is tested on another, and does stroke width explain the gap?

Our contributions are a controlled comparison across three datasets aligned to one shared label space, with writer- or form-disjoint splits where identifiers are available and stratified random splits otherwise, ten training-label budgets and repeated runs; an analysis of which characters are confused and whether the confusions are shared across models and datasets; and a preprocessing lesson for scripts with small diacritic marks. Code, splits and results are released.

## 2. Related Work

**Bangla handwritten character recognition.** Work on the 50 basic characters has moved from hand-crafted features to deep CNNs (Rabby et al., "EkushNet"; Saha and Rahman) and, recently, to vision transformers and hybrids (Chowdhury et al., "BornoViT"; Chowdhury et al., "Maximizing Generalization"; Raquib et al.), the last also testing on an external benchmark. Results are difficult to compare: papers use different class subsets, random splits that let one writer's samples appear in both training and test data, and single runs without variance. Cross-dataset results are rare; EkushNet (Rabby et al.) reports training on Ekush and testing on CMATERdb, but on a different label set.

**Transfer and few labels.** Fine-tuning ImageNet models has been common (Chatterjee et al.; Karim et al.), and Khatun et al. systematically compare frozen and fine-tuned ImageNet CNNs, concluding that the transfer is weak. Ahamed et al. report 1-, 5- and 10-shot results with prototypical networks on custom CNNs, in five-way episodes, including a test on another dataset; to our knowledge no study compares pretrained foundation models across a full curve of training-label budgets, from one example per character to the complete training set.

**Foundation models.** DINOv2 learns by self-distillation on 142 million curated images (Oquab et al.); MAE learns by reconstructing masked image patches (He et al.); CLIP and SigLIP learn by matching images to captions (Radford et al.; Zhai et al.). LoRA adapts such models by training small low-rank updates to their attention layers (Hu et al.). For Bangla, a CLIP-style vision transformer has been trained for OCR of whole documents (Islam et al.), but not evaluated on isolated characters. For Latin handwritten text, Garrido-Munoz and Calvo-Zaragoza find that pixel-reconstruction features (as in MAE) are more useful than contrastive ones. To our knowledge, none of these models has been evaluated on Bangla handwritten characters, with label budgets, or across Bangla datasets.

## 3. Data

**Datasets.** We use three public datasets (Table 1). BanglaLekha-Isolated (Biswas et al.) contains scanned forms from 1,990 writers; Ekush (Rabby et al., "Ekush") contains scans distributed only at 28 × 28 pixels; AIBangla (Hasan et al.) contains photographs of handwritten forms from more than 2,000 writers, with uneven lighting and printed box borders. All three include the same 50 basic characters (11 vowels and 39 consonants, including ড় ঢ় য় ৎ ং ঃ ঁ); we verified the mapping between their label numbers visually.

**Splits.** For BanglaLekha we derive writer identifiers from the file names and split by writer, 70/15/15 % for training, validation and test, so that no writer appears in two splits. Ekush file names identify forms (about 4,460, against 3,086 writers reported by its authors), so we split by form; a writer who filled two forms could appear in two splits. AIBangla has no writer information and is split at random within each class, which may make its in-domain accuracy slightly optimistic. Split files are released.

**Preprocessing.** Because Ekush exists only at 28 × 28, every image is brought to that size by the same steps: conversion to white ink on black; for AIBangla photographs, background flattening, local thresholding and removal of printed box edges; removal of tiny specks; cropping to the ink; padding to a square; and resizing. Images with almost no ink or with blots are excluded (0.05–0.65 %).

**A dot that disappears.** A first version of the speck filter removed any blob smaller than 0.2 % of the image. In AIBangla photographs the character occupies a small part of the frame, so this rule erased the nukta, the dot that turns ড into ড়, in 28–41 % of test images of ড়, ঢ় and য়, against 8–17 % for their dotless partners. We keep a small component if it is compact, away from the image border, close to the character and at least 1 % of its ink. After the fix the rates are 9–12 % and 6–15 %. The problem surfaced in the error analysis of test predictions; the corrected rule uses no labels and was chosen by inspecting images and ink statistics, never by accuracy. On the untouched validation images it behaves the same way (dotted letters 26–38 % before, 8–11 % after; dotless 10–13 % and 8–9 %). All results use the corrected data; we report the effect of the fix in Section 5.

*Table 1. Datasets (50 basic characters). Images: all images of these characters; excluded: removed by the ink check; the remaining images are split.*

| Dataset | Medium | Images | Excluded | Writers | Train / validation / test | Split |
|---|---|---|---|---|---|---|
| BanglaLekha-Isolated | scanned forms | 98,950 | 73 | 1,990 | 69,174 / 14,840 / 14,863 | by writer |
| Ekush | scans, 28 × 28 only | 154,824 | 76 | ≈4,460 forms | 107,476 / 24,346 / 22,926 | by form |
| AIBangla | photographed forms | 80,403 | 526 | >2,000 (not identified) | 55,885 / 11,968 / 12,024 | random, per class |

## 4. Method

**Models.** We compare seven pretrained image encoders: ResNet-50 trained on ImageNet-1k and ViT-B/16 trained on ImageNet-21k (supervised baselines), DINOv2-S/14 and DINOv2-B/14, CLIP ViT-B/16, SigLIP ViT-B/16 and MAE ViT-B/16. Each 28 × 28 image is enlarged to 224 × 224, copied to three channels and normalised as each model expects. As a reference we train a small CNN from scratch (six convolutional layers, 0.29 million parameters) with random rotations, scaling, shearing and shifts.

**Three ways to use a pretrained model.** (i) *Frozen features with a linear probe:* the encoder is not changed; we concatenate a summary token with the average of the tokens (the class token for ViT-B, DINOv2 and MAE; the post-normalisation class token for CLIP; the attention-pooled output for SigLIP, which has no class token; global average pooling for ResNet-50), with MAE run without masking, and fit a multinomial logistic regression, choosing its regularisation on the validation set. (ii) *Full fine-tuning:* all weights are trained, with a small classification head. (iii) *LoRA* (the six transformer encoders; ResNet-50 has no attention layers): the encoder is frozen and rank-16 updates are trained in its attention projections. Fine-tuning uses AdamW with a 10 % warm-up and cosine decay, batch size 64, label smoothing, the same augmentations as the CNN, and between 400 and 2,500 steps depending on the training-set size; the best of five validation checkpoints is kept. Learning rates were chosen per model and method on a separate pilot (BanglaLekha, 50 images per character), with every choice bracketed by a worse value on each side.

**Label budgets and repetitions.** For each dataset we train on k = 1, 2, 5, 10, 20, 50, 100, 200 and 500 randomly drawn images per character, and on the full training set. The same draws are used for every method. Probes and the CNN use five draws per budget; fine-tuning uses three (each a separate draw and seed). Full-data CNN and fine-tuning runs are repeated with three seeds. Budgets count training labels only: model selection uses labelled validation images (the full validation split for the probes' regularisation and the CNN's checkpoint, 40 images per character for fine-tuning), so validation budgets differ between methods.

**Evaluation.** We report test accuracy and macro-F1. Models trained on the full training set of one dataset are also tested on the other two (cross-dataset transfer). Confidence intervals (95 %) come from a bootstrap over the test set with 2,000 resamples: whole writers or forms are resampled for BanglaLekha and Ekush, single images for AIBangla, which has no writer information. Differences between two systems are computed on the same resamples, for the seed-0 model of each trained system; across seeds, full-data accuracy varies by at most 0.24 points (standard deviation). Intervals are not adjusted for multiple comparisons, so we call a difference significant only when its interval excludes zero and report only a few pre-planned comparisons. They describe test-sampling uncertainty for one seed, not variation across training runs, and for AIBangla, where images by the same writer may be correlated, they may be too narrow. In total the study trains about 2,300 models (966 probes, 144 CNNs, 1,170 fine-tuned networks and the ablation). Experiments ran on a single NVIDIA A100 (80 GB) and Kaggle T4 GPUs.

## 5. Results

**5.1 Frozen features are not enough (RQ1, RQ2).** With a linear classifier on frozen features (Table 2), every foundation model beats ResNet-50 (87.1, 91.0 and 77.6 % on BanglaLekha, Ekush and AIBangla), confirming that ImageNet CNN features transfer weakly (Khatun et al.). MAE, which learns by reconstructing pixels, is the best frozen model on all three datasets (92.5, 95.1, 86.6 %). This is consistent with the Latin-handwriting result (Garrido-Munoz and Calvo-Zaragoza), but the models also differ in training data, size and architecture, so it does not isolate the effect of the objective. Even MAE stays well below the small CNN trained from scratch (96.1, 97.7, 93.6 %): the gaps are −3.6 [−4.1, −3.2], −2.6 [−2.9, −2.3] and −7.1 [−7.7, −6.6] points.

**5.2 Fine-tuning closes the gap.** Adapting the pretrained models changes the picture. Every fine-tuned model reaches 95.8–96.4 % on BanglaLekha, 97.6–97.9 % on Ekush and 92.8–94.7 % on AIBangla, 2.5–16 points above its frozen version. The best system, a fully fine-tuned ImageNet-21k ViT-B, beats the CNN by +0.36 [+0.14, +0.58] points on BanglaLekha and +1.09 [+0.74, +1.46] on AIBangla, while on Ekush the difference (+0.09 [−0.08, +0.26]) is not distinguishable from zero. With all labels available, the evaluated checkpoints reach similar accuracy: fine-tuned DINOv2, CLIP, SigLIP, MAE and the supervised ViT-B are within about a point of each other, and fine-tuned ResNet-50 equals the CNN. LoRA, which trains 1.1–2.8 % of the weights, comes within 0.5 points of full fine-tuning on the scanned datasets and about 1 point on AIBangla.

*Table 2. Test accuracy (%) with the full training set: on the same dataset, and mean over the six train–test pairs across datasets. Trained systems are means of three seeds; all 21 systems, with confidence intervals, macro-F1 and seed variation, and all train–test pairs are in the supplementary material (Tables S2–S3).*

| Model | Use | BanglaLekha | Ekush | AIBangla | Other datasets (mean) |
|---|---|---|---|---|---|
| ResNet-50 (ImageNet) | frozen | 87.1 | 91.0 | 77.6 | 71.9 |
| SigLIP | frozen | 91.6 | 94.3 | 85.2 | 83.4 |
| MAE | frozen | 92.5 | 95.1 | 86.6 | 82.3 |
| Small CNN | from scratch | 96.1 | 97.7 | 93.6 | 90.5 |
| ResNet-50 (ImageNet) | full FT | 96.1 | 97.6 | 93.8 | 91.1 |
| ViT-B (ImageNet-21k) | full FT | 96.4 | 97.9 | 94.7 | 92.3 |
| DINOv2-B | LoRA | 96.2 | 97.7 | 94.1 | 92.6 |
| DINOv2-B | full FT | 96.3 | 97.8 | 94.5 | 92.2 |
| CLIP | full FT | 96.4 | 97.9 | 94.6 | 92.5 |
| SigLIP | full FT | 96.3 | 97.7 | 94.6 | 92.3 |
| MAE | full FT | 96.3 | 97.8 | 94.5 | 92.1 |

**5.3 Few labels: where foundation models matter (RQ3).** Figure 1 shows accuracy against the number of labelled images per character. Fine-tuned foundation models learn fastest. With five images per character, fully fine-tuned DINOv2-B reaches 79.9 % (mean over the three datasets) and SigLIP 78.1 %, against 73.8 % for the ImageNet ViT-B, 73.9 % for ResNet-50, 64.4 % for the CNN and 54.5 % for the best frozen probe. With ten images the order is the same (87.0, 85.7, 83.8, 83.7, 77.7 and 64.5 %). The advantage shrinks as labels grow, and by 500 images per character all fine-tuned models and the CNN are within about one point (94.8–95.9 %). Frozen probes stay far behind at every budget.

*Figure 1. Test accuracy against labelled images per character. Lines for foundation models are means over DINOv2-S/B, CLIP, SigLIP and MAE (band: range across them).* (runs/v5/figures/label_efficiency_main.pdf)

**5.4 Across datasets (RQ4).** Trained on one dataset and tested on another, fine-tuned transformers keep 96 % of their accuracy (91.8–92.6 % across the six train–test pairs), against 95 % for fine-tuned ResNet-50 (91.1 %) and 94 % for the CNN (90.5 %). The hardest transfer is from scans to the AIBangla photographs: 84.9–86.0 % for fine-tuned transformers, 83.0 % for ResNet-50 and 82.0 % for the CNN. Frozen features transfer worst (59–74 % from scans to AIBangla). Transfer is asymmetric: fine-tuned models trained on AIBangla reach about 95 % on the scans, far more than the reverse.

**5.5 Which characters are confused.** All 21 systems fail on largely the same characters: per-class error rates correlate at a median ρ = 0.90 (BanglaLekha, Ekush) and 0.85 (AIBangla), and ণ–ন, ড–ভ and খ–থ are among every system's ten most confused pairs. The hardest characters are য, খ, ভ, ম and স; the easiest are the diacritics ং ঃ ঁ and ৎ. Stronger systems concentrate their remaining errors on these few pairs (33–38 % of errors in the top ten pairs for fine-tuned models, 22–27 % for frozen ones), which suggests a shared visual difficulty at 28 × 28 rather than model-specific errors. Correcting the dot-erasing preprocessing raised every AIBangla result by 1.2–2.4 points and removed ড–ড়, ঢ–ঢ় and য–য় from the top of the AIBangla confusion list.

**5.6 Is stroke width the problem?** AIBangla strokes are much thinner than those in the scans (median ink 8.5 % of pixels against 13–15 %). Redrawing every character with the same pen width lowered accuracy on the same dataset for every system except ResNet-50 (by 1.6–2.0 points). It helped transfer for features sensitive to thickness, most for frozen ResNet-50 (+4.0 points across datasets) and slightly for ViT-B, DINOv2-S and MAE (about +1), but not for DINOv2-B, CLIP or SigLIP. For both task-trained models we tested it hurt: the CNN lost 1.4 points across datasets and fine-tuned DINOv2-B with LoRA lost 2.2, including 3.1–3.2 points from each scanned dataset to AIBangla (intervals exclude zero for all nine train–test pairs). These trained models appear to cope with stroke thickness themselves, and redrawing strokes at 28 × 28 discards useful detail. The gap between scans and photographs therefore has other causes, such as lighting, paper texture, box remnants and the writers themselves.

## 6. Discussion

Our results refine the conclusion that ImageNet weights transfer poorly to Bangla handwriting (Khatun et al.). It holds in two senses: frozen features fall short (no foundation model, used as a fixed feature extractor, matches a 0.3-million-parameter CNN trained on the target data), and with the full training set a fine-tuned ImageNet ResNet-50 gains nothing over the CNN. But it does not hold when labels are scarce or when the test data come from elsewhere: with five images per character, fine-tuned ResNet-50 beats the CNN by about ten points, and foundation models by fifteen. Light adaptation (LoRA, training 1.1–2.8 % of the weights) brings every transformer to within 0.8 points of the CNN, and the pretrained models then bring two concrete benefits: they need far fewer labels (fine-tuned DINOv2-B with five images per character beats the CNN with ten), and they generalise better to handwriting collected and digitised differently. For a script with limited labelled data, such as historical documents or regional writing styles, this is the practically important regime.

Which pretraining is best depends on the setting. Frozen, the pixel-reconstruction model MAE is best within a dataset and the image–text model SigLIP across datasets. Fine-tuned with few labels, DINOv2-B and the image–text models (SigLIP, CLIP) lead, and the supervised ImageNet models trail by 3–6 points. With abundant labelled training data, the differences between the pretrained models become much smaller.

The shared confusion pairs point to the limits of 28 × 28 images: ণ and ন, or ড and ভ, differ by details a few pixels wide, and the dot experiment shows how easily such details are lost. Preprocessing deserves the same scrutiny as models; a filter that looks harmless erased a distinguishing mark in up to 41 % of images of three characters.

**Limitations.** We used 28 × 28 images because Ekush is released only at that size; higher resolution may change the ranking. AIBangla has no writer information, so its random split may slightly overstate in-domain accuracy, and Ekush form identifiers may not map one-to-one to writers. Learning rates were tuned on one dataset and budget, and model selection used labelled validation images, so our label budgets measure training labels, not total annotation effort. The dot problem was found by analysing test predictions; although the fix uses no labels and behaves the same on validation images, a fresh test set would give a cleaner estimate of its effect on accuracy. We study only the 50 basic characters, not compound characters or digits.

## 7. Conclusion

Vision foundation models do read Bangla handwriting, but not out of the box. Frozen, they fall short of a small CNN trained from scratch; fine-tuned, even cheaply with LoRA, they come within a point of it on full data or beat it, beat it clearly when only a handful of labelled examples per character exist, and transfer better to unseen datasets. The remaining errors are shared across all models and concentrate on a few visually similar character pairs. For practitioners digitising Bangla handwriting with limited labels, the recommendation is simple: fine-tune a pretrained transformer rather than train from scratch or use frozen features, and check that preprocessing preserves small diacritic marks. Code, splits and all results are released.

**Data availability.** All three datasets are public. Split files, code and per-run results will be released on publication.

## Works Cited

See `paper/works_cited.md` (MLA 8; ⚠ entries still need checking).
