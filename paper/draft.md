<!--
FIRST DRAFT, written by Claude for Antareep to rewrite in his own words. Not for submission as is.
Spectrum: <= 3,500 words including footnotes; MLA 8th edition; author details on a separate page.
Check Spectrum's policy on disclosing AI assistance before submitting.
Placeholders [[...]] are filled when the last experiments finish.
Word budget: abstract 180 | intro 450 | related 380 | data 380 | method 600 | results 850 | discussion 420 | conclusion 140  (~3,400)
-->

# Do Vision Foundation Models Read Bangla Handwriting? Frozen Features, Fine-Tuning and Generalisation Across Datasets

## Abstract

Large vision models pretrained on hundreds of millions of images are now routinely reused for new recognition tasks, but it is unclear whether what they learn transfers to a script such as Bangla. We compare five such "foundation models" (DINOv2-S and -B, CLIP, SigLIP and MAE) with two ImageNet baselines and a small convolutional network trained from scratch, on the 50 basic characters shared by three public datasets: BanglaLekha-Isolated, Ekush and AIBangla. Each model is used frozen with a linear classifier, fine-tuned fully, and fine-tuned with LoRA, at ten label budgets from one example per character to the full training set, with writer-disjoint splits and repeated runs. Frozen features fall [[3–7]] points short of the small CNN. Lightly adapted foundation models, however, match the CNN on full data and clearly beat it with few labels ([[e.g. 86–89 % vs 82 % at ten examples per character]]) and when tested on a different dataset ([[about 86 % vs 82 %]]). We also show that a common clean-up step silently erased the dot that distinguishes ড় from ড, costing up to two points of accuracy, and test whether normalising stroke width closes the gap between scanned and photographed handwriting. [[one-sentence stroke-width result]]

## 1. Introduction

Bangla, the first language of more than 230 million people, is written in an abugida with 50 basic characters, many of which differ only by a small stroke, a loop or a dot. Recognising isolated handwritten characters is the first step towards digitising forms, exam scripts and archives, and it has been studied for more than two decades. On individual datasets the problem looks close to solved: recent convolutional and transformer models report 95–98 % accuracy (Saha and Rahman; Chowdhury et al., "BornoViT").

Two questions are left open by that literature. First, almost every model is trained and tested on the same dataset, with random train–test splits. We therefore know little about how well a recogniser trained on one collection of handwriting works on another, written by different people with different pens and digitised differently. Second, the field has not yet asked what the large pretrained vision models that now dominate computer vision bring to the problem. Khatun et al. found that ImageNet-pretrained CNNs transfer poorly to Bangla characters and concluded that natural images are a weak starting point. Since then, models trained with self-supervision on far larger and more varied data (DINOv2, MAE) or with image–text pairs (CLIP, SigLIP) have become standard, and work on Latin handwriting suggests that the pretraining objective matters (Garrido-Munoz and Calvo-Zaragoza).

This paper asks four questions:

1. Do frozen foundation-model features recognise Bangla characters better than ImageNet features, and better than a small network trained from scratch?
2. Which pretraining objective transfers best?
3. How do frozen, LoRA-adapted and fully fine-tuned models compare when only a few labelled examples per character are available?
4. How much accuracy is lost when a model trained on one dataset is tested on another, and does stroke width explain the gap?

Our contributions are a controlled comparison across three datasets aligned to one shared label space, with writer-disjoint splits, ten label budgets and repeated runs; an analysis of which characters are confused and whether the confusions are shared across models and datasets; and a preprocessing lesson for scripts with small diacritic marks. Code, splits and results are released.

## 2. Related Work

**Bangla handwritten character recognition.** Work on the 50 basic characters has moved from hand-crafted features to deep CNNs (Rabby et al.; Saha and Rahman) and, recently, to vision transformers (Chowdhury et al., "BornoViT"; Chowdhury et al., "Maximizing Generalization"). Results are difficult to compare: papers use different class subsets, random splits that let one writer's samples appear in both training and test data, and single runs without variance. Cross-dataset results are rare; EkushNet (Rabby et al.) reports training on Ekush and testing on CMATERdb, but on a different label set.

**Transfer and few labels.** Fine-tuning ImageNet models has been common (Chatterjee et al.; Karim et al.), and Khatun et al. systematically compare frozen and fine-tuned ImageNet CNNs, concluding that the transfer is weak. Few-shot work on Bangla uses meta-learning on custom CNNs (Ahamed et al.) rather than pretrained foundation models, and no study reports accuracy as a function of the number of labelled examples per character.

**Foundation models.** DINOv2 learns by self-distillation on 142 million curated images (Oquab et al.); MAE learns by reconstructing masked image patches (He et al.); CLIP and SigLIP learn by matching images to captions (Radford et al.; Zhai et al.). LoRA adapts such models by training small low-rank updates to their attention layers (Hu et al.). For Latin handwritten text, Garrido-Munoz and Calvo-Zaragoza find that pixel-reconstruction features (as in MAE) are more useful than contrastive ones. To our knowledge, none of these models has been evaluated on Bangla handwritten characters, with label budgets, or across Bangla datasets.

## 3. Data

**Datasets.** We use three public datasets (Table 1). BanglaLekha-Isolated (Biswas et al.) contains scanned forms from 1,990 writers; Ekush (Rabby et al.) contains scans distributed only at 28 × 28 pixels; AIBangla (Hasan et al.) contains photographs of handwritten forms from more than 2,000 writers, with uneven lighting and printed box borders. All three include the same 50 basic characters (11 vowels and 39 consonants, including ড় ঢ় য় ৎ ং ঃ ঁ); we verified the mapping between their label numbers visually.

**Splits.** For BanglaLekha and Ekush we derive writer (form) identifiers from the file names and split by writer, 70/15/15 % for training, validation and test, so that no writer appears in two splits. AIBangla has no writer information and is split at random within each class, which may make its in-domain accuracy slightly optimistic. Split files are released.

**Preprocessing.** Because Ekush exists only at 28 × 28, every image is brought to that size by the same steps: conversion to white ink on black; for AIBangla photographs, background flattening, local thresholding and removal of printed box edges; removal of tiny specks; cropping to the ink; padding to a square; and resizing. Images with almost no ink or with blots are excluded (0.05–0.65 %).

**A dot that disappears.** A first version of the speck filter removed any blob smaller than 0.2 % of the image. In AIBangla photographs the character occupies a small part of the frame, so this rule erased the nukta, the dot that turns ড into ড়, in 28–41 % of test images of ড়, ঢ় and য়, against 8–17 % for their dotless partners. We keep a small component if it is compact, away from the image border, close to the character and at least 1 % of its ink. After the fix the rates are 9–12 % and 6–15 %. All results use the corrected data; we report the effect of the fix in Section 5.

*Table 1. Datasets after preprocessing.* [[dataset table: images, writers, train/val/test, medium]]
- BanglaLekha: 98,950 images, 1,990 writers, 69,174 / 14,840 / 14,863, scans
- Ekush: 154,824 images, ~4,460 forms, 107,476 / 24,346 / 22,926, scans (28 × 28 only)
- AIBangla: 80,403 images, no writer IDs, 55,885 / 11,968 / 12,024, photographs

## 4. Method

**Models.** We compare seven pretrained image encoders: ResNet-50 trained on ImageNet-1k and ViT-B/16 trained on ImageNet-21k (supervised baselines), DINOv2-S/14 and DINOv2-B/14, CLIP ViT-B/16, SigLIP ViT-B/16 and MAE ViT-B/16. Each 28 × 28 image is enlarged to 224 × 224, copied to three channels and normalised as each model expects. As a reference we train a small CNN from scratch (six convolutional layers, 0.29 million parameters) with random rotations, scaling, shearing and shifts.

**Three ways to use a pretrained model.** (i) *Frozen features with a linear probe:* the encoder is not changed; we take the class token concatenated with the average of the patch tokens (pooled features for ResNet) and fit a multinomial logistic regression, choosing its regularisation on the validation set. (ii) *Full fine-tuning:* all weights are trained, with a small classification head. (iii) *LoRA:* the encoder is frozen and rank-16 updates are trained in its attention projections. Fine-tuning uses AdamW with a 10 % warm-up and cosine decay, batch size 64, label smoothing, the same augmentations as the CNN, and between 400 and 2,500 steps depending on the training-set size; the best of five validation checkpoints is kept. Learning rates were chosen per model and method on a separate pilot (BanglaLekha, 50 images per character), with every choice bracketed by a worse value on each side.

**Label budgets and repetitions.** For each dataset we train on k = 1, 2, 5, 10, 20, 50, 100, 200 and 500 randomly drawn images per character, and on the full training set. The same draws are used for every method. Probes and the CNN use five draws per budget; fine-tuning uses three (each a separate draw and seed). Full-data CNN and fine-tuning runs are repeated with three seeds.

**Evaluation.** We report test accuracy and macro-F1. Models trained on the full training set of one dataset are also tested on the other two (cross-dataset transfer). Confidence intervals come from a bootstrap that resamples whole writers (2,000 resamples), and differences between two systems are tested on the same resamples. In total the study trains [[N]] models. Experiments ran on a single NVIDIA A100 (80 GB) and Kaggle T4 GPUs.

## 5. Results

[[5.1 Frozen features (RQ1, RQ2): table indomain; MAE best probe 92.5 / 95.1 / 86.6; ResNet-50 lowest; CNN 96.1 / 97.7 / 93.6 above all probes]]

[[5.2 Fine-tuning closes the gap: FT/LoRA vs probe vs CNN, full data; paired differences]]

[[5.3 Label efficiency (RQ3): figure label_efficiency_ft; crossing points; k=10 numbers]]

[[5.4 Across datasets (RQ4): cross table; retention; scans -> AIBangla vs AIBangla -> scans asymmetry]]

[[5.5 Which characters are confused: shared pairs ণ–ন, ড–ভ, খ–থ, ম–স, য–ষ; agreement rho ~0.85-0.89; dot fix effect]]

[[5.6 Stroke-width normalisation: does it close the scans <-> AIBangla gap?]]

## 6. Discussion

[[Implications: frozen features are not enough for fine-grained script; light adaptation is; LoRA vs full FT; which pretraining; data efficiency; cross-dataset robustness.]]

**Limitations.** [[28 × 28 resolution chosen for comparability may hide detail; AIBangla random split; possible Ekush writer leak (form IDs); one learning-rate pilot dataset; no compound characters; single run of probes at full data (deterministic).]]

## 7. Conclusion

[[140 words]]

## Works Cited

See `paper/works_cited.md` (MLA 8; ⚠ entries still need checking).
