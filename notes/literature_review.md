# Literature Review: Foundation Models for Bangla Handwritten Character Recognition

*Status: completed 18 Dec 2026. Search data and script: `notes/lit_search/`.*

## 1. How the search was done

- **Databases:** OpenAlex (≈250M scholarly works, covers IEEE, Springer, Elsevier, ACL and others) and arXiv. Semantic Scholar was attempted but rate-limited anonymous requests.
- **Queries:** 32 fixed queries over 8 themes (see `lit_search/litsearch.py`):
  1. Bangla HCR with CNNs
  2. Transformers and ViTs for Bangla HCR
  3. Transfer learning for Bangla HCR
  4. Few-shot and low-data Bangla HCR
  5. Foundation models on handwritten characters in any script
  6. Cross-dataset generalisation
  7. Label efficiency of foundation models
  8. Vision-language and multimodal LLMs for Bangla OCR
- **Results:** 750 unique papers, 236 of them on Bangla handwriting or OCR.
- **Screening:**
  1. Automatic keyword screening of titles and abstracts for foundation-model, low-data and cross-dataset terms.
  2. Manual screening of all ≈120 Bangla handwriting papers from 2022–2026.
  3. Full-text reading of the 6 closest papers.
- **Extra targeted web searches:** for DINOv2, CLIP and SigLIP on Bangla, for self-supervised learning on Bangla, and for multimodal LLMs on Bangla OCR.

**Limitations:**
- 43 of the Bangla papers have no abstract in OpenAlex. They were screened by title only; their titles suggest standard CNN or hybrid models.
- Paywalled full texts (IEEE, Springer) were not read beyond their abstracts.
- Kaggle notebooks and blog posts were not treated as literature.

## 2. The landscape

### 2.1 Bangla HCR is saturated *on single datasets*
Most work proposes a new CNN, ensemble, ViT or hybrid, then trains and tests it on **one** dataset:

| Work | Dataset(s) | Reported accuracy |
|---|---|---|
| BanglaNet ensemble (Saha & Rahman, 2024) | CMATERdb / BanglaLekha / Ekush | 98.40 / 97.65 / 97.32 |
| EkushNet (Rabby et al., 2019) | Ekush → CMATERdb | 97.73 / 95.01 |
| Lightweight EfficientViT + augmentation (Chowdhury et al., 2026) | Ekush / AIBangla basic | 97.48 / 97.57 |
| BornoViT (Chowdhury et al., 2026) | BanglaLekha (pretrained on Ekush) | 95.77 |
| ViT vs VGG-16 vs ResNet-50 (Frontiers in Big Data, 2025) | CMATERdb | ViT best (VGG 94.54, ResNet 93.12) |
| Multi-head attention hybrid (Raquib et al., 2026) | new 78-class dataset | 98.84 (unverified) |
| Transfer learning, MobileNet (Karim et al., 2022/2025) | BanglaLekha (84 classes) | 99.46 |
| CompoundDenseNet (Frontiers in AI, 2026) | compound characters | — |

**Takeaway:** another architecture claiming +0.5% on one dataset adds nothing. Reported numbers are also hard to compare, because papers use different class subsets (50 basic, 60, 84 or 24 compound), different splits, and usually a single run with no variance.

### 2.2 Transfer learning: only ImageNet CNNs have been tested
- **Closest prior work: Khatun et al. (2025), "Transferability of ImageNet Weights to Bangla Handwritten Character Recognition: An Evaluation", IEEE QPAIN.**
  - Compares random initialisation, frozen feature extraction and fine-tuning for VGG16, VGG19, ResNet50 and MobileNet.
  - Concludes that *"ImageNet's natural images provide limited transferability to Bangla HCR"* and that the study *"contradicts the conventional reliance upon ImageNet weights."*
  - Uses supervised ImageNet CNNs only. No self-supervised or vision-language foundation models, no label-budget sweep, no cross-dataset test.
- Chatterjee & Dutta (2019): fine-tuned ImageNet ResNet-50 on BanglaLekha, 96.12%.
- Several 2023–2025 papers ensemble pretrained CNNs (VGG, ResNet, Inception).

**Gap:** nobody has tested whether **modern foundation models**, trained with self-supervision (DINOv2, MAE) or with image–text pairs (CLIP, SigLIP), change Khatun et al.'s conclusion.

### 2.3 Few-shot and low-data Bangla HCR uses meta-learning, not foundation models
- **Ahamed et al. (2024, IEEE STI; arXiv 2506.00447):**
  - Prototypical networks (SynergiProtoNet = custom CNN + ResNet18) in 1-, 5- and 10-shot episodes, 5-way.
  - Includes BanglaLekha → CMATERdb, but on **disjoint classes** (consonants → vowels).
  - No foundation models, no supervised label-budget sweep.
- Bangla shorthand Siamese few-shot (2026, PECCII): a different script variant, CNN-based.
- Zero-shot graphemes with CycleGAN (Guo et al., 2023, BLP workshop).

**Gap:** no **label-budget curve** (accuracy vs. labelled images per class) for foundation-model features against supervised CNNs.

### 2.4 Cross-dataset generalisation is almost unstudied
- Only EkushNet (2019) reports a train-on-Ekush, test-on-CMATERdb number.
- BornoViT *pretrains* on Ekush but evaluates within each dataset.
- Atique et al. (2026, arXiv 2612.09931) observe *"important differences between datasets not captured by accuracy alone"*, but do not test across datasets.

**Gap:** no study trains on one of BanglaLekha, Ekush or AIBangla and tests on another over a **shared label space**.

### 2.5 Foundation models on handwriting in other scripts
- **Garrido-Munoz & Calvo-Zaragoza (2026, arXiv 2609.35473), "Handwritten Text Recognition Lives in the High-Pixel Variance Subspace":**
  - For handwritten *text lines* in Latin-script languages, **pixel-reconstruction self-supervision (MAE-style) beats contrastive self-supervision.**
  - Pixel-reconstruction features are also *more label-efficient* and probe better when frozen.
  - **This gives us a testable hypothesis** (see RQ2).
- Effective-rank and few-shot study (arXiv 2606.24903, 2026): evaluates frozen CLIP ViT-B/32 and DINOv2 ViT-S/14 on MNIST and KMNIST few-shot. These are handwritten digits and Japanese cursive, not Bangla.
- The CLIP paper (Radford et al., 2021) notes weak linear-probe and zero-shot performance on handwritten digits.
- DINOv2 has been used for paleography clustering and writer identification, but not for isolated Indic character classification.

### 2.6 Vision-language models and LLMs for Bangla
- Recent work is on **documents, scene text and land records**:
  - BornoDrishti (EACL 2026 industry track): a unified ViT OCR for printed and handwritten documents.
  - BanglaWild (2026): scene text.
  - Fine-tuned VLM on Bengali land records (2026).
- General OCR benchmarks (CC-OCR, OCRBench v2) include handwriting but no Bangla isolated-character evaluation.

**Not directly overlapping** with isolated-character recognition. It's a possible extension (zero-shot VLM baseline), but optional.

## 3. Novelty verdict

**No paper found does any of these:**
- (a) Frozen DINOv2, CLIP, SigLIP or MAE features on Bangla handwriting
- (b) Label-budget curves comparing foundation models with supervised CNNs on Bangla
- (c) Train-on-A, test-on-B across BanglaLekha, Ekush and AIBangla on shared classes

**Positioning:** the study directly extends Khatun et al. (2025), who found ImageNet CNN transfer to be weak, by asking whether modern foundation models change that conclusion. It tests the hypothesis from Garrido-Munoz & Calvo-Zaragoza (2026) on a new script and task, and adds two axes nobody has studied for Bangla: label budgets and cross-dataset generalisation.

**Novelty level:** solid for *Spectrum*. A good empirical contribution for a workshop or regional venue (e.g. ICVGIP or a NeurIPS/ICLR workshop) if extended later with new work.

## 4. Refined research questions

- **RQ1 (Does ImageNet's weak transfer still hold?)** With frozen features and a linear probe, do modern foundation models (DINOv2, CLIP, SigLIP, MAE) transfer to Bangla handwriting better than the ImageNet CNNs that Khatun et al. (2025) found weak?
- **RQ2 (Which pretraining objective works best?)** Does pixel-reconstruction pretraining (MAE) beat self-distillation (DINOv2) and image–text contrastive pretraining (CLIP, SigLIP) for isolated Bangla characters, as Garrido-Munoz & Calvo-Zaragoza (2026) found for Latin handwritten text lines?
- **RQ3 (Label efficiency)** At 1, 5, 10, 50, 100 labelled images per class and the full dataset, how do frozen foundation-model probes, LoRA fine-tuning, ImageNet fine-tuning and a CNN from scratch compare? Where do the curves cross?
- **RQ4 (Cross-dataset generalisation)** On the 50 basic characters shared by BanglaLekha, Ekush and AIBangla, how much accuracy is lost when training on one dataset and testing on another? Are foundation-model features more robust than CNNs trained from scratch?
- **Error analysis:** which characters get confused with each other? Are the confusions the same across models?

## 5. Methodological lessons from prior work (things to do better)

1. **Report mean ± std over ≥3 seeds.** Most prior work reports single runs, and gains of 0.1–1 point are often noise.
2. **Fix and publish the class subset and splits.** Comparability across papers is poor.
3. **Use writer-disjoint splits where metadata allows**, since random splits can leak a writer's style between train and test. BanglaLekha has per-image metadata, and Ekush has 3,086 writers; feasibility to be checked.
4. **Report macro-F1 as well as accuracy**, plus a confusion analysis.
5. **Release code and splits** (GitHub) for reproducibility.

## 6. Key references

1. Khatun, S., Azam, M. S., Aman, N., Sakib, M. N. (2025). Transferability of ImageNet Weights to Bangla Handwritten Character Recognition: An Evaluation. *IEEE QPAIN*. https://doi.org/10.1109/qpain66474.2025.11171810
2. Garrido-Munoz, C., Calvo-Zaragoza, J. (2026). Handwritten Text Recognition Lives in the High-Pixel Variance Subspace. arXiv:2609.35473.
3. Ahamed, M. et al. (2024). Performance Analysis of Few-Shot Learning Approaches for Bangla Handwritten Character and Digit Recognition. *IEEE STI*. arXiv:2506.00447.
4. Chowdhury, R. H., Haque, N., Fatiha, K. (2026). BornoViT: A Novel Efficient Vision Transformer for Bengali Handwritten Basic Characters Classification. arXiv:2603.00755.
5. Chowdhury, R. H., Haque, N., Fatiha, K. (2026). Maximizing Generalization: The Effect of Different Augmentation Techniques on Lightweight Vision Transformer for Bengali Character Classification. arXiv:2603.02591.
6. Saha, C., Rahman, M. M. (2024). BanglaNet: Bangla Handwritten Character Recognition using Ensembling of CNN. arXiv:2401.08035.
7. Karim, M. A. et al. (2022/2025). Isolated Bangla Handwritten Character Classification using Transfer Learning. *ICCA*. arXiv:2509.03061.
8. Raquib, M. et al. (2026). Multi-Head Attention based interaction-aware architecture for Bangla HCR. arXiv:2604.09717.
9. Al Rayhan, M. S. (2026). Confidence-Guided Diffusion Augmentation for Enhanced Bangla Compound Character Recognition. arXiv:2605.10916.
10. Atique, M. M. A. B. et al. (2026). Multimodal Semantic Fusion Architecture for Bangla Handwritten Character and Digit Recognition. arXiv:2612.09931.
11. Fuad, M. et al. (2024). Okkhor-Diffusion: Class Guided Generation of Bangla Isolated Handwritten Characters. *IEEE Access*.
12. Islam, S. M. J. et al. (2026). BornoDrishti: Leveraging Vision Encoders and Domain-Adaptive Learning for Bangla OCR. *EACL Industry*. https://doi.org/10.18653/v1/2026.eacl-industry.20
13. Chatterjee, S., Dutta, R. K. et al. (2019). Bengali Handwritten Character Classification using Transfer Learning on Deep CNN. arXiv:1902.11133.
14. Rabby, A. K. M. S. A. et al. (2019). Ekush: A Multipurpose and Multitype Comprehensive Database for Online Off-Line Bangla Handwritten Characters. *RTIP2R*, Springer CCIS 1037.
15. Biswas, M. et al. (2017). BanglaLekha-Isolated: A multi-purpose comprehensive dataset of Handwritten Bangla Isolated characters. *Data in Brief* 12. DOI 10.17632/hf6sf8zrkc.2
16. AIBangla dataset (2019/2020). Mendeley Data, DOI 10.17632/hf2tt9kxkn.1 (CC BY 4.0).
17. Das, N. et al. (2012). CMATERdb (Jadavpur University). *Applied Soft Computing*.
18. Oquab, M. et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. *TMLR*. arXiv:2304.07193.
19. Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). *ICML*. arXiv:2103.00020.
20. Zhai, X. et al. (2023). Sigmoid Loss for Language Image Pre-Training (SigLIP). *ICCV*.
21. He, K. et al. (2022). Masked Autoencoders Are Scalable Vision Learners (MAE). *CVPR*.
22. Hu, E. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.

*Author lists marked "et al." and a few details (2, 8, 10, 13) still need checking against the PDFs before final citation in MLA style.*
