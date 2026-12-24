Most-confused character pairs (in-domain test, full training data). Rate = mean of the two directed confusion rates (% of the true class's test images); share = % of all the system's errors. Trained systems: seeds pooled.


### BanglaLekha

| # | MAE probe (acc 92.5) | SigLIP probe (acc 91.6) | CNN (scratch) (acc 96.1) | ViT-B (IN-21k) full FT (acc 96.4) | DINOv2-B LoRA (acc 96.2) |
|---|---|---|---|---|---|
| 1 | ড–ভ (ḍa/bha) 7.9%, share 4.2% | ড–ভ (ḍa/bha) 7.9%, share 3.8% | ড–ভ (ḍa/bha) 5.6%, share 5.8% | ণ–ন (ṇa/na) 5.7%, share 6.4% | ণ–ন (ṇa/na) 5.5%, share 5.9% |
| 2 | ণ–ন (ṇa/na) 5.4%, share 2.9% | ণ–ন (ṇa/na) 6.4%, share 3.0% | ণ–ন (ṇa/na) 5.6%, share 5.8% | ড–ভ (ḍa/bha) 4.4%, share 4.9% | ড–ভ (ḍa/bha) 4.4%, share 4.6% |
| 3 | ম–স (ma/sa) 4.9%, share 2.6% | উ–ঊ (u/ū) 5.4%, share 2.6% | খ–থ (kha/tha) 3.6%, share 3.7% | খ–থ (kha/tha) 3.7%, share 4.1% | খ–থ (kha/tha) 3.3%, share 3.5% |
| 4 | খ–থ (kha/tha) 4.1%, share 2.2% | ম–স (ma/sa) 5.2%, share 2.5% | চ–ঢ (ca/ḍha) 3.3%, share 3.4% | চ–ঢ (ca/ḍha) 3.5%, share 3.9% | চ–ঢ (ca/ḍha) 3.2%, share 3.4% |
| 5 | চ–ঢ (ca/ḍha) 3.9%, share 2.1% | ই–ঈ (i/ī) 4.5%, share 2.2% | খ–ঘ (kha/gha) 2.9%, share 3.0% | খ–ঘ (kha/gha) 2.9%, share 3.3% | ঘ–য (gha/ya) 2.6%, share 2.8% |
| 6 | ঙ–ভ (ṅa/bha) 3.5%, share 1.9% | ঙ–ভ (ṅa/bha) 3.5%, share 1.7% | ঘ–য (gha/ya) 2.7%, share 2.8% | ঋ–ধ (r̥/dha) 2.4%, share 2.7% | খ–ঘ (kha/gha) 2.6%, share 2.7% |
| 7 | ঘ–য (gha/ya) 3.4%, share 1.8% | খ–থ (kha/tha) 3.4%, share 1.6% | ঙ–ভ (ṅa/bha) 2.6%, share 2.7% | ঘ–য (gha/ya) 2.4%, share 2.7% | ম–স (ma/sa) 2.4%, share 2.6% |
| 8 | ম–শ (ma/śa) 3.4%, share 1.8% | চ–ঢ (ca/ḍha) 3.2%, share 1.5% | ম–স (ma/sa) 2.2%, share 2.3% | ম–স (ma/sa) 2.3%, share 2.6% | ঙ–ভ (ṅa/bha) 2.3%, share 2.5% |
| 9 | উ–ঊ (u/ū) 3.4%, share 1.8% | থ–য (tha/ya) 3.0%, share 1.4% | উ–ঊ (u/ū) 2.1%, share 2.2% | ঙ–ভ (ṅa/bha) 2.2%, share 2.5% | থ–য (tha/ya) 2.2%, share 2.3% |
| 10 | খ–ঘ (kha/gha) 3.2%, share 1.7% | ঠ–ধ (ṭha/dha) 2.9%, share 1.4% | ঋ–ধ (r̥/dha) 1.9%, share 2.0% | থ–য (tha/ya) 2.1%, share 2.4% | ঋ–ধ (r̥/dha) 2.1%, share 2.2% |

Share of all errors in the top 10 pairs: MAE probe 23%, SigLIP probe 22%, CNN (scratch) 34%, ViT-B (IN-21k) full FT 36%, DINOv2-B LoRA 33% (of 1,225 possible pairs).

### Ekush

| # | MAE probe (acc 95.1) | SigLIP probe (acc 94.3) | CNN (scratch) (acc 97.7) | ViT-B (IN-21k) full FT (acc 97.9) | DINOv2-B LoRA (acc 97.7) |
|---|---|---|---|---|---|
| 1 | উ–ঊ (u/ū) 4.7%, share 3.7% | উ–ঊ (u/ū) 6.9%, share 4.7% | ণ–ন (ṇa/na) 4.1%, share 6.8% | ণ–ন (ṇa/na) 3.8%, share 7.1% | ণ–ন (ṇa/na) 3.6%, share 6.3% |
| 2 | ড–ভ (ḍa/bha) 4.4%, share 3.6% | ড–ভ (ḍa/bha) 4.7%, share 3.3% | ঘ–য (gha/ya) 2.9%, share 4.8% | ঘ–য (gha/ya) 2.8%, share 5.0% | ঘ–য (gha/ya) 2.9%, share 5.0% |
| 3 | ণ–ন (ṇa/na) 4.1%, share 3.3% | ণ–ন (ṇa/na) 4.4%, share 3.1% | উ–ঊ (u/ū) 2.7%, share 4.2% | উ–ঊ (u/ū) 2.5%, share 4.5% | য–ষ (ya/ṣa) 2.7%, share 4.5% |
| 4 | য–ষ (ya/ṣa) 3.5%, share 2.9% | য–ষ (ya/ṣa) 4.3%, share 3.0% | য–ষ (ya/ṣa) 2.6%, share 4.3% | য–ষ (ya/ṣa) 2.3%, share 4.1% | উ–ঊ (u/ū) 2.4%, share 4.0% |
| 5 | ঘ–য (gha/ya) 3.2%, share 2.5% | ঘ–য (gha/ya) 4.2%, share 2.8% | দ–প (da/pa) 2.1%, share 3.5% | দ–প (da/pa) 2.1%, share 3.8% | দ–প (da/pa) 1.9%, share 3.3% |
| 6 | খ–থ (kha/tha) 3.1%, share 2.8% | ম–স (ma/sa) 3.1%, share 2.1% | ড–ভ (ḍa/bha) 1.8%, share 3.1% | ড–ভ (ḍa/bha) 1.8%, share 3.3% | ড–ভ (ḍa/bha) 1.9%, share 3.3% |
| 7 | ম–স (ma/sa) 3.1%, share 2.5% | দ–প (da/pa) 3.1%, share 2.1% | খ–ঘ (kha/gha) 1.7%, share 2.8% | চ–ঢ (ca/ḍha) 1.6%, share 2.9% | অ–আ (a/ā) 1.5%, share 2.6% |
| 8 | দ–প (da/pa) 2.6%, share 2.1% | খ–থ (kha/tha) 2.7%, share 2.0% | ম–স (ma/sa) 1.4%, share 2.4% | খ–ঘ (kha/gha) 1.5%, share 2.7% | ম–স (ma/sa) 1.5%, share 2.6% |
| 9 | অ–আ (a/ā) 2.5%, share 2.1% | ই–ঈ (i/ī) 2.5%, share 1.8% | চ–ঢ (ca/ḍha) 1.4%, share 2.3% | ম–স (ma/sa) 1.4%, share 2.7% | ঙ–ভ (ṅa/bha) 1.4%, share 2.5% |
| 10 | থ–য (tha/ya) 2.4%, share 2.1% | থ–য (tha/ya) 2.4%, share 1.8% | ঙ–ভ (ṅa/bha) 1.3%, share 2.2% | ঙ–ভ (ṅa/bha) 1.2%, share 2.3% | চ–ঢ (ca/ḍha) 1.4%, share 2.4% |

Share of all errors in the top 10 pairs: MAE probe 27%, SigLIP probe 27%, CNN (scratch) 36%, ViT-B (IN-21k) full FT 38%, DINOv2-B LoRA 37% (of 1,225 possible pairs).

### AIBangla

| # | MAE probe (acc 86.6) | SigLIP probe (acc 85.2) | CNN (scratch) (acc 93.6) | ViT-B (IN-21k) full FT (acc 94.7) | DINOv2-B LoRA (acc 94.1) |
|---|---|---|---|---|---|
| 1 | ড–ভ (ḍa/bha) 6.6%, share 2.0% | ড–ভ (ḍa/bha) 8.0%, share 2.2% | ণ–ন (ṇa/na) 5.9%, share 3.7% | ণ–ন (ṇa/na) 5.0%, share 3.7% | ণ–ন (ṇa/na) 5.3%, share 3.5% |
| 2 | খ–থ (kha/tha) 6.0%, share 1.9% | ণ–ন (ṇa/na) 6.6%, share 1.8% | ড–ড় (ḍa/ṛa) 4.1%, share 2.5% | ড–ভ (ḍa/bha) 3.8%, share 3.0% | ঢ–ঢ় (ḍha/ṛha) 4.3%, share 3.0% |
| 3 | ণ–ন (ṇa/na) 5.8%, share 1.7% | ই–ঈ (i/ī) 6.4%, share 1.7% | য–ষ (ya/ṣa) 4.0%, share 2.5% | খ–থ (kha/tha) 3.8%, share 3.0% | ড–ভ (ḍa/bha) 4.0%, share 2.8% |
| 4 | ই–ঈ (i/ī) 5.4%, share 1.6% | ম–স (ma/sa) 6.1%, share 1.6% | ড–ভ (ḍa/bha) 3.8%, share 2.4% | ঢ–ঢ় (ḍha/ṛha) 3.8%, share 2.9% | য–ষ (ya/ṣa) 4.0%, share 2.7% |
| 5 | ম–স (ma/sa) 5.1%, share 1.5% | য–ষ (ya/ṣa) 5.8%, share 1.5% | খ–থ (kha/tha) 3.8%, share 2.5% | ড–ড় (ḍa/ṛa) 3.7%, share 2.8% | ম–স (ma/sa) 4.0%, share 2.6% |
| 6 | ঢ–ঢ় (ḍha/ṛha) 4.7%, share 1.4% | উ–ঊ (u/ū) 5.2%, share 1.4% | ঢ–ঢ় (ḍha/ṛha) 3.7%, share 2.4% | য–ষ (ya/ṣa) 3.4%, share 2.5% | ড–ড় (ḍa/ṛa) 3.9%, share 2.6% |
| 7 | ড–ড় (ḍa/ṛa) 4.4%, share 1.3% | ঢ–ঢ় (ḍha/ṛha) 5.2%, share 1.4% | চ–ঢ (ca/ḍha) 3.1%, share 1.9% | ম–স (ma/sa) 2.8%, share 2.1% | খ–থ (kha/tha) 3.9%, share 2.7% |
| 8 | উ–ঊ (u/ū) 4.0%, share 1.2% | ত–ভ (ta/bha) 5.1%, share 1.4% | ম–স (ma/sa) 3.0%, share 1.8% | খ–ঘ (kha/gha) 2.7%, share 2.1% | খ–ঘ (kha/gha) 3.5%, share 2.5% |
| 9 | ঘ–য (gha/ya) 3.9%, share 1.2% | খ–থ (kha/tha) 5.0%, share 1.4% | খ–ঘ (kha/gha) 2.7%, share 1.7% | চ–ঢ (ca/ḍha) 2.5%, share 1.8% | চ–ঢ (ca/ḍha) 2.5%, share 1.6% |
| 10 | ক–ফ (ka/pha) 3.8%, share 1.1% | ড–ড় (ḍa/ṛa) 4.4%, share 1.2% | ব–র (ba/ra) 2.4%, share 1.5% | ঘ–য (gha/ya) 2.3%, share 1.7% | ট–ঠ (ṭa/ṭha) 2.4%, share 1.6% |

Share of all errors in the top 10 pairs: MAE probe 15%, SigLIP probe 16%, CNN (scratch) 23%, ViT-B (IN-21k) full FT 26%, DINOv2-B LoRA 26% (of 1,225 possible pairs).
