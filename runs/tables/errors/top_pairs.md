Most-confused character pairs (in-domain test, full training data). Rate = mean of the two directed confusion rates (% of the true class's test images); share = % of all the system's errors. Trained systems: seeds pooled.


### BanglaLekha

| # | MAE probe (acc 92.3) | SigLIP probe (acc 91.5) | CNN (scratch) (acc 96.1) |
|---|---|---|---|
| 1 | ড–ভ (ḍa/bha) 7.7%, share 4.0% | ড–ভ (ḍa/bha) 8.1%, share 3.8% | ণ–ন (ṇa/na) 5.1%, share 5.2% |
| 2 | ণ–ন (ṇa/na) 5.5%, share 2.9% | ণ–ন (ṇa/na) 6.0%, share 2.9% | ড–ভ (ḍa/bha) 4.9%, share 5.0% |
| 3 | ম–স (ma/sa) 5.4%, share 2.8% | উ–ঊ (u/ū) 5.2%, share 2.5% | খ–থ (kha/tha) 3.8%, share 3.9% |
| 4 | খ–থ (kha/tha) 4.1%, share 2.1% | ম–স (ma/sa) 5.2%, share 2.5% | খ–ঘ (kha/gha) 3.1%, share 3.1% |
| 5 | চ–ঢ (ca/ḍha) 3.9%, share 2.0% | ই–ঈ (i/ī) 4.2%, share 2.0% | চ–ঢ (ca/ḍha) 3.0%, share 3.1% |
| 6 | উ–ঊ (u/ū) 3.9%, share 2.0% | খ–থ (kha/tha) 3.9%, share 1.8% | ঘ–য (gha/ya) 2.9%, share 2.9% |
| 7 | ঙ–ভ (ṅa/bha) 3.9%, share 2.0% | থ–য (tha/ya) 3.0%, share 1.4% | ঙ–ভ (ṅa/bha) 2.6%, share 2.6% |
| 8 | ই–ঈ (i/ī) 3.7%, share 1.9% | চ–ঢ (ca/ḍha) 3.0%, share 1.4% | ম–স (ma/sa) 2.3%, share 2.4% |
| 9 | ঘ–য (gha/ya) 3.5%, share 1.8% | ঙ–ভ (ṅa/bha) 3.0%, share 1.4% | ঋ–ধ (r̥/dha) 2.0%, share 2.1% |
| 10 | খ–ঘ (kha/gha) 3.2%, share 1.7% | ঘ–স (gha/sa) 2.9%, share 1.4% | থ–য (tha/ya) 1.9%, share 2.0% |

Share of all errors in the top 10 pairs: MAE probe 23%, SigLIP probe 21%, CNN (scratch) 32% (of 1,225 possible pairs).

### Ekush

| # | MAE probe (acc 95.1) | SigLIP probe (acc 94.3) | CNN (scratch) (acc 97.7) |
|---|---|---|---|
| 1 | উ–ঊ (u/ū) 4.6%, share 3.6% | উ–ঊ (u/ū) 6.9%, share 4.7% | ণ–ন (ṇa/na) 4.0%, share 7.0% |
| 2 | ড–ভ (ḍa/bha) 4.4%, share 3.6% | ড–ভ (ḍa/bha) 4.7%, share 3.3% | ঘ–য (gha/ya) 2.8%, share 4.7% |
| 3 | ণ–ন (ṇa/na) 4.2%, share 3.4% | ণ–ন (ṇa/na) 4.4%, share 3.1% | উ–ঊ (u/ū) 2.5%, share 4.2% |
| 4 | য–ষ (ya/ṣa) 3.6%, share 2.9% | য–ষ (ya/ṣa) 4.3%, share 3.0% | য–ষ (ya/ṣa) 2.4%, share 4.2% |
| 5 | ঘ–য (gha/ya) 3.2%, share 2.5% | ঘ–য (gha/ya) 4.1%, share 2.7% | দ–প (da/pa) 2.0%, share 3.5% |
| 6 | খ–থ (kha/tha) 3.1%, share 2.8% | ম–স (ma/sa) 3.1%, share 2.1% | ড–ভ (ḍa/bha) 1.9%, share 3.4% |
| 7 | ম–স (ma/sa) 3.1%, share 2.5% | দ–প (da/pa) 3.1%, share 2.1% | ঙ–ভ (ṅa/bha) 1.6%, share 2.8% |
| 8 | অ–আ (a/ā) 2.5%, share 2.1% | খ–থ (kha/tha) 2.7%, share 2.0% | খ–ঘ (kha/gha) 1.5%, share 2.6% |
| 9 | দ–প (da/pa) 2.5%, share 2.1% | ই–ঈ (i/ī) 2.6%, share 1.8% | চ–ঢ (ca/ḍha) 1.4%, share 2.5% |
| 10 | থ–য (tha/ya) 2.4%, share 2.1% | থ–য (tha/ya) 2.3%, share 1.7% | ম–স (ma/sa) 1.4%, share 2.5% |

Share of all errors in the top 10 pairs: MAE probe 27%, SigLIP probe 27%, CNN (scratch) 37% (of 1,225 possible pairs).

### AIBangla

| # | MAE probe (acc 85.2) | SigLIP probe (acc 83.5) | CNN (scratch) (acc 92.0) |
|---|---|---|---|
| 1 | ঢ–ঢ় (ḍha/ṛha) 13.7%, share 3.8% | ঢ–ঢ় (ḍha/ṛha) 15.5%, share 3.8% | ঢ–ঢ় (ḍha/ṛha) 12.1%, share 6.1% |
| 2 | ড–ড় (ḍa/ṛa) 11.5%, share 3.1% | ড–ড় (ḍa/ṛa) 11.3%, share 2.7% | ব–র (ba/ra) 9.1%, share 4.6% |
| 3 | ব–র (ba/ra) 8.7%, share 2.4% | য–য় (ya/ẏa) 8.9%, share 2.2% | ড–ড় (ḍa/ṛa) 8.7%, share 4.3% |
| 4 | ড–ভ (ḍa/bha) 6.8%, share 1.9% | ব–র (ba/ra) 7.9%, share 2.0% | য–য় (ya/ẏa) 8.1%, share 4.0% |
| 5 | য–য় (ya/ẏa) 5.8%, share 1.6% | ড–ভ (ḍa/bha) 6.6%, share 1.6% | ণ–ন (ṇa/na) 4.7%, share 2.3% |
| 6 | খ–থ (kha/tha) 5.4%, share 1.5% | ই–ঈ (i/ī) 6.0%, share 1.5% | য–ষ (ya/ṣa) 4.6%, share 2.2% |
| 7 | ই–ঈ (i/ī) 5.2%, share 1.4% | ণ–ন (ṇa/na) 5.8%, share 1.4% | খ–থ (kha/tha) 4.3%, share 2.2% |
| 8 | ম–স (ma/sa) 5.0%, share 1.3% | য–ষ (ya/ṣa) 5.8%, share 1.4% | ড–ভ (ḍa/bha) 4.0%, share 2.0% |
| 9 | ণ–ন (ṇa/na) 5.0%, share 1.3% | ম–স (ma/sa) 5.4%, share 1.3% | খ–ঘ (kha/gha) 3.0%, share 1.6% |
| 10 | য–ষ (ya/ṣa) 4.9%, share 1.3% | খ–থ (kha/tha) 4.6%, share 1.2% | চ–ঢ (ca/ḍha) 2.7%, share 1.3% |

Share of all errors in the top 10 pairs: MAE probe 20%, SigLIP probe 19%, CNN (scratch) 31% (of 1,225 possible pairs).
