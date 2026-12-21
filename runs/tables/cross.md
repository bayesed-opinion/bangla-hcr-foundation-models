Cross-dataset accuracy % (full training data; trained models averaged over seeds)

| Backbone | mean in-domain | mean cross-dataset | retained |
|---|---|---|---|
| ResNet-50 (IN-1k) | 84.6 | 70.9 | 84% |
| ViT-B/16 (IN-21k) | 88.7 | 78.0 | 88% |
| DINOv2-S/14 | 88.4 | 78.3 | 89% |
| DINOv2-B/14 | 89.1 | 79.7 | 89% |
| CLIP ViT-B/16 | 89.8 | 81.2 | 90% |
| SigLIP ViT-B/16 | 89.8 | 82.3 | 92% |
| MAE ViT-B/16 | 90.9 | 80.7 | 89% |
| Small CNN, from scratch | 95.3 | 89.5 | 94% |

**ResNet-50 (IN-1k)** (rows: trained on; columns: tested on)

| train \ test | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| BanglaLekha | 86.8 | 84.5 | 60.3 |
| Ekush | 80.6 | 91.0 | 54.9 |
| AIBangla | 72.6 | 72.7 | 75.9 |

**ViT-B/16 (IN-21k)** (rows: trained on; columns: tested on)

| train \ test | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| BanglaLekha | 90.0 | 89.4 | 68.3 |
| Ekush | 86.0 | 93.8 | 64.5 |
| AIBangla | 80.1 | 79.8 | 82.5 |

**DINOv2-S/14** (rows: trained on; columns: tested on)

| train \ test | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| BanglaLekha | 89.9 | 88.5 | 67.5 |
| Ekush | 86.5 | 93.5 | 66.4 |
| AIBangla | 79.6 | 80.9 | 81.7 |

**DINOv2-B/14** (rows: trained on; columns: tested on)

| train \ test | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| BanglaLekha | 90.6 | 90.1 | 69.4 |
| Ekush | 87.0 | 94.1 | 66.4 |
| AIBangla | 82.1 | 83.5 | 82.7 |

**CLIP ViT-B/16** (rows: trained on; columns: tested on)

| train \ test | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| BanglaLekha | 91.2 | 90.9 | 71.2 |
| Ekush | 88.1 | 94.5 | 69.0 |
| AIBangla | 83.4 | 84.7 | 83.7 |

**SigLIP ViT-B/16** (rows: trained on; columns: tested on)

| train \ test | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| BanglaLekha | 91.5 | 91.6 | 72.1 |
| Ekush | 89.1 | 94.3 | 70.8 |
| AIBangla | 84.0 | 86.3 | 83.5 |

**MAE ViT-B/16** (rows: trained on; columns: tested on)

| train \ test | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| BanglaLekha | 92.3 | 91.0 | 70.6 |
| Ekush | 88.9 | 95.1 | 68.3 |
| AIBangla | 82.1 | 83.4 | 85.2 |

**Small CNN, from scratch** (rows: trained on; columns: tested on)

| train \ test | BanglaLekha | Ekush | AIBangla |
|---|---|---|---|
| BanglaLekha | 96.1 | 96.3 | 80.0 |
| Ekush | 94.4 | 97.7 | 79.6 |
| AIBangla | 92.5 | 94.3 | 92.0 |
