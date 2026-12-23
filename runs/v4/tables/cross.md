Cross-dataset accuracy % (full training data; trained systems averaged over seeds)

| System | mean in-domain | mean cross-dataset | retained | scans → AIBangla | AIBangla → scans |
|---|---|---|---|---|---|
| ResNet-50 (IN-1k) · probe | 84.6 | 70.9 | 84% | 57.6 | 72.7 |
| ViT-B/16 (IN-21k) · probe | 88.7 | 78.0 | 88% | 66.4 | 79.9 |
| DINOv2-S/14 · probe | 88.4 | 78.3 | 89% | 67.0 | 80.3 |
| DINOv2-B/14 · probe | 89.1 | 79.7 | 89% | 67.9 | 82.8 |
| CLIP ViT-B/16 · probe | 89.8 | 81.2 | 90% | 70.1 | 84.0 |
| SigLIP ViT-B/16 · probe | 89.8 | 82.3 | 92% | 71.4 | 85.1 |
| MAE ViT-B/16 · probe | 90.9 | 80.7 | 89% | 69.4 | 82.8 |
| Small CNN, from scratch | 95.3 | 89.5 | 94% | 79.8 | 93.4 |
