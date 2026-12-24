Cross-dataset accuracy % (full training data; trained systems averaged over seeds)

| System | mean in-domain | mean cross-dataset | retained | scans → AIBangla | AIBangla → scans |
|---|---|---|---|---|---|
| ResNet-50 (IN-1k) · probe | 85.2 | 71.9 | 84% | 59.0 | 73.9 |
| ViT-B/16 (IN-21k) · probe | 89.3 | 79.2 | 89% | 68.3 | 81.6 |
| DINOv2-S/14 · probe | 88.8 | 79.2 | 89% | 68.8 | 81.4 |
| DINOv2-B/14 · probe | 89.8 | 80.7 | 90% | 69.8 | 83.9 |
| CLIP ViT-B/16 · probe | 90.3 | 82.2 | 91% | 72.0 | 84.9 |
| SigLIP ViT-B/16 · probe | 90.4 | 83.4 | 92% | 73.5 | 86.2 |
| MAE ViT-B/16 · probe | 91.4 | 82.3 | 90% | 71.3 | 85.7 |
| Small CNN, from scratch | 95.8 | 90.5 | 94% | 82.0 | 94.1 |
| ResNet-50 (IN-1k) · full FT | 95.8 | 91.1 | 95% | 83.0 | 94.9 |
| ViT-B/16 (IN-21k) · LoRA | 95.9 | 92.2 | 96% | 85.3 | 95.5 |
| ViT-B/16 (IN-21k) · full FT | 96.3 | 92.3 | 96% | 85.5 | 95.3 |
| DINOv2-S/14 · LoRA | 95.8 | 92.3 | 96% | 85.4 | 95.6 |
| DINOv2-S/14 · full FT | 96.3 | 92.5 | 96% | 86.0 | 95.4 |
| DINOv2-B/14 · LoRA | 96.0 | 92.6 | 96% | 86.0 | 95.8 |
| DINOv2-B/14 · full FT | 96.2 | 92.2 | 96% | 85.5 | 95.2 |
| CLIP ViT-B/16 · LoRA | 95.4 | 91.8 | 96% | 84.9 | 95.0 |
| CLIP ViT-B/16 · full FT | 96.3 | 92.5 | 96% | 86.0 | 95.4 |
| SigLIP ViT-B/16 · LoRA | 95.8 | 92.2 | 96% | 85.4 | 95.2 |
| SigLIP ViT-B/16 · full FT | 96.2 | 92.3 | 96% | 85.5 | 95.4 |
| MAE ViT-B/16 · LoRA | 95.7 | 91.9 | 96% | 85.0 | 95.0 |
| MAE ViT-B/16 · full FT | 96.2 | 92.1 | 96% | 85.5 | 95.0 |
