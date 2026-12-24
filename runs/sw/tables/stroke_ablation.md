Stroke-width normalisation, full training data: accuracy change (normalised − original, points) with 95% CI (paired bootstrap over writers / images). * = CI excludes 0.

| system | mean in-domain | mean cross-dataset | scans → AIBangla | AIBangla → scans |
|---|---|---|---|---|
| clip_b16 | 90.3 → 88.6 (-1.7; 3/3 pairs significant) | 82.2 → 82.0 (-0.2; 1/6 pairs significant) | 72.0 → 72.1 (+0.0; 0/2 pairs significant) | 84.9 → 85.1 (+0.2; 0/2 pairs significant) |
| cnn_scratch | 95.8 → 94.0 (-1.7; 3/3 pairs significant) | 90.5 → 89.1 (-1.4; 6/6 pairs significant) | 82.0 → 80.3 (-1.7; 2/2 pairs significant) | 94.1 → 92.7 (-1.4; 2/2 pairs significant) |
| dinov2_b14 | 89.8 → 87.8 (-1.9; 3/3 pairs significant) | 80.7 → 80.9 (+0.2; 2/6 pairs significant) | 69.8 → 70.0 (+0.2; 0/2 pairs significant) | 83.9 → 84.5 (+0.6; 1/2 pairs significant) |
| dinov2_b14+lora | 96.0 → 94.0 (-2.0; 3/3 pairs significant) | 92.6 → 90.5 (-2.2; 6/6 pairs significant) | 86.0 → 82.8 (-3.2; 2/2 pairs significant) | 95.8 → 93.9 (-1.9; 2/2 pairs significant) |
| dinov2_s14 | 88.8 → 87.1 (-1.7; 3/3 pairs significant) | 79.2 → 80.0 (+0.8; 5/6 pairs significant) | 68.8 → 69.0 (+0.2; 1/2 pairs significant) | 81.4 → 83.2 (+1.8; 2/2 pairs significant) |
| mae_b16 | 91.4 → 89.8 (-1.6; 3/3 pairs significant) | 82.3 → 83.2 (+0.9; 4/6 pairs significant) | 71.3 → 73.2 (+1.9; 2/2 pairs significant) | 85.7 → 86.3 (+0.5; 1/2 pairs significant) |
| resnet50_in1k | 85.2 → 85.1 (-0.1; 0/3 pairs significant) | 71.9 → 75.9 (+4.0; 6/6 pairs significant) | 59.0 → 64.5 (+5.4; 2/2 pairs significant) | 73.9 → 78.8 (+4.9; 2/2 pairs significant) |
| siglip_b16 | 90.4 → 88.8 (-1.6; 3/3 pairs significant) | 83.4 → 82.6 (-0.7; 3/6 pairs significant) | 73.5 → 73.3 (-0.2; 0/2 pairs significant) | 86.2 → 85.6 (-0.6; 1/2 pairs significant) |
| vitb16_in21k | 89.3 → 87.5 (-1.8; 3/3 pairs significant) | 79.2 → 80.3 (+1.1; 4/6 pairs significant) | 68.3 → 69.8 (+1.5; 2/2 pairs significant) | 81.6 → 83.4 (+1.8; 2/2 pairs significant) |

Per pair (points, 95% CI):

- clip_b16 BL→BL: 91.3 → 89.8, -1.55 [-1.96, -1.11]*
- clip_b16 BL→Ek: 91.0 → 90.7, -0.29 [-0.65, +0.07]
- clip_b16 BL→AI: 73.1 → 73.3, +0.16 [-0.52, +0.81]
- clip_b16 Ek→BL: 88.1 → 86.9, -1.24 [-1.74, -0.73]*
- clip_b16 Ek→Ek: 94.4 → 93.4, -1.02 [-1.30, -0.72]*
- clip_b16 Ek→AI: 70.9 → 70.9, -0.06 [-0.76, +0.58]
- clip_b16 AI→BL: 84.4 → 84.9, +0.48 [-0.13, +1.07]
- clip_b16 AI→Ek: 85.4 → 85.3, -0.10 [-0.53, +0.36]
- clip_b16 AI→AI: 85.0 → 82.6, -2.40 [-3.04, -1.77]*
- cnn_scratch BL→BL: 96.1 → 94.7, -1.39 [-1.63, -1.15]*
- cnn_scratch BL→Ek: 96.2 → 95.4, -0.87 [-1.05, -0.69]*
- cnn_scratch BL→AI: 82.3 → 80.6, -1.67 [-2.04, -1.30]*
- cnn_scratch Ek→BL: 94.5 → 93.3, -1.22 [-1.44, -0.99]*
- cnn_scratch Ek→Ek: 97.7 → 96.9, -0.80 [-0.96, -0.64]*
- cnn_scratch Ek→AI: 81.7 → 80.0, -1.70 [-2.07, -1.32]*
- cnn_scratch AI→BL: 93.5 → 92.1, -1.38 [-1.63, -1.14]*
- cnn_scratch AI→Ek: 94.6 → 93.2, -1.44 [-1.66, -1.20]*
- cnn_scratch AI→AI: 93.6 → 90.5, -3.02 [-3.35, -2.69]*
- dinov2_b14 BL→BL: 90.7 → 89.5, -1.22 [-1.74, -0.71]*
- dinov2_b14 BL→Ek: 90.0 → 90.3, +0.23 [-0.15, +0.63]
- dinov2_b14 BL→AI: 71.4 → 71.6, +0.22 [-0.47, +0.90]
- dinov2_b14 Ek→BL: 87.1 → 86.3, -0.86 [-1.42, -0.28]*
- dinov2_b14 Ek→Ek: 94.1 → 93.2, -0.92 [-1.25, -0.61]*
- dinov2_b14 Ek→AI: 68.1 → 68.3, +0.23 [-0.54, +1.01]
- dinov2_b14 AI→BL: 83.6 → 84.6, +1.03 [+0.40, +1.64]*
- dinov2_b14 AI→Ek: 84.3 → 84.4, +0.17 [-0.35, +0.68]
- dinov2_b14 AI→AI: 84.5 → 80.8, -3.65 [-4.32, -3.04]*
- dinov2_b14+lora BL→BL: 96.2 → 94.7, -1.50 [-1.76, -1.27]*
- dinov2_b14+lora BL→Ek: 97.1 → 95.9, -1.20 [-1.41, -1.00]*
- dinov2_b14+lora BL→AI: 86.4 → 83.2, -3.14 [-3.52, -2.76]*
- dinov2_b14+lora Ek→BL: 94.8 → 93.3, -1.54 [-1.83, -1.24]*
- dinov2_b14+lora Ek→Ek: 97.7 → 96.7, -1.05 [-1.23, -0.88]*
- dinov2_b14+lora Ek→AI: 85.7 → 82.5, -3.24 [-3.60, -2.86]*
- dinov2_b14+lora AI→BL: 95.1 → 93.0, -2.09 [-2.40, -1.80]*
- dinov2_b14+lora AI→Ek: 96.6 → 94.8, -1.73 [-1.94, -1.53]*
- dinov2_b14+lora AI→AI: 94.1 → 90.7, -3.35 [-3.70, -3.03]*
- dinov2_s14 BL→BL: 90.0 → 89.1, -0.91 [-1.39, -0.40]*
- dinov2_s14 BL→Ek: 88.4 → 89.7, +1.27 [+0.85, +1.71]*
- dinov2_s14 BL→AI: 69.3 → 70.2, +0.90 [+0.17, +1.63]*
- dinov2_s14 Ek→BL: 86.5 → 85.9, -0.68 [-1.25, -0.13]*
- dinov2_s14 Ek→Ek: 93.5 → 93.0, -0.57 [-0.93, -0.24]*
- dinov2_s14 Ek→AI: 68.2 → 67.8, -0.45 [-1.17, +0.27]
- dinov2_s14 AI→BL: 81.2 → 83.0, +1.78 [+1.11, +2.47]*
- dinov2_s14 AI→Ek: 81.6 → 83.5, +1.89 [+1.29, +2.49]*
- dinov2_s14 AI→AI: 82.9 → 79.2, -3.69 [-4.37, -3.02]*
- mae_b16 BL→BL: 92.5 → 91.3, -1.23 [-1.64, -0.83]*
- mae_b16 BL→Ek: 90.9 → 92.0, +1.13 [+0.77, +1.51]*
- mae_b16 BL→AI: 72.3 → 74.9, +2.55 [+1.90, +3.19]*
- mae_b16 Ek→BL: 89.0 → 88.5, -0.48 [-0.99, +0.01]
- mae_b16 Ek→Ek: 95.1 → 94.3, -0.83 [-1.11, -0.59]*
- mae_b16 Ek→AI: 70.3 → 71.5, +1.21 [+0.53, +1.90]*
- mae_b16 AI→BL: 85.4 → 86.2, +0.73 [+0.09, +1.38]*
- mae_b16 AI→Ek: 86.0 → 86.4, +0.36 [-0.09, +0.82]
- mae_b16 AI→AI: 86.6 → 83.9, -2.66 [-3.28, -2.09]*
- resnet50_in1k BL→BL: 87.1 → 87.0, -0.12 [-0.66, +0.40]
- resnet50_in1k BL→Ek: 84.7 → 86.7, +1.98 [+1.48, +2.50]*
- resnet50_in1k BL→AI: 61.6 → 67.1, +5.47 [+4.72, +6.25]*
- resnet50_in1k Ek→BL: 80.7 → 82.0, +1.33 [+0.71, +1.90]*
- resnet50_in1k Ek→Ek: 91.0 → 91.2, +0.17 [-0.21, +0.55]
- resnet50_in1k Ek→AI: 56.4 → 61.8, +5.38 [+4.57, +6.15]*
- resnet50_in1k AI→BL: 74.3 → 79.5, +5.22 [+4.37, +6.13]*
- resnet50_in1k AI→Ek: 73.5 → 78.1, +4.58 [+3.96, +5.21]*
- resnet50_in1k AI→AI: 77.6 → 77.2, -0.38 [-1.11, +0.29]
- siglip_b16 BL→BL: 91.6 → 89.8, -1.76 [-2.25, -1.26]*
- siglip_b16 BL→Ek: 91.7 → 90.9, -0.77 [-1.11, -0.41]*
- siglip_b16 BL→AI: 74.3 → 74.1, -0.22 [-0.93, +0.45]
- siglip_b16 Ek→BL: 89.1 → 87.2, -1.90 [-2.42, -1.36]*
- siglip_b16 Ek→Ek: 94.3 → 93.6, -0.64 [-0.94, -0.34]*
- siglip_b16 Ek→AI: 72.6 → 72.5, -0.12 [-0.77, +0.57]
- siglip_b16 AI→BL: 85.5 → 85.2, -0.36 [-0.91, +0.17]
- siglip_b16 AI→Ek: 86.9 → 86.0, -0.91 [-1.33, -0.48]*
- siglip_b16 AI→AI: 85.2 → 82.9, -2.25 [-2.89, -1.63]*
- vitb16_in21k BL→BL: 90.2 → 88.9, -1.31 [-1.79, -0.83]*
- vitb16_in21k BL→Ek: 89.4 → 89.8, +0.40 [-0.01, +0.84]
- vitb16_in21k BL→AI: 70.4 → 71.3, +0.96 [+0.31, +1.66]*
- vitb16_in21k Ek→BL: 86.0 → 85.9, -0.09 [-0.63, +0.44]
- vitb16_in21k Ek→Ek: 93.8 → 92.9, -0.83 [-1.18, -0.49]*
- vitb16_in21k Ek→AI: 66.2 → 68.2, +1.96 [+1.23, +2.70]*
- vitb16_in21k AI→BL: 81.8 → 83.3, +1.55 [+0.87, +2.23]*
- vitb16_in21k AI→Ek: 81.5 → 83.5, +2.00 [+1.45, +2.53]*
- vitb16_in21k AI→AI: 83.9 → 80.6, -3.27 [-3.95, -2.62]*
