Per-class accuracy lost under domain shift: (trained on the test set's own dataset) minus (trained on another dataset), averaged over the two other training sets. Largest drops:

- MAE probe, tested on BanglaLekha: mean drop 5.3 pts; worst ছ (cha) −18 → 78%, স (sa) −16 → 68%, য (ya) −14 → 71%, অ (a) −13 → 82%, ড (ḍa) −13 → 79%
- MAE probe, tested on Ekush: mean drop 6.7 pts; worst ড (ḍa) −22 → 71%, স (sa) −19 → 70%, অ (a) −14 → 80%, ম (ma) −14 → 77%, শ (śa) −13 → 82%
- MAE probe, tested on AIBangla: mean drop 15.2 pts; worst শ (śa) −37 → 50%, অ (a) −34 → 57%, হ (ha) −28 → 64%, ভ (bha) −26 → 57%, খ (kha) −26 → 46%
- SigLIP probe, tested on BanglaLekha: mean drop 4.3 pts; worst ম (ma) −12 → 68%, ঊ (ū) −11 → 80%, ঘ (gha) −11 → 72%, উ (u) −9 → 78%, খ (kha) −9 → 75%
- SigLIP probe, tested on Ekush: mean drop 5.0 pts; worst ঘ (gha) −14 → 75%, ম (ma) −14 → 74%, ড (ḍa) −13 → 80%, স (sa) −12 → 77%, অ (a) −10 → 83%
- SigLIP probe, tested on AIBangla: mean drop 11.7 pts; worst ই (i) −24 → 60%, ন (na) −24 → 56%, খ (kha) −21 → 51%, অ (a) −20 → 67%, শ (śa) −20 → 64%
- CNN (scratch), tested on BanglaLekha: mean drop 2.1 pts; worst ষ (ṣa) −6 → 89%, ম (ma) −6 → 84%, স (sa) −6 → 89%, শ (śa) −5 → 92%, ঘ (gha) −5 → 88%
- CNN (scratch), tested on Ekush: mean drop 2.2 pts; worst ভ (bha) −8 → 86%, শ (śa) −7 → 92%, য (ya) −7 → 83%, ঁ (m̐ (candrabindu)) −6 → 94%, অ (a) −5 → 93%
- CNN (scratch), tested on AIBangla: mean drop 11.6 pts; worst য (ya) −22 → 65%, ম (ma) −21 → 69%, খ (kha) −21 → 69%, ন (na) −19 → 68%, শ (śa) −17 → 76%
