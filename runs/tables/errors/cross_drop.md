Per-class accuracy lost under domain shift: (trained on the test set's own dataset) minus (trained on another dataset), averaged over the two other training sets. Largest drops:

- MAE probe, tested on BanglaLekha: mean drop 6.8 pts; worst য (ya) −23 → 63%, স (sa) −16 → 68%, ছ (cha) −16 → 80%, ড (ḍa) −16 → 75%, অ (a) −14 → 80%
- MAE probe, tested on Ekush: mean drop 7.9 pts; worst ড (ḍa) −25 → 68%, য (ya) −24 → 60%, স (sa) −24 → 66%, অ (a) −16 → 78%, শ (śa) −15 → 80%
- MAE probe, tested on AIBangla: mean drop 15.7 pts; worst শ (śa) −38 → 49%, অ (a) −31 → 59%, ঁ (m̐ (candrabindu)) −28 → 66%, য় (ẏa) −28 → 49%, ভ (bha) −27 → 54%
- SigLIP probe, tested on BanglaLekha: mean drop 5.0 pts; worst ব (ba) −14 → 81%, য (ya) −13 → 72%, ঊ (ū) −12 → 79%, প (pa) −10 → 80%, ম (ma) −10 → 68%
- SigLIP probe, tested on Ekush: mean drop 5.3 pts; worst ড (ḍa) −16 → 76%, ম (ma) −14 → 74%, ঘ (gha) −14 → 75%, ব (ba) −14 → 84%, অ (a) −12 → 81%
- SigLIP probe, tested on AIBangla: mean drop 12.0 pts; worst ই (i) −25 → 59%, খ (kha) −23 → 51%, ঢ় (ṛha) −22 → 50%, ন (na) −22 → 57%, শ (śa) −21 → 61%
- CNN (scratch), tested on BanglaLekha: mean drop 2.6 pts; worst য (ya) −12 → 77%, ম (ma) −6 → 84%, স (sa) −6 → 89%, প (pa) −5 → 90%, ষ (ṣa) −5 → 91%
- CNN (scratch), tested on Ekush: mean drop 2.5 pts; worst য (ya) −11 → 79%, ভ (bha) −8 → 88%, ঁ (m̐ (candrabindu)) −6 → 93%, ড (ḍa) −5 → 92%, ঢ (ḍha) −5 → 92%
- CNN (scratch), tested on AIBangla: mean drop 12.2 pts; worst য় (ẏa) −25 → 56%, ঢ় (ṛha) −23 → 54%, ড় (ṛa) −23 → 58%, ম (ma) −21 → 67%, শ (śa) −20 → 72%
