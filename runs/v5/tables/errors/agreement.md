Do different systems, and different datasets, fail in the same places?

Per-class error rates: Spearman correlation between systems (same dataset). Top-10 confused pairs: overlap (|A∩B| of 10).

- **BanglaLekha** (21 systems): per-class error rho median 0.90 (range 0.79–0.98); top-10 overlap median 9 (range 6–10); pairs in every system's top 10: খ–থ, চ–ঢ, ড–ভ, ণ–ন, ম–স
- **Ekush** (21 systems): per-class error rho median 0.90 (range 0.74–0.98); top-10 overlap median 8 (range 6–10); pairs in every system's top 10: উ–ঊ, ঘ–য, ড–ভ, ণ–ন, ম–স, য–ষ
- **AIBangla** (21 systems): per-class error rho median 0.85 (range 0.61–0.96); top-10 overlap median 7 (range 4–10); pairs in every system's top 10: খ–থ, ড–ভ, ণ–ন

Same system, different datasets (per-class error rho; top-10 overlap):

- MAE probe: BanglaLekha–Ekush rho 0.77, overlap 6; BanglaLekha–AIBangla rho 0.64, overlap 6; Ekush–AIBangla rho 0.60, overlap 6
- SigLIP probe: BanglaLekha–Ekush rho 0.82, overlap 7; BanglaLekha–AIBangla rho 0.63, overlap 6; Ekush–AIBangla rho 0.60, overlap 7
- CNN (scratch): BanglaLekha–Ekush rho 0.77, overlap 8; BanglaLekha–AIBangla rho 0.55, overlap 6; Ekush–AIBangla rho 0.45, overlap 6
- ViT-B (IN-21k) full FT: BanglaLekha–Ekush rho 0.74, overlap 7; BanglaLekha–AIBangla rho 0.64, overlap 7; Ekush–AIBangla rho 0.55, overlap 7
- DINOv2-B LoRA: BanglaLekha–Ekush rho 0.72, overlap 6; BanglaLekha–AIBangla rho 0.52, overlap 6; Ekush–AIBangla rho 0.50, overlap 5

Hardest classes (mean accuracy over all systems and datasets): য (ya) 85.1%, খ (kha) 87.2%, ভ (bha) 88.1%, ম (ma) 88.2%, স (sa) 88.4%, ন (na) 89.8%, ঘ (gha) 90.2%, থ (tha) 90.8%
Easiest: ং (ṁ (anusvara)) 97.3%, ঃ (ḥ (visarga)) 97.6%, ঞ (ña) 97.7%, ঁ (m̐ (candrabindu)) 98.0%, ৎ (t (khanda ta)) 98.2%
