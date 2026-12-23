Do different systems, and different datasets, fail in the same places?

Per-class error rates: Spearman correlation between systems (same dataset). Top-10 confused pairs: overlap (|A∩B| of 10).

- **BanglaLekha** (8 systems): per-class error rho median 0.88 (range 0.80–0.94); top-10 overlap median 8 (range 7–9); pairs in every system's top 10: উ–ঊ, খ–থ, চ–ঢ, ড–ভ, ণ–ন, ম–স
- **Ekush** (8 systems): per-class error rho median 0.89 (range 0.79–0.93); top-10 overlap median 8 (range 6–10); pairs in every system's top 10: উ–ঊ, ঘ–য, ড–ভ, ণ–ন, ম–স, য–ষ
- **AIBangla** (8 systems): per-class error rho median 0.85 (range 0.69–0.90); top-10 overlap median 7 (range 5–8); pairs in every system's top 10: খ–থ, ড–ভ, ণ–ন

Same system, different datasets (per-class error rho; top-10 overlap):

- MAE probe: BanglaLekha–Ekush rho 0.77, overlap 6; BanglaLekha–AIBangla rho 0.64, overlap 6; Ekush–AIBangla rho 0.60, overlap 6
- SigLIP probe: BanglaLekha–Ekush rho 0.82, overlap 7; BanglaLekha–AIBangla rho 0.63, overlap 6; Ekush–AIBangla rho 0.60, overlap 7
- CNN (scratch): BanglaLekha–Ekush rho 0.77, overlap 8; BanglaLekha–AIBangla rho 0.55, overlap 6; Ekush–AIBangla rho 0.45, overlap 6

Hardest classes (mean accuracy over all systems and datasets): য (ya) 79.3%, স (sa) 80.3%, খ (kha) 80.3%, ম (ma) 81.4%, ভ (bha) 82.8%, ঘ (gha) 84.4%, ন (na) 85.8%, উ (u) 86.7%
Easiest: ঞ (ña) 95.4%, ং (ṁ (anusvara)) 95.7%, ঁ (m̐ (candrabindu)) 96.8%, ৎ (t (khanda ta)) 96.9%, ঃ (ḥ (visarga)) 97.0%
