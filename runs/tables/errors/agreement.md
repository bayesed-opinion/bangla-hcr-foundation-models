Do different systems, and different datasets, fail in the same places?

Per-class error rates: Spearman correlation between systems (same dataset). Top-10 confused pairs: overlap (|A∩B| of 10).

- **BanglaLekha** (8 systems): per-class error rho median 0.89 (range 0.78–0.94); top-10 overlap median 8 (range 5–9); pairs in every system's top 10: খ–থ, চ–ঢ, ড–ভ, ণ–ন, ম–স
- **Ekush** (8 systems): per-class error rho median 0.89 (range 0.80–0.93); top-10 overlap median 8 (range 6–10); pairs in every system's top 10: উ–ঊ, ঘ–য, ড–ভ, ণ–ন, ম–স, য–ষ
- **AIBangla** (8 systems): per-class error rho median 0.88 (range 0.80–0.93); top-10 overlap median 8 (range 5–10); pairs in every system's top 10: ড–ড়, ঢ–ঢ়, ব–র, য–য়

Same system, different datasets (per-class error rho; top-10 overlap):

- MAE probe: BanglaLekha–Ekush rho 0.77, overlap 6; BanglaLekha–AIBangla rho 0.61, overlap 5; Ekush–AIBangla rho 0.48, overlap 5
- SigLIP probe: BanglaLekha–Ekush rho 0.82, overlap 7; BanglaLekha–AIBangla rho 0.58, overlap 5; Ekush–AIBangla rho 0.52, overlap 6
- CNN (scratch): BanglaLekha–Ekush rho 0.76, overlap 7; BanglaLekha–AIBangla rho 0.55, overlap 5; Ekush–AIBangla rho 0.40, overlap 5

Hardest classes (mean accuracy over all systems and datasets): য (ya) 78.0%, স (sa) 80.3%, খ (kha) 80.8%, ম (ma) 80.9%, ভ (bha) 82.1%, ঘ (gha) 84.5%, ন (na) 85.8%, য় (ẏa) 85.8%
Easiest: ঞ (ña) 95.4%, ং (ṁ (anusvara)) 95.6%, ঃ (ḥ (visarga)) 96.8%, ঁ (m̐ (candrabindu)) 96.9%, ৎ (t (khanda ta)) 97.0%
