"""The 50 basic Bangla characters, in label order 0..49.

Order = BanglaLekha / AIBangla folders 1..50 = Ekush classes 10..59 (verified visually:
notes/figures/label_alignment_01-25.png, _26-50.png): 11 vowels, then 39 consonants.
ROMAN: ISO 15919-style transliteration, for English text and tables.
"""
from __future__ import annotations

from pathlib import Path

CHARS = list("অআইঈউঊঋএঐওঔ"
             "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ") + ["ড়", "ঢ়", "য়", "ৎ", "ং", "ঃ", "ঁ"]
ROMAN = ["a", "ā", "i", "ī", "u", "ū", "r̥", "e", "ai", "o", "au",
         "ka", "kha", "ga", "gha", "ṅa", "ca", "cha", "ja", "jha", "ña",
         "ṭa", "ṭha", "ḍa", "ḍha", "ṇa", "ta", "tha", "da", "dha", "na",
         "pa", "pha", "ba", "bha", "ma", "ya", "ra", "la", "śa", "ṣa", "sa", "ha",
         "ṛa", "ṛha", "ẏa", "t (khanda ta)", "ṁ (anusvara)", "ḥ (visarga)", "m̐ (candrabindu)"]
assert len(CHARS) == len(ROMAN) == 50, (len(CHARS), len(ROMAN))

FONT = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "NotoSansBengali.ttf"


def label(i: int) -> str:
    """'ড (ḍa)'"""
    return f"{CHARS[i]} ({ROMAN[i]})"


def bangla_font():
    """matplotlib FontProperties for Bangla glyphs (Noto Sans Bengali, SIL OFL; assets/fonts)."""
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(FONT))
    return font_manager.FontProperties(fname=str(FONT))
