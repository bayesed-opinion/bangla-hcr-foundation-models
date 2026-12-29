"""Build the submission files from paper/draft.md and paper/works_cited.md.

  python scripts/build_docx.py
  -> paper/submission/Bangla_Handwriting_Foundation_Models_Paper.docx   THE FILE TO SUBMIT: author page, then the manuscript
     paper/submission/if_asked_separately/manuscript_anonymous.docx + author_details.docx
                                                     (two-file version, only if the journal asks for it)

MLA 8 layout: Times New Roman 12 pt, double-spaced, 1-inch margins, page number top right,
first-line indents, Works Cited on a new page with hanging indents. Bangla characters use a
complex-script font (Nirmala UI, falling back to any installed Bengali font in Word).
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = PAPER / "submission"
FIG1 = ROOT / "runs" / "v5" / "figures" / "label_efficiency_main.png"
AUTHOR = {"name": "Antareep Ghosh", "affiliation": "Independent Researcher", "email": "antareep576@gmail.com"}
BANGLA_FONT = "Nirmala UI"


def set_fonts(doc: Document) -> None:
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(12)
    rpr = st.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        fonts.set(qn(k), "Times New Roman")
    fonts.set(qn("w:cs"), BANGLA_FONT)
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE
    pf.space_after = Pt(0)
    pf.space_before = Pt(0)


def page_number_header(section) -> None:
    p = section.header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def add_inline(p, text: str) -> None:
    """**bold**, *italic*, `code` (as plain); everything else plain."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("*"):
            p.add_run(part[1:-1]).italic = True
        elif part.startswith("`"):
            p.add_run(part[1:-1])
        else:
            p.add_run(part)


def body_para(doc, text: str, indent: bool = True, align=None):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.5)
    if align is not None:
        p.alignment = align
    add_inline(p, text)
    return p


def add_table(doc, rows: list[list[str]]) -> None:
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            par = c.paragraphs[0]
            par.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            run = par.add_run(cell.strip())
            run.font.size = Pt(9.5)
            run.bold = i == 0
            if j > 1 or (j > 0 and i > 0 and cell.strip().replace(".", "").replace(",", "").isdigit()):
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()


def anonymise(text: str) -> str:
    return text.replace("Code, splits and results are released.", "Code, splits and results will be released on publication.") \
               .replace("Code, splits and all results are released.", "Code, splits and all results will be released on publication.")


def add_author_block(doc, n_words: int) -> None:
    title = "Do Vision Foundation Models Read Bangla Handwriting? Frozen Features, Fine-Tuning and Generalisation Across Datasets"
    body_para(doc, "Author Details", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER).runs[0].bold = True
    for label, value in (("Title of the paper", title), ("Author", AUTHOR["name"]),
                         ("Affiliation", AUTHOR["affiliation"]), ("Email", AUTHOR["email"]),
                         ("Corresponding author", AUTHOR["name"]),
                         ("Word count (abstract to conclusion, excluding tables and Works Cited)", f"{n_words:,}")):
        p = doc.add_paragraph()
        p.add_run(f"{label}: ").bold = True
        p.add_run(value)


def manuscript(author_page_first: int | None = None) -> Path:
    src = (PAPER / "draft.md").read_text(encoding="utf-8")
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)
    src = anonymise(src[:src.index("## Works Cited")])
    doc = Document()
    set_fonts(doc)
    sec = doc.sections[0]
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))
    page_number_header(sec)
    if author_page_first is not None:
        add_author_block(doc, author_page_first)
        doc.add_page_break()
    lines = src.strip().split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln:
            i += 1
            continue
        if ln.startswith("# "):
            body_para(doc, ln[2:], indent=False, align=WD_ALIGN_PARAGRAPH.CENTER).runs[0].bold = True
        elif ln.startswith("## "):
            p = doc.add_paragraph()
            p.add_run(ln[3:]).bold = True
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-| ]+\|$", lines[i]):
                    rows.append(lines[i].strip("|").split("|"))
                i += 1
            add_table(doc, rows)
            continue
        elif ln.startswith("*Figure 1."):
            doc.add_picture(str(FIG1), width=Inches(6.5))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = re.sub(r"\s*\(runs/.*?\)\s*$", "", ln)
            body_para(doc, cap, indent=False)
        elif ln.startswith("*Table"):
            body_para(doc, ln, indent=False)
        elif re.match(r"^\d+\. ", ln):
            p = body_para(doc, ln, indent=False)
            p.paragraph_format.left_indent = Inches(0.5)
        else:
            body_para(doc, ln)
        i += 1
    # Works Cited, new page, hanging indent, alphabetical
    doc.add_page_break()
    body_para(doc, "Works Cited", indent=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    wc = (PAPER / "works_cited.md").read_text(encoding="utf-8")
    entries = []
    for ln in wc.split("\n"):
        if re.match(r"^[A-Z][\w'.-]+(?: [\w'.-]+)*, [A-Z]", ln) and '"' in ln and "Status:" not in ln:
            ln = re.sub(r"\s*[✔⚠].*$", "", ln).rstrip()
            ln = re.sub(r"\s*arXiv:(\d{4}\.\d{4,5})\.\s*$", r" arXiv:\1.", ln)
            entries.append(ln)
    assert len(entries) == 19, f"expected 19 Works Cited entries, found {len(entries)}"
    for e in sorted(entries, key=lambda x: x.lower()):
        p = body_para(doc, e, indent=False)
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.5)
    cp = doc.core_properties
    cp.author = "" if author_page_first is None else AUTHOR["name"]
    cp.last_modified_by = ""
    cp.title = "Do Vision Foundation Models Read Bangla Handwriting?"
    cp.comments = ""
    OUT.mkdir(parents=True, exist_ok=True)
    out = (OUT / "if_asked_separately" / "Bangla_Handwriting_Foundation_Models_Manuscript_Anonymous.docx") if author_page_first is None \
        else OUT / "Bangla_Handwriting_Foundation_Models_Paper.docx"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


def word_count() -> int:
    src = (PAPER / "draft.md").read_text(encoding="utf-8")
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)
    body = src[src.index("## Abstract"):src.index("## Works Cited")]
    body = re.sub(r"^\|.*\|$", "", body, flags=re.M)
    return len(re.findall(r"[\w'’.-]+", body))


def author_page(n_words: int) -> Path:
    doc = Document()
    set_fonts(doc)
    add_author_block(doc, n_words)
    cp = doc.core_properties
    cp.author = AUTHOR["name"]
    cp.title = "Author details"
    out = OUT / "if_asked_separately" / "Bangla_Handwriting_Foundation_Models_Author_Details.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    n = word_count()
    print("wrote", manuscript())
    print("wrote", author_page(n))
    print("wrote", manuscript(author_page_first=n))
    print("words:", n)
