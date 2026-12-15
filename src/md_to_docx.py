"""Konversi draft.md ke Word (.docx) sesuai format template PRA IAI Jabar.

Format: TNR 12 untuk judul/label penulis, TNR 12 bold untuk heading, TNR 11
untuk isi, abstrak miring dua bahasa (Indonesia lalu Inggris), tabel TNR 10.
Markdown yang didukung: heading #/##/###, paragraf, tabel pipa, **bold**, *italic*.
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

SRC = Path(sys.argv[1])
DST = Path(sys.argv[2])

FONT = "Times New Roman"


def set_run(run, size, bold=False, italic=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def add_inline(par, text, size, italic_all=False):
    """Parse **bold** dan *italic* sederhana."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            set_run(par.add_run(part[2:-2]), size, bold=True, italic=italic_all)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            set_run(par.add_run(part[1:-1]), size, italic=True)
        else:
            set_run(par.add_run(part), size, italic=italic_all)


def add_paragraph(doc, text, size, bold=False, italic=False, align=None, space_after=4):
    par = doc.add_paragraph()
    par.paragraph_format.space_after = Pt(space_after)
    par.paragraph_format.line_spacing = 1.5
    if align is not None:
        par.alignment = align
    if bold or italic:
        set_run(par.add_run(text), size, bold=bold, italic=italic)
    else:
        add_inline(par, text, size, italic_all=italic)
    return par


def add_table(doc, rows, size=10):
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for i, cell in enumerate(header):
        p = table.rows[0].cells[i].paragraphs[0]
        add_inline(p, cell, size, )
        for r in p.runs:
            r.bold = True
    for row in body:
        cells = table.add_row().cells
        for i, cell in enumerate(row[:len(header)]):
            add_inline(cells[i].paragraphs[0], cell, size)
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.space_after = Pt(0)


def main():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = FONT
    style.font.size = Pt(11)

    i = 0
    in_abstract_id = False
    in_abstract_en = False
    while i < len(lines):
        line = lines[i].rstrip()

        # tabel
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    block.append(cells)
                i += 1
            if block:
                add_table(doc, block)
            continue

        # gambar: ![alt](path) -> sisipkan
        m_img = re.match(r"^!\[[^\]]*\]\(([^)]+)\)\s*$", line)
        if m_img:
            rel = m_img.group(1)
            path = Path(rel) if rel.startswith("/") else (SRC.parent / rel).resolve()
            if path.exists():
                par = doc.add_paragraph()
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.paragraph_format.space_after = Pt(2)
                par.add_run().add_picture(str(path), width=Inches(6.0))
            i += 1
            continue

        if line.startswith("# "):
            add_paragraph(doc, line[2:].strip(), 12, bold=True,
                          align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
        elif line.startswith("## ") or line.startswith("### "):
            text = line.lstrip("#").strip()
            if text.lower().startswith("abstrak"):
                in_abstract_id, in_abstract_en = True, False
            elif text.lower().startswith("abstract"):
                in_abstract_id, in_abstract_en = False, True
            else:
                # heading selain abstrak: keluar dari mode abstrak
                in_abstract_id = in_abstract_en = False
            add_paragraph(doc, text, 12, bold=True, space_after=4)
        elif line.startswith("**Kata kunci:") or line.startswith("**Keywords:"):
            add_paragraph(doc, line, 11, space_after=8)
        elif line.startswith("**Gambar") or line.startswith("**Tabel"):
            add_paragraph(doc, line, 10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
        elif line.startswith("**") and line.endswith("**") and ":" in line:
            add_paragraph(doc, line.strip("*"), 11, space_after=3)
        elif line.startswith("[") and line.endswith("]"):
            add_paragraph(doc, line, 12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1)
        elif line.strip() == "---":
            pass
        elif line.strip() == "":
            pass
        else:
            add_paragraph(doc, line, 11, italic=False,
                          align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        i += 1

    DST.parent.mkdir(parents=True, exist_ok=True)
    doc.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    main()
