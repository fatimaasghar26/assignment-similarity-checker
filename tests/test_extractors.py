"""Tests for preprocessing/extractors.py.

Test files are built in memory, so no binary fixtures are stored in the repo.
"""

import io

import pytest
from docx import Document as DocxDocument
from pypdf import PdfReader, PdfWriter

from preprocessing.extractors import (
    ExtractionError,
    extract_docx,
    extract_pdf,
    extract_text,
    extract_txt,
    get_extension,
)


def make_docx(paragraphs, table_rows=()):
    """Build a .docx in memory with the given paragraphs and one table."""
    doc = DocxDocument()
    for text in paragraphs:
        doc.add_paragraph(text)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r, row in enumerate(table_rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def make_pdf(lines):
    """Build a minimal one-page PDF whose text layer contains the given lines."""
    def escape(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    content = ("BT /F1 12 Tf 72 720 Td 14 TL "
               + " ".join(f"({escape(line)}) Tj T*" for line in lines)
               + " ET").encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n"
        + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    positions = []
    for number, body in enumerate(objects, start=1):
        positions.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for pos in positions:
        out += f"{pos:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n").encode()
    return bytes(out)


def encrypt_pdf(data, user_password):
    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(data)).pages:
        writer.add_page(page)
    writer.encrypt(user_password=user_password, owner_password="owner",
                   algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


# ---- get_extension ------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    ("report.txt", "txt"),
    ("Report.PDF", "pdf"),
    ("my.final.v2.docx", "docx"),
    ("README", ""),
    ("trailingdot.", ""),
])
def test_get_extension(name, expected):
    assert get_extension(name) == expected


# ---- TXT ----------------------------------------------------------------

def test_txt_utf8():
    assert extract_txt("Naïve café — done".encode("utf-8")) == "Naïve café — done"


def test_txt_strips_utf8_bom():
    assert extract_txt(b"\xef\xbb\xbfHello") == "Hello"


def test_txt_falls_back_to_latin1():
    # 0xE9 alone is invalid UTF-8 but is "é" in Latin-1.
    assert extract_txt(b"caf\xe9") == "café"


# ---- DOCX ---------------------------------------------------------------

def test_docx_paragraphs_and_tables():
    data = make_docx(["First paragraph.", "Second paragraph."],
                     table_rows=[("Cell A", "Cell B")])
    text = extract_docx(data)
    for expected in ["First paragraph.", "Second paragraph.", "Cell A", "Cell B"]:
        assert expected in text
    assert text.index("First") < text.index("Second")


def test_docx_corrupt_file_raises():
    with pytest.raises(ExtractionError):
        extract_docx(b"this is not a zip file")


def test_docx_merged_cell_text_appears_once():
    """python-docx returns a merged cell once per spanned column; it used to be
    extracted three times, inflating similarity between files with that table."""
    doc = DocxDocument()
    table = doc.add_table(rows=2, cols=3)
    table.cell(0, 0).merge(table.cell(0, 2)).text = "merged heading"
    table.cell(1, 0).text = "left"
    table.cell(1, 1).text = "middle"
    table.cell(1, 2).text = "right"
    buffer = io.BytesIO()
    doc.save(buffer)
    text = extract_docx(buffer.getvalue())
    assert text.count("merged heading") == 1
    assert all(word in text for word in ("left", "middle", "right"))


def test_docx_table_text_stays_in_document_order():
    doc = DocxDocument()
    doc.add_paragraph("Before the table.")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Inside the table."
    doc.add_paragraph("After the table.")
    buffer = io.BytesIO()
    doc.save(buffer)
    text = extract_docx(buffer.getvalue())
    assert text.index("Before") < text.index("Inside") < text.index("After")


def test_docx_headers_and_footers_are_extracted():
    """A PDF export of the same file contains them, so DOCX must too."""
    doc = DocxDocument()
    doc.sections[0].header.paragraphs[0].text = "Name: Ali  Reg: FA24-BCS-001"
    doc.sections[0].footer.paragraphs[0].text = "Design and Analysis of Algorithms"
    doc.add_paragraph("Body text.")
    buffer = io.BytesIO()
    doc.save(buffer)
    text = extract_docx(buffer.getvalue())
    assert text.index("Name: Ali") < text.index("Body text.") < text.index("Design and Analysis")
    assert text.count("Body text.") == 1


# ---- PDF text clean-up --------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("an algo-\nrithm that sorts", "an algorithm that sorts"),
    ("pro-  \n  gramming", "programming"),
    ("Merge-\nSort stays", "Merge-\nSort stays"),        # capital: a name, not a break
    ("text\n3\nmore", "text\n\nmore"),                    # page-number line removed
    ("text\nPage 2 of 10\nmore", "text\n\nmore"),
    ("O(n log n) in 2024 we", "O(n log n) in 2024 we"),   # numbers inside text kept
])
def test_clean_pdf_text(raw, expected):
    from preprocessing.extractors import clean_pdf_text
    assert clean_pdf_text(raw) == expected


# ---- PDF ----------------------------------------------------------------

def test_pdf_text_layer():
    text = extract_pdf(make_pdf(["Rabin Karp uses hashing", "LCS uses DP"]))
    assert "Rabin Karp uses hashing" in text
    assert "LCS uses DP" in text


def test_pdf_corrupt_file_raises():
    with pytest.raises(ExtractionError):
        extract_pdf(b"%PDF-1.4 garbage with no objects")


def test_pdf_with_empty_password_is_read():
    data = encrypt_pdf(make_pdf(["open me"]), user_password="")
    assert "open me" in extract_pdf(data)


def test_pdf_with_password_raises():
    data = encrypt_pdf(make_pdf(["secret text"]), user_password="secret")
    with pytest.raises(ExtractionError, match="password"):
        extract_pdf(data)


# ---- extract_text dispatch ----------------------------------------------

def test_extract_text_dispatches_by_extension():
    assert extract_text("a.TXT", b"plain text") == "plain text"
    assert "Doc body" in extract_text("b.docx", make_docx(["Doc body"]))
    assert "Pdf body" in extract_text("c.pdf", make_pdf(["Pdf body"]))


@pytest.mark.parametrize("name", ["notes.rtf", "image.png", "noextension"])
def test_extract_text_rejects_unsupported_types(name):
    with pytest.raises(ExtractionError, match="Unsupported"):
        extract_text(name, b"data")


def test_extraction_error_is_a_value_error():
    assert issubclass(ExtractionError, ValueError)
