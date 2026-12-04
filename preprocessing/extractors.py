"""Extract plain text from uploaded TXT, DOCX and PDF files.

python-docx and pypdf only read the file formats here. All similarity logic
is written by hand in algorithms/. (pypdf is the maintained continuation of
PyPDF2, with the same PdfReader API.)
"""

from __future__ import annotations

import io
import re
from typing import Any

SUPPORTED_EXTENSIONS = ("txt", "docx", "pdf")


class ExtractionError(ValueError):
    """Raised when a file cannot be read (corrupt, encrypted or unsupported).

    Subclasses ValueError so the API can turn it into a 400 response.
    """


def get_extension(filename: str) -> str:
    """Return the lower-case extension without the dot ("Report.PDF" -> "pdf").

    Returns "" when the name has no extension.

    Time:  O(len(filename)).
    Space: O(len(filename)).
    """
    dot = filename.rfind(".")
    if dot == -1 or dot == len(filename) - 1:
        return ""
    return filename[dot + 1:].lower()


def extract_txt(data: bytes) -> str:
    """Decode a text file as UTF-8, falling back to Latin-1 on decode errors.

    "utf-8-sig" also removes the byte-order mark Notepad adds. Latin-1 maps
    every byte to a character, so the fallback never fails.

    Args:
        data: Raw file bytes.

    Returns:
        The decoded text.

    Time:  O(B), B = number of bytes.
    Space: O(B).
    """
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _paragraph_texts(root: Any) -> list[str]:
    """Text of every paragraph under an XML element, in document order.

    Reads the XML directly rather than python-docx's paragraphs/tables lists,
    so that text inside tables stays where it appears (not moved to the end),
    text boxes are included, and a merged table cell, which exists once in
    the XML, is read once. A paragraph inside a text box is also inside an
    outer paragraph; each run of text is given to its NEAREST paragraph, so
    nothing is read twice.

    Time:  O(B).
    """
    from docx.oxml.ns import qn

    p_tag, t_tag, tab_tag, br_tag = qn("w:p"), qn("w:t"), qn("w:tab"), qn("w:br")
    texts: dict[int, list[str]] = {}
    order: list[Any] = []                          # keeps the elements alive
    for node in root.iter(t_tag, tab_tag, br_tag):
        para = node.getparent()
        while para is not None and para.tag != p_tag:
            para = para.getparent()
        if para is None:
            continue
        key = id(para)
        if key not in texts:
            texts[key] = []
            order.append(para)
        if node.tag == t_tag:
            texts[key].append(node.text or "")
        else:
            texts[key].append("\t" if node.tag == tab_tag else "\n")
    return ["".join(texts[id(p)]) for p in order]


def extract_docx(data: bytes) -> str:
    """All text of a .docx: headers, body (with tables and text boxes in
    place), footers.

    Headers and footers are included because a PDF exported from the same
    file contains them too; leaving them out made the same submission score
    differently as DOCX and as PDF. Text repeated in every student's header
    (course name, "Assignment 1") is removed later as shared text.

    Args:
        data: Raw file bytes.

    Returns:
        The document text.

    Raises:
        ExtractionError: If the bytes are not a valid .docx file.

    Time:  O(B).
    Space: O(B).
    """
    from docx import Document as DocxDocument  # imported here: only needed for .docx

    try:
        doc = DocxDocument(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several unrelated types
        raise ExtractionError(f"Not a valid .docx file: {exc}") from exc

    headers: list[str] = []
    footers: list[str] = []
    for section in doc.sections:
        for part, out in ((section.header, headers), (section.first_page_header, headers),
                          (section.footer, footers), (section.first_page_footer, footers)):
            if part.is_linked_to_previous:
                continue
            for text in _paragraph_texts(part._element):
                if text.strip() and text not in out:
                    out.append(text)
    body = _paragraph_texts(doc.element.body)
    return "\n".join(headers + body + footers)


def extract_pdf(data: bytes) -> str:
    """Join the extracted text of every page of a PDF with newlines.

    Scanned PDFs without a text layer return an empty string (no OCR).
    PDFs encrypted with an empty user password (common for "protected"
    exports) are opened; any other encrypted PDF is rejected.

    Args:
        data: Raw file bytes.

    Returns:
        The document text.

    Raises:
        ExtractionError: If the file is corrupt or password-protected.

    Time:  O(B).
    Space: O(B).
    """
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractionError("PDF is password-protected")
        pages = [page.extract_text() or "" for page in reader.pages]
    except ExtractionError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as exc:
        raise ExtractionError(f"Not a valid PDF file: {exc}") from exc
    return clean_pdf_text("\n".join(pages))


# A word split across lines by hyphenation: "algo-\nrithm". Only joined when
# the next line continues in lower case, so "Merge-\nSort" style names and
# list dashes are left alone.
_HYPHEN_BREAK = re.compile(r"(\w)-[ \t]*\r?\n[ \t]*(?=[a-z])")
# A line that is only a page number: "3", "Page 3", "Page 3 of 10", "3/10", "- 3 -".
_PAGE_NUMBER_LINE = re.compile(r"(?im)^[ \t\-–]*(page[ \t]*)?\d{1,4}([ \t]*(of|/)[ \t]*\d{1,4})?[ \t\-–]*$")


def clean_pdf_text(text: str) -> str:
    """Undo two PDF layout artifacts before comparison.

    - Hyphenation: Word's automatic hyphenation splits words at line ends.
      Extracted as "algo-\\nrithms", that became two meaningless words, so a
      PDF matched its own DOCX worse than it should. Rejoined here.
      (A real compound split at a line end, "object-\\noriented", is joined
      too; it then counts as one word, a small and rare loss.)
    - Page-number lines ("3", "Page 3 of 10") are removed.

    Time:  O(L).
    """
    text = _HYPHEN_BREAK.sub(r"\1", text)
    return _PAGE_NUMBER_LINE.sub("", text)


def extract_text(filename: str, data: bytes) -> str:
    """Pick the extractor from the file extension and return the text.

    Args:
        filename: Original file name.
        data: Raw file bytes.

    Returns:
        The extracted text.

    Raises:
        ExtractionError: If the extension is not txt, docx or pdf, or the
            file cannot be read.

    Time:  O(B).
    Space: O(B).
    """
    extension = get_extension(filename)
    if extension == "txt":
        return extract_txt(data)
    if extension == "docx":
        return extract_docx(data)
    if extension == "pdf":
        return extract_pdf(data)
    raise ExtractionError(
        f"Unsupported file type '.{extension}' for {filename!r}; "
        f"expected one of {', '.join(SUPPORTED_EXTENSIONS)}"
    )
