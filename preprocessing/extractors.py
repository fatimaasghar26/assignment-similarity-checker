"""Extract plain text from uploaded TXT, DOCX and PDF files.

python-docx and pypdf only read the file formats here. All similarity logic
is written by hand in algorithms/. (pypdf is the maintained continuation of
PyPDF2, with the same PdfReader API.)
"""

from __future__ import annotations

import io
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


def extract_docx(data: bytes) -> str:
    """Join the text of all paragraphs, then all table cells, with newlines.

    Table text is included because students often put answers in tables.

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

    parts = [paragraph.text for paragraph in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            # python-docx returns a merged cell once for every grid column it
            # spans; without this check its text would be counted 2-3 times
            # and inflate the similarity of any two files sharing that table.
            # The list keeps the XML elements alive, so lxml hands back the
            # same proxy object for a merged cell and `is` recognises it.
            seen: list[Any] = []
            for cell in row.cells:
                if any(cell._tc is element for element in seen):
                    continue
                seen.append(cell._tc)
                parts.append(cell.text)
    return "\n".join(parts)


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
    return "\n".join(pages)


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
