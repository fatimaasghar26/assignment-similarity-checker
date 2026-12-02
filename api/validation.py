"""Validate uploads and parse settings from the request form.

Problems with individual files are collected and reported together, so the
teacher can fix every bad file in one go instead of one per attempt.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import config
from api.errors import ApiError
from models import AnalysisSettings, Document
from pipeline import prepare_document, validate_settings
from preprocessing.extractors import ExtractionError, extract_text, get_extension
from ranking.scoring import normalize_weights

MAX_FILENAME_LENGTH = 200


def allowed_file(filename: str) -> bool:
    """True if the extension is in config.ALLOWED_EXTENSIONS.

    Time:  O(len(filename)).
    """
    return get_extension(filename) in config.ALLOWED_EXTENSIONS


def clean_filename(filename: str | None) -> str:
    """Keep only the last path part of the name the browser sent.

    Files are processed in memory and never saved under this name, so this is
    only for display.
    """
    name = (filename or "").replace("\\", "/").split("/")[-1].strip()
    return name[:MAX_FILENAME_LENGTH] or "unnamed"


# ---- settings ------------------------------------------------------------

def _read(form: Mapping[str, str], *names: str) -> str | None:
    """First non-empty value among the given field names (aliases)."""
    for name in names:
        value = form.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return None


def _int(form: Mapping[str, str], default: int | None, *names: str) -> int | None:
    raw = _read(form, *names)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"'{names[0]}' must be a whole number, got {raw!r}") from None


def _float(form: Mapping[str, str], default: float, *names: str) -> float:
    raw = _read(form, *names)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"'{names[0]}' must be a number, got {raw!r}") from None
    # float() also accepts "inf", "nan" and "1e309" (= inf). They would turn
    # every score into NaN, which is not valid JSON, so they are refused here.
    if not math.isfinite(value):
        raise ValueError(f"'{names[0]}' must be a finite number, got {raw!r}")
    return value


def _bool(form: Mapping[str, str], default: bool, name: str) -> bool:
    raw = _read(form, name)
    if raw is None:
        return default
    if raw.lower() in ("1", "true", "yes", "on"):
        return True
    if raw.lower() in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"'{name}' must be true or false, got {raw!r}")


def parse_settings(form: Mapping[str, str]) -> AnalysisSettings:
    """Build AnalysisSettings from form fields; missing fields use defaults.

    Fields (all optional):
        ngram_size, phrase_length                     whole numbers >= 1
        filter_threshold (alias: threshold)           0..1, Jaccard filter cut-off
        suspicious_threshold                          0..1, flag pairs at/above
        w_lcs, w_rabin_karp, w_jaccard                weights >= 0, rescaled to sum to 1
        top_k (alias: top)                            return only the best pairs (>= 1)
        ranking_method                                "merge" or "heap"
        remove_stopwords                              true / false

    Raises:
        ApiError(400): With a message naming the invalid field.

    Time:  O(1).
    """
    defaults = AnalysisSettings()
    try:
        weights = {
            "lcs": _float(form, defaults.weights["lcs"], "w_lcs"),
            "rabin_karp": _float(form, defaults.weights["rabin_karp"], "w_rabin_karp"),
            "jaccard": _float(form, defaults.weights["jaccard"], "w_jaccard"),
        }
        settings = AnalysisSettings(
            ngram_size=_int(form, defaults.ngram_size, "ngram_size"),
            phrase_length=_int(form, defaults.phrase_length, "phrase_length"),
            filter_threshold=_float(form, defaults.filter_threshold,
                                    "filter_threshold", "threshold"),
            suspicious_threshold=_float(form, defaults.suspicious_threshold,
                                        "suspicious_threshold"),
            weights=normalize_weights(weights),
            ranking_method=_read(form, "ranking_method") or defaults.ranking_method,
            remove_stopwords=_bool(form, defaults.remove_stopwords, "remove_stopwords"),
            top=_int(form, None, "top_k", "top"),
        )
        if settings.ngram_size > 10 or settings.phrase_length > 20:
            raise ValueError("ngram_size must be at most 10 and phrase_length at most 20")
        return validate_settings(settings)
    except ValueError as err:
        raise ApiError(400, f"Invalid setting: {err}") from None


# ---- uploads -------------------------------------------------------------

def load_uploads(files: list[Any], settings: AnalysisSettings,
                 min_documents: int, max_documents: int) -> list[Document]:
    """Check, extract and prepare every uploaded file.

    Args:
        files: werkzeug FileStorage objects from request.files.getlist("files").
        settings: Parsed settings (used for preprocessing).
        min_documents, max_documents: Allowed batch size.

    Returns:
        Prepared documents, doc_id = upload position.

    Raises:
        ApiError(400): Too few or too many files, or one or more bad files.
            details lists every bad file with its problem:
            unsupported type, empty file, unreadable file, or no words left
            after preprocessing (e.g. a scanned PDF without a text layer).

    Time:  O(total upload size).
    """
    files = [f for f in files if f is not None and (f.filename or "") != ""]
    if len(files) < min_documents:
        raise ApiError(400, f"Upload at least {min_documents} files to compare "
                            f"(received {len(files)}).")
    if len(files) > max_documents:
        raise ApiError(400, f"Too many files: {len(files)} (the limit is {max_documents}).")

    problems: list[dict[str, str]] = []
    documents: list[Document] = []
    for storage in files:
        name = clean_filename(storage.filename)
        if not allowed_file(name):
            problems.append({"file": name, "error": "Unsupported file type; use "
                             + ", ".join(sorted(config.ALLOWED_EXTENSIONS)) + "."})
            continue
        data = storage.read()
        if not data:
            problems.append({"file": name, "error": "File is empty."})
            continue
        try:
            text = extract_text(name, data)
        except ExtractionError as err:
            problems.append({"file": name, "error": str(err)})
            continue
        document = prepare_document(len(documents), name, text, settings)
        if document.length == 0:
            problems.append({"file": name, "error": "No readable words found "
                             "(empty text, only stop words, or a scanned PDF)."})
            continue
        documents.append(document)

    if problems:
        raise ApiError(400, f"{len(problems)} file(s) could not be used.", problems)
    return documents
