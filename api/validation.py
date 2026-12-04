"""Validate uploads and parse settings from the request form.

Problems with individual files are collected and reported together, so the
teacher can fix every bad file in one go instead of one per attempt.
"""

from __future__ import annotations

import json
import math
from typing import Any, Mapping

import config
from api.errors import ApiError
from models import AnalysisSettings
from pipeline import validate_settings
from preprocessing.extractors import ExtractionError, extract_text, get_extension
from preprocessing.normalizer import preprocess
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
        ignore_common_text                            true / false

    Works for form fields and for the "settings" object of a JSON request
    (numbers and booleans are read through their text form).

    Raises:
        ApiError(400): With a message naming the invalid field.

    Time:  O(1).
    """
    if not isinstance(form, Mapping):
        raise ApiError(400, "Invalid setting: 'settings' must be an object.")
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
            ignore_common_text=_bool(form, defaults.ignore_common_text, "ignore_common_text"),
        )
        if settings.ngram_size > 10 or settings.phrase_length > 20:
            raise ValueError("ngram_size must be at most 10 and phrase_length at most 20")
        return validate_settings(settings)
    except ValueError as err:
        raise ApiError(400, f"Invalid setting: {err}") from None


# ---- uploads and texts ---------------------------------------------------

MAX_TEXT_CHARS = 2_000_000        # one document's extracted text (about 300,000 words)
NO_WORDS = "No readable words found (empty text, only stop words, or a scanned PDF)."


def nonempty_files(files: list[Any]) -> list[Any]:
    """Drop the empty entries a browser sends for an empty file input."""
    return [f for f in files if f is not None and (f.filename or "") != ""]


def extract_uploads(files: list[Any]) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    """Read the text out of each uploaded file.

    Args:
        files: werkzeug FileStorage objects.

    Returns:
        (texts, problems): (name, text) for every readable file, and
        {"file", "error"} for each file that is unsupported, empty, unreadable
        or has no words (e.g. a scanned PDF without a text layer).

    Time:  O(total upload size).
    """
    texts: list[tuple[str, str]] = []
    problems: list[dict[str, str]] = []
    for storage in nonempty_files(files):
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
        if not preprocess(text, remove_stopwords=True)[0]:
            problems.append({"file": name, "error": NO_WORDS})
            continue
        texts.append((name, text))
    return texts, problems


def parse_text_documents(items: Any, field: str) -> list[tuple[str, str]]:
    """Validate a JSON list of {"name": str, "text": str} objects.

    Raises:
        ApiError(400): If the list or an item has the wrong shape or a text
            is longer than MAX_TEXT_CHARS.

    Time:  O(total text length).
    """
    if items is None:
        return []
    if not isinstance(items, list):
        raise ApiError(400, f"'{field}' must be a list of {{name, text}} objects.")
    out: list[tuple[str, str]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            raise ApiError(400, f"'{field}[{index}]' must be an object with a 'text' string.")
        name = clean_filename(str(item.get("name") or f"document {index + 1}"))
        if len(item["text"]) > MAX_TEXT_CHARS:
            raise ApiError(400, f"'{name}' is too long ({len(item['text']):,} characters; "
                                f"the limit is {MAX_TEXT_CHARS:,}).")
        out.append((name, item["text"]))
    return out


def check_batch(texts: list[tuple[str, str]], problems: list[dict[str, str]],
                settings: AnalysisSettings, min_documents: int,
                max_documents: int) -> None:
    """Refuse a batch with too few or too many documents, bad files, or
    documents without words.

    Raises:
        ApiError(400): details lists every bad file with its problem.

    Time:  O(total text length).
    """
    problems = list(problems)
    for name, text in texts:
        if not preprocess(text, remove_stopwords=settings.remove_stopwords)[0]:
            problems.append({"file": name, "error": NO_WORDS})
    if problems:
        raise ApiError(400, f"{len(problems)} file(s) could not be used.", problems)
    if len(texts) < min_documents:
        raise ApiError(400, f"Upload at least {min_documents} files to compare "
                            f"(received {len(texts)}).")
    if len(texts) > max_documents:
        raise ApiError(400, f"Too many files: {len(texts)} (the limit is {max_documents}).")


def parse_ignored_ngrams(value: Any) -> set[int] | None:
    """The shared-text n-gram hashes a client sends back to the pair view.

    Hashes are sent as decimal strings because they are larger than the
    integers JavaScript can hold exactly (up to 2^61).

    Returns:
        The set, or None when the field is absent (then the pair view finds
        no shared text, as there is no batch to compare against).

    Raises:
        ApiError(400): On anything that is not a list of hash strings.
    """
    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ApiError(400, "'ignored_ngrams' must be a JSON list of strings.") from None
    if not isinstance(value, list) or len(value) > 100_000:
        raise ApiError(400, "'ignored_ngrams' must be a list of strings.")
    hashes: set[int] = set()
    for item in value:
        text = str(item)
        if not text.isdigit() or not 0 <= int(text) < config.HASH_MOD:
            raise ApiError(400, "'ignored_ngrams' must contain only n-gram hash strings.")
        hashes.add(int(text))
    return hashes
