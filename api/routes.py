"""HTTP endpoints.

GET  /api/health                     liveness check
GET  /api/defaults                   default settings (to fill the settings form)
POST /api/extract                    files -> their extracted text (per-file errors listed)
POST /api/analyze                    texts (JSON) or files (multipart) + settings -> ranked pairs
GET  /api/runs/<run_id>              ranked pairs of an earlier run
GET  /api/pair?a=<id>&b=<id>[&run=]  both texts with match spans for highlighting
POST /api/pair                       the same, from the two texts (or files) themselves

All errors are JSON: {"error": "...", "details": [...]} (see api/errors.py).

Why text is uploaded separately from the analysis: Vercel rejects any request
over 4.5 MB, and a class of PDFs is easily larger. The browser sends the files
to /api/extract in batches that each fit, then sends only the extracted text
(about 60x smaller than the PDFs, and gzip-compressed) to /api/analyze. The
limit then applies to each file, not to the whole class.

Stored runs live in this server process's memory. On a serverless host the
next request may reach a different instance that does not have the run, so
GET /api/pair can answer 404. The frontend then sends the two texts to
POST /api/pair, which needs no stored state.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import asdict
from typing import Any

from flask import Blueprint, current_app, jsonify, request

import config
from api.errors import ApiError
from api.storage import RunStore
from api.validation import (
    check_batch,
    extract_uploads,
    nonempty_files,
    parse_ignored_phrases,
    parse_settings,
    parse_text_documents,
)
from models import AnalysisResult
from pipeline import pair_detail, prepare_batch, run_optimized
from report import analysis_to_dict, pair_detail_to_dict

bp = Blueprint("api", __name__, url_prefix="/api")

MAX_DECOMPRESSED_BYTES = 64 * 2**20     # a gzip request body may expand to this much


def _store() -> RunStore:
    return current_app.extensions["runs"]


def _find_run(run_id: str | None) -> tuple[str, AnalysisResult]:
    """The requested run, or the latest one when no id is given."""
    if run_id:
        analysis = _store().get(run_id)
        if analysis is None:
            raise ApiError(404, "Unknown or expired run id; analyze the files again.")
        return run_id, analysis
    latest = _store().latest()
    if latest is None:
        raise ApiError(404, "No analysis has been run yet.")
    return latest


def _json_body() -> dict[str, Any] | None:
    """The request's JSON object, gunzipped if sent with Content-Encoding: gzip.

    Returns None for a non-JSON (multipart) request.

    Raises:
        ApiError(400): Malformed gzip or JSON, or not a JSON object.
        ApiError(413): The body expands beyond MAX_DECOMPRESSED_BYTES (a
            "zip bomb" cannot exhaust the server's memory).
    """
    if not request.mimetype == "application/json":
        return None
    raw = request.get_data(cache=False)
    if request.headers.get("Content-Encoding", "").lower() == "gzip":
        inflater = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            raw = inflater.decompress(raw, MAX_DECOMPRESSED_BYTES)
        except zlib.error:
            raise ApiError(400, "The request body is not valid gzip.") from None
        if inflater.unconsumed_tail:
            raise ApiError(413, "The texts are too large once decompressed.")
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise ApiError(400, "The request body is not valid JSON.") from None
    if not isinstance(body, dict):
        raise ApiError(400, "The request body must be a JSON object.")
    return body


@bp.get("/health")
def health():
    """Return {"status": "ok"}."""
    return jsonify({"status": "ok"})


@bp.get("/defaults")
def defaults():
    """Default settings and upload limits, so the frontend form matches the server."""
    from models import AnalysisSettings

    return jsonify({
        "settings": asdict(AnalysisSettings()),
        "limits": {
            "max_upload_mb": current_app.config["MAX_CONTENT_LENGTH"] / 2**20,
            "min_documents": current_app.config["MIN_DOCUMENTS"],
            "max_documents": current_app.config["MAX_DOCUMENTS"],
            "allowed_extensions": sorted(config.ALLOWED_EXTENSIONS),
        },
    })


@bp.post("/extract")
def extract():
    """Extract the text of uploaded files, without analysing them.

    Request (multipart/form-data): files: one or more files.

    Response 200:
        {documents: [{name, text}], errors: [{file, error}]}
        Files that cannot be used are listed in errors; the rest are still
        returned, so the page can report every problem at once.

    Errors: 400 if no file was sent; 413 if the request is over the limit.
    """
    files = nonempty_files(request.files.getlist("files"))
    if not files:
        raise ApiError(400, "Send at least one file in the 'files' field.")
    texts, problems = extract_uploads(files)
    return jsonify({"documents": [{"name": n, "text": t} for n, t in texts],
                    "errors": problems})


@bp.post("/analyze")
def analyze():
    """Run the analysis on a batch.

    Request, either:
      * application/json (optionally gzip-compressed):
          {"documents": [{"name", "text"}, ...],     2 to MAX_DOCUMENTS
           "templates": [{"name", "text"}, ...],     optional: question / starter text to ignore
           "settings": {...}}                         optional, same fields as below
      * multipart/form-data: files (2 to MAX_DOCUMENTS), optional templates
        (files) and the settings as form fields:
        phrase_length, filter_threshold (alias threshold),
        suspicious_threshold, w_lcs, w_rabin_karp, top_k,
        remove_stopwords, ignore_common_text.

    Response 200:
        {run_id, settings, documents, pairs: [ranked pair dicts],
         groups: [copy groups found with Union-Find], stats,
         ignored_phrases: [hash strings of the shared text that was ignored]}

    Errors:
        400  fewer than 2 documents, too many, bad files or texts (listed in
             details), or an invalid setting
        413  request larger than the size limit
    """
    body = _json_body()
    if body is not None:
        settings = parse_settings(body.get("settings") or {})
        texts = parse_text_documents(body.get("documents"), "documents")
        templates = parse_text_documents(body.get("templates"), "templates")
        problems: list[dict[str, str]] = []
    else:
        settings = parse_settings(request.form)
        texts, problems = extract_uploads(request.files.getlist("files"))
        templates, template_problems = extract_uploads(request.files.getlist("templates"))
        problems += [{**p, "file": f"template {p['file']}"} for p in template_problems]
    check_batch(texts, problems, settings, current_app.config["MIN_DOCUMENTS"],
                current_app.config["MAX_DOCUMENTS"])

    documents, ignored = prepare_batch(texts, settings, [t for _, t in templates])
    analysis = run_optimized(documents, settings, ignored)
    run_id = _store().save(analysis)
    return jsonify({"run_id": run_id, **analysis_to_dict(analysis)})


@bp.get("/runs/<run_id>")
def get_run(run_id: str):
    """Return the stored ranked results of a run (404 if unknown)."""
    run_id, analysis = _find_run(run_id)
    return jsonify({"run_id": run_id, **analysis_to_dict(analysis)})


def _doc_index(name: str, count: int) -> int:
    raw = request.args.get(name)
    if raw is None or raw.strip() == "":
        raise ApiError(400, f"Query parameter '{name}' (document id) is required.")
    try:
        index = int(raw)
    except ValueError:
        raise ApiError(400, f"'{name}' must be a document id (a whole number).") from None
    if not 0 <= index < count:
        raise ApiError(404, f"No document with id {index} in this run "
                            f"(ids are 0 to {count - 1}).")
    return index


@bp.get("/pair")
def get_pair():
    """Both documents of one pair with match spans for side-by-side highlighting.

    Query: a, b = document ids; run = run id (optional, defaults to the latest).

    Response 200:
        {run_id,
         doc_a: {id, name, words, text, segments}, doc_b: {...},
         scores: {rabin_karp, lcs, final},
         matches: [{a: [start, end], b: [start, end], words}],
         lcs: {length, method, runs: [...]}}
        Ranges are character offsets into each "text" (end exclusive);
        "segments" is the same text pre-split into plain and matched parts.

    Errors: 400 missing/invalid ids or a == b; 404 unknown run or id.
    """
    run_id, analysis = _find_run(request.args.get("run"))
    count = len(analysis.documents)
    a = _doc_index("a", count)
    b = _doc_index("b", count)
    if a == b:
        raise ApiError(400, "'a' and 'b' must be two different documents.")
    doc_a, doc_b = analysis.documents[a], analysis.documents[b]
    detail = pair_detail(doc_a, doc_b, analysis.settings)
    return jsonify({"run_id": run_id, **pair_detail_to_dict(detail, doc_a, doc_b)})


@bp.post("/pair")
def post_pair():
    """Stateless pair detail: the two documents are sent again, no run id needed.

    Request, either:
      * application/json (optionally gzip-compressed):
          {"a": {"name", "text"}, "b": {"name", "text"}, "settings": {...},
           "ignored_phrases": [hash strings from the analysis]}
      * multipart/form-data: files (exactly two, A first), the settings as
        form fields, and ignored_phrases as a JSON string.
    Send the analysis's settings and ignored_phrases so the scores match the
    ranking the teacher is looking at.

    Response 200: as GET /api/pair, with run_id null and document ids 0 and 1.

    Errors: 400 for not exactly two documents, a bad file or text, or an
            invalid setting; 413 if the request exceeds the limit.
    """
    body = _json_body()
    if body is not None:
        settings = parse_settings(body.get("settings") or {})
        texts = parse_text_documents([body.get("a"), body.get("b")], "a/b") \
            if body.get("a") and body.get("b") else []
        problems: list[dict[str, str]] = []
        ignored = parse_ignored_phrases(body.get("ignored_phrases"))
    else:
        settings = parse_settings(request.form)
        files = nonempty_files(request.files.getlist("files"))
        if len(files) != 2:
            raise ApiError(400, f"Send exactly 2 files to compare (received {len(files)}).")
        texts, problems = extract_uploads(files)
        ignored = parse_ignored_phrases(request.form.get("ignored_phrases"))
    if len(texts) != 2 and not problems:
        raise ApiError(400, f"Send exactly 2 documents to compare (received {len(texts)}).")
    check_batch(texts, problems, settings, 2, 2)

    (doc_a, doc_b), _ = prepare_batch(texts, settings, ignored=ignored or set())
    detail = pair_detail(doc_a, doc_b, settings)
    return jsonify({"run_id": None, **pair_detail_to_dict(detail, doc_a, doc_b)})
