"""HTTP endpoints.

GET  /api/health                     liveness check
GET  /api/defaults                   default settings (to fill the settings form)
POST /api/analyze                    upload files + settings -> ranked pairs
GET  /api/runs/<run_id>              ranked pairs of an earlier run
GET  /api/pair?a=<id>&b=<id>[&run=]  both texts with match spans for highlighting
POST /api/pair                       the same, from the two files themselves

All errors are JSON: {"error": "...", "details": [...]} (see api/errors.py).

Stored runs live in this server process's memory. On a serverless host such
as Vercel, the next request may reach a different instance that does not have
the run, so GET /api/pair can answer 404. The frontend then sends the two
files to POST /api/pair, which needs no stored state.
"""

from __future__ import annotations

from dataclasses import asdict

from flask import Blueprint, current_app, jsonify, request

import config
from api.errors import ApiError
from api.storage import RunStore
from api.validation import load_uploads, parse_settings
from models import AnalysisResult
from pipeline import pair_detail, run_optimized
from report import analysis_to_dict, pair_detail_to_dict

bp = Blueprint("api", __name__, url_prefix="/api")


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


@bp.post("/analyze")
def analyze():
    """Run the analysis on the uploaded batch.

    Request (multipart/form-data):
        files: 2 to MAX_DOCUMENTS files (txt, docx, pdf), field name "files".
        Optional settings: ngram_size, phrase_length, filter_threshold
        (alias threshold), suspicious_threshold, w_lcs, w_rabin_karp,
        w_jaccard, top_k, ranking_method, remove_stopwords.

    Response 200:
        {run_id, settings, documents, pairs: [ranked pair dicts], stats}

    Errors:
        400  fewer than 2 files, too many files, bad files (listed in
             details), or an invalid setting
        413  upload larger than the size limit
    """
    settings = parse_settings(request.form)
    documents = load_uploads(request.files.getlist("files"), settings,
                             current_app.config["MIN_DOCUMENTS"],
                             current_app.config["MAX_DOCUMENTS"])
    analysis = run_optimized(documents, settings)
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
         scores: {jaccard, rabin_karp, lcs, final},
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
    """Stateless pair detail: the two files are sent again, no run id needed.

    Request (multipart/form-data):
        files: exactly two files, document A first.
        The same optional settings fields as /api/analyze, so the scores
        match the ranking the teacher is looking at.

    Response 200: as GET /api/pair, with run_id null and document ids 0 and 1.

    Errors: 400 for not exactly two files, a bad file or an invalid setting;
            413 if the two files exceed the upload limit.
    """
    settings = parse_settings(request.form)
    files = [f for f in request.files.getlist("files") if f is not None and (f.filename or "")]
    if len(files) != 2:
        raise ApiError(400, f"Send exactly 2 files to compare (received {len(files)}).")
    doc_a, doc_b = load_uploads(files, settings, min_documents=2, max_documents=2)
    detail = pair_detail(doc_a, doc_b, settings)
    return jsonify({"run_id": None, **pair_detail_to_dict(detail, doc_a, doc_b)})
