"""Tests for the Flask API (api/), using Flask's test client."""

import io

import pytest

from api.app import create_app
from test_extractors import make_docx, make_pdf
from test_pipeline import COPIED, HASHING, NETWORKS, ORIGINAL


@pytest.fixture
def client():
    app = create_app({"TESTING": True})
    return app.test_client()


def upload(*files, **settings):
    """Build multipart form data: files are (name, text-or-bytes) pairs."""
    data = {key: str(value) for key, value in settings.items()}
    data["files"] = [(io.BytesIO(body.encode() if isinstance(body, str) else body), name)
                     for name, body in files]
    return data


BATCH = [("ali.txt", ORIGINAL), ("sara.txt", COPIED),
         ("bilal.txt", HASHING), ("hina.txt", NETWORKS)]


def analyze(client, *files, **settings):
    return client.post("/api/analyze", data=upload(*files, **settings),
                       content_type="multipart/form-data")


# ---- basics and static files ---------------------------------------------

def test_health(client):
    assert client.get("/api/health").get_json() == {"status": "ok"}


def test_frontend_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and b"<html" in page.data
    assert client.get("/css/styles.css").status_code == 200
    assert client.get("/js/main.js").status_code == 200


def test_defaults(client):
    data = client.get("/api/defaults").get_json()
    assert data["settings"]["phrase_length"] == 5
    assert data["settings"]["weights"] == {"lcs": 0.6, "rabin_karp": 0.4}
    assert data["limits"]["min_documents"] == 2
    assert data["limits"]["allowed_extensions"] == ["docx", "pdf", "txt"]


# ---- POST /api/analyze -----------------------------------------------------

def test_analyze_returns_ranked_pairs(client):
    response = analyze(client, *BATCH)
    assert response.status_code == 200
    data = response.get_json()
    assert data["run_id"]
    assert len(data["pairs"]) == 6
    top = data["pairs"][0]
    assert (top["doc_a"]["name"], top["doc_b"]["name"]) == ("ali.txt", "sara.txt")
    assert top["suspicious"] and top["matches"]
    assert data["stats"]["pairs"] == 6
    assert [[m["name"] for m in g["members"]] for g in data["groups"]] == [["ali.txt", "sara.txt"]]


def test_analyze_mixed_file_types(client):
    response = analyze(client,
                       ("one.docx", make_docx([ORIGINAL.replace("\n", " ")])),
                       ("two.pdf", make_pdf(["Merge sort is a divide and conquer algorithm",
                                             "It divides the array into two halves"])),
                       ("three.txt", HASHING))
    assert response.status_code == 200
    assert [d["name"] for d in response.get_json()["documents"]] == ["one.docx", "two.pdf", "three.txt"]


def test_analyze_applies_settings(client):
    data = analyze(client, *BATCH, phrase_length=4, threshold=0.0, top_k=2,
                   w_lcs=3, w_rabin_karp=1).get_json()
    settings = data["settings"]
    assert settings["phrase_length"] == 4 and settings["filter_threshold"] == 0.0
    assert settings["weights"] == {"lcs": 0.75, "rabin_karp": 0.25}
    assert len(data["pairs"]) == 2                  # top_k
    assert data["stats"]["filtered"] == 0           # threshold 0 keeps every pair


def test_file_path_in_name_is_stripped(client):
    data = analyze(client, ("folder/sub/ali.txt", ORIGINAL), ("sara.txt", COPIED)).get_json()
    assert data["documents"][0]["name"] == "ali.txt"


# ---- upload errors ----------------------------------------------------------

def test_no_files(client):
    response = client.post("/api/analyze", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "at least 2" in response.get_json()["error"]


def test_one_file(client):
    response = analyze(client, ("only.txt", ORIGINAL))
    assert response.status_code == 400
    assert "at least 2" in response.get_json()["error"]


def test_too_many_files():
    client = create_app({"TESTING": True, "MAX_DOCUMENTS": 3}).test_client()
    response = analyze(client, *BATCH)
    assert response.status_code == 400
    assert "Too many files" in response.get_json()["error"]


def test_bad_files_are_all_reported_together(client):
    response = analyze(client,
                       ("good.txt", ORIGINAL),
                       ("notes.rtf", "some text"),
                       ("empty.txt", b""),
                       ("broken.pdf", b"%PDF-1.4 nonsense"),
                       ("stop.txt", "the and of it is"),
                       ("good2.txt", COPIED))
    assert response.status_code == 400
    data = response.get_json()
    problems = {d["file"]: d["error"] for d in data["details"]}
    assert set(problems) == {"notes.rtf", "empty.txt", "broken.pdf", "stop.txt"}
    assert "Unsupported" in problems["notes.rtf"]
    assert "empty" in problems["empty.txt"]
    assert "No readable words" in problems["stop.txt"]


def test_upload_too_large():
    client = create_app({"TESTING": True, "MAX_CONTENT_LENGTH": 1024}).test_client()
    response = analyze(client, ("a.txt", "x " * 2000), ("b.txt", "y " * 2000))
    assert response.status_code == 413
    assert "too large" in response.get_json()["error"]


@pytest.mark.parametrize("settings, field", [
    ({"phrase_length": "abc"}, "phrase_length"),
    ({"phrase_length": "25"}, "phrase_length"),
    ({"threshold": "2"}, "filter_threshold"),
    ({"w_lcs": 0, "w_rabin_karp": 0}, "weight"),
    ({"w_lcs": -1}, "weights"),
    ({"top_k": "-3"}, "top"),
    ({"remove_stopwords": "maybe"}, "remove_stopwords"),
])
def test_invalid_settings(client, settings, field):
    response = analyze(client, *BATCH, **settings)
    assert response.status_code == 400
    assert field in response.get_json()["error"]


# ---- regressions found in QA ---------------------------------------------------

@pytest.mark.parametrize("settings", [
    {"w_lcs": "inf"}, {"w_lcs": "1e309"}, {"w_rabin_karp": "nan"}, {"w_rabin_karp": "-inf"},
    {"threshold": "inf"}, {"suspicious_threshold": "nan"},
])
def test_non_finite_numbers_are_rejected(client, settings):
    """Used to return 200 with NaN in the body, which is not valid JSON."""
    response = analyze(client, *BATCH, **settings)
    assert response.status_code == 400
    assert "finite" in response.get_json()["error"] or "between 0 and 1" in response.get_json()["error"]


def test_responses_never_contain_nan(client):
    import json
    raw = analyze(client, *BATCH).get_data(as_text=True)
    json.loads(raw, parse_constant=lambda c: pytest.fail(f"{c} in JSON"))


def test_top_k_zero_is_rejected(client):
    """Used to return an empty ranking that looked like 'no results'."""
    response = analyze(client, *BATCH, top_k=0)
    assert response.status_code == 400
    assert "at least 1" in response.get_json()["error"]


def test_json_keeps_field_order(client):
    """Flask 3 ignored JSON_SORT_KEYS, so keys came back alphabetically."""
    pair = analyze(client, *BATCH).get_json()["pairs"][0]
    assert list(pair) == ["rank", "doc_a", "doc_b", "scores", "filtered", "suspicious", "matches"]
    assert list(pair["scores"]) == ["rabin_karp", "lcs", "final"]


# ---- GET /api/pair ----------------------------------------------------------

def test_pair_detail_for_latest_run(client):
    analyze(client, *BATCH)
    response = client.get("/api/pair?a=0&b=1")
    assert response.status_code == 200
    data = response.get_json()
    assert data["doc_a"]["name"] == "ali.txt" and data["doc_b"]["name"] == "sara.txt"
    assert data["doc_a"]["text"] == ORIGINAL
    assert "".join(s["text"] for s in data["doc_b"]["segments"]) == COPIED
    for match in data["matches"]:
        start, end = match["a"]
        assert 0 <= start < end <= len(ORIGINAL)
    assert data["lcs"]["length"] > 0


def test_pair_detail_for_a_specific_run(client):
    first = analyze(client, *BATCH).get_json()["run_id"]
    analyze(client, ("x.txt", HASHING), ("y.txt", NETWORKS))         # newer run
    data = client.get(f"/api/pair?run={first}&a=1&b=0").get_json()
    assert data["run_id"] == first
    assert data["doc_a"]["name"] == "sara.txt"                       # order as requested


@pytest.mark.parametrize("query, status", [
    ("b=1", 400),            # missing a
    ("a=x&b=1", 400),        # not a number
    ("a=1&b=1", 400),        # same document
    ("a=0&b=9", 404),        # no such document
    ("a=0&b=1&run=nope", 404),
])
def test_pair_detail_errors(client, query, status):
    analyze(client, *BATCH)
    response = client.get(f"/api/pair?{query}")
    assert response.status_code == status
    assert "error" in response.get_json()


# ---- POST /api/pair (stateless, for serverless hosting) ----------------------

def post_pair(client, *files, **settings):
    return client.post("/api/pair", data=upload(*files, **settings),
                       content_type="multipart/form-data")


def test_post_pair_needs_no_stored_run(client):
    """A fresh app (another Vercel instance) has no runs, yet the detail works."""
    response = post_pair(client, ("ali.txt", ORIGINAL), ("sara.txt", COPIED))
    assert response.status_code == 200
    data = response.get_json()
    assert data["run_id"] is None
    assert (data["doc_a"]["name"], data["doc_b"]["name"]) == ("ali.txt", "sara.txt")
    assert "".join(s["text"] for s in data["doc_b"]["segments"]) == COPIED
    assert data["matches"] and data["lcs"]["length"] > 0


def test_post_pair_matches_the_stored_run_detail(client):
    analyze(client, *BATCH)
    stored = client.get("/api/pair?a=0&b=1").get_json()
    fresh = create_app({"TESTING": True}).test_client()
    stateless = post_pair(fresh, ("ali.txt", ORIGINAL), ("sara.txt", COPIED)).get_json()
    assert stateless["scores"] == stored["scores"]
    assert stateless["matches"] == stored["matches"]


def test_post_pair_uses_the_sent_settings(client):
    weights = {"w_lcs": 0, "w_rabin_karp": 1}
    data = post_pair(client, ("a.txt", ORIGINAL), ("b.txt", COPIED), **weights).get_json()
    assert data["scores"]["final"] == data["scores"]["rabin_karp"]


@pytest.mark.parametrize("files, message", [
    ([("a.txt", ORIGINAL)], "exactly 2"),
    ([("a.txt", ORIGINAL), ("b.txt", COPIED), ("c.txt", HASHING)], "exactly 2"),
    ([("a.txt", ORIGINAL), ("b.rtf", COPIED)], "could not be used"),
])
def test_post_pair_errors(client, files, message):
    response = post_pair(client, *files)
    assert response.status_code == 400
    assert message in response.get_json()["error"]


# ---- hosting configuration --------------------------------------------------

def test_root_app_module_exposes_a_flask_app():
    """Vercel imports `app` from app.py at the project root."""
    import app as entry
    assert entry.app.test_client().get("/api/health").get_json() == {"status": "ok"}


def test_upload_limit_is_lower_on_vercel(monkeypatch):
    import importlib

    import config
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    try:
        assert importlib.reload(config).MAX_UPLOAD_MB == 4
        monkeypatch.setenv("MAX_UPLOAD_MB", "3.5")
        assert importlib.reload(config).MAX_UPLOAD_MB == 3.5
    finally:
        monkeypatch.delenv("VERCEL")
        monkeypatch.delenv("MAX_UPLOAD_MB")
        importlib.reload(config)
    assert config.MAX_UPLOAD_MB == 50


def test_pair_before_any_run(client):
    response = client.get("/api/pair?a=0&b=1")
    assert response.status_code == 404
    assert "No analysis" in response.get_json()["error"]


def test_get_run(client):
    run_id = analyze(client, *BATCH).get_json()["run_id"]
    data = client.get(f"/api/runs/{run_id}").get_json()
    assert data["run_id"] == run_id and len(data["pairs"]) == 6
    assert client.get("/api/runs/unknown").status_code == 404


def test_old_runs_are_evicted():
    client = create_app({"TESTING": True, "MAX_STORED_RUNS": 2}).test_client()
    first = analyze(client, *BATCH).get_json()["run_id"]
    analyze(client, *BATCH)
    analyze(client, *BATCH)
    assert client.get(f"/api/runs/{first}").status_code == 404


# ---- CORS and generic errors -------------------------------------------------

def test_cors_allows_local_origins(client):
    for origin in ("http://localhost:5500", "http://127.0.0.1:8080", "null"):
        response = client.get("/api/health", headers={"Origin": origin})
        assert response.headers["Access-Control-Allow-Origin"] == origin


def test_cors_rejects_other_origins(client):
    response = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "Access-Control-Allow-Origin" not in response.headers
    response = client.get("/api/health", headers={"Origin": "http://localhost.evil.example"})
    assert "Access-Control-Allow-Origin" not in response.headers


def test_cors_preflight(client):
    response = client.options("/api/analyze", headers={
        "Origin": "http://localhost:5500", "Access-Control-Request-Method": "POST"})
    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:5500"
    assert "POST" in response.headers["Access-Control-Allow-Methods"]


def test_path_traversal_is_blocked(client):
    assert client.get("/../config.py").status_code == 404
    assert client.get("/css/../../config.py").status_code == 404


def test_unknown_api_route_and_wrong_method_are_json(client):
    assert client.get("/api/nothing").get_json()["error"]
    response = client.get("/api/analyze")
    assert response.status_code == 405 and "error" in response.get_json()
