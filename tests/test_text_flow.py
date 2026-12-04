"""Tests for the text-upload flow (/api/extract, JSON /api/analyze and
/api/pair), shared-text removal, and response compression."""

import gzip
import io
import json

import pytest

from api.app import create_app
from models import AnalysisSettings
from pipeline import common_ngrams, prepare_batch, prepare_document, strip_ngrams
from test_extractors import make_docx, make_pdf
from test_pipeline import COPIED, HASHING, NETWORKS, ORIGINAL

QUESTION = ("Assignment one question: explain how merge sort works and analyse "
            "its running time with a recurrence relation.")


@pytest.fixture
def client():
    return create_app({"TESTING": True}).test_client()


def post_json(client, path, body, gzipped=False, **headers):
    data = json.dumps(body).encode()
    if gzipped:
        data = gzip.compress(data)
        headers["Content-Encoding"] = "gzip"
    return client.post(path, data=data, content_type="application/json", headers=headers)


def docs(*pairs):
    return [{"name": n, "text": t} for n, t in pairs]


BATCH = docs(("ali.txt", ORIGINAL), ("sara.txt", COPIED),
             ("bilal.txt", HASHING), ("hina.txt", NETWORKS))


# ---- /api/extract ------------------------------------------------------------

def test_extract_returns_text_and_lists_bad_files(client):
    data = {"files": [(io.BytesIO(b"Plain text answer about sorting."), "a.txt"),
                      (io.BytesIO(make_docx(["Word answer about hashing."])), "b.docx"),
                      (io.BytesIO(make_pdf(["PDF answer about graphs"])), "c.pdf"),
                      (io.BytesIO(b"x"), "d.rtf"),
                      (io.BytesIO(b""), "e.txt")]}
    body = client.post("/api/extract", data=data, content_type="multipart/form-data").get_json()
    assert [d["name"] for d in body["documents"]] == ["a.txt", "b.docx", "c.pdf"]
    assert "Word answer" in body["documents"][1]["text"]
    assert {e["file"] for e in body["errors"]} == {"d.rtf", "e.txt"}


def test_extract_needs_a_file(client):
    assert client.post("/api/extract", data={}, content_type="multipart/form-data").status_code == 400


# ---- JSON /api/analyze ---------------------------------------------------------

@pytest.mark.parametrize("gzipped", [False, True])
def test_analyze_json_texts(client, gzipped):
    response = post_json(client, "/api/analyze", {"documents": BATCH, "settings": {"top_k": 3}},
                         gzipped=gzipped)
    assert response.status_code == 200
    data = response.get_json()
    assert len(data["pairs"]) == 3
    top = data["pairs"][0]
    assert (top["doc_a"]["name"], top["doc_b"]["name"]) == ("ali.txt", "sara.txt")
    assert isinstance(data["ignored_ngrams"], list)


def test_json_and_multipart_give_the_same_scores(client):
    multipart = {"files": [(io.BytesIO(d["text"].encode()), d["name"]) for d in BATCH]}
    a = client.post("/api/analyze", data=multipart, content_type="multipart/form-data").get_json()
    b = post_json(client, "/api/analyze", {"documents": BATCH}).get_json()
    assert [p["scores"] for p in a["pairs"]] == [p["scores"] for p in b["pairs"]]


@pytest.mark.parametrize("body, message", [
    ({"documents": "nope"}, "must be a list"),
    ({"documents": [{"name": "a"}]}, "'text' string"),
    ({"documents": docs(("a.txt", ORIGINAL))}, "at least 2"),
    ({"documents": docs(("a.txt", ORIGINAL), ("b.txt", "the and of"))}, "could not be used"),
    ({"documents": BATCH, "settings": "x"}, "must be an object"),
])
def test_analyze_json_errors(client, body, message):
    response = post_json(client, "/api/analyze", body)
    assert response.status_code == 400
    assert message in response.get_json()["error"]


def test_bad_json_and_bad_gzip(client):
    r = client.post("/api/analyze", data=b"{not json", content_type="application/json")
    assert r.status_code == 400 and "JSON" in r.get_json()["error"]
    r = client.post("/api/analyze", data=b"not gzip", content_type="application/json",
                    headers={"Content-Encoding": "gzip"})
    assert r.status_code == 400 and "gzip" in r.get_json()["error"]


def test_gzip_bomb_is_refused(monkeypatch, client):
    import api.routes
    monkeypatch.setattr(api.routes, "MAX_DECOMPRESSED_BYTES", 10_000)
    body = {"documents": docs(("a.txt", "word " * 50_000), ("b.txt", ORIGINAL))}
    response = post_json(client, "/api/analyze", body, gzipped=True)
    assert response.status_code == 413


def test_large_responses_are_gzipped_when_accepted(client):
    many = docs(*[(f"s{i}.txt", f"{ORIGINAL} variant {i} {HASHING}") for i in range(40)])
    plain = post_json(client, "/api/analyze", {"documents": many})
    zipped = post_json(client, "/api/analyze", {"documents": many}, **{"Accept-Encoding": "gzip"})
    assert "Content-Encoding" not in plain.headers
    assert zipped.headers["Content-Encoding"] == "gzip"
    unzipped = json.loads(gzip.decompress(zipped.get_data()))
    assert unzipped["pairs"] == plain.get_json()["pairs"]
    assert len(zipped.get_data()) < len(plain.get_data()) / 3


# ---- shared text: templates and common text ---------------------------------

def class_batch(n=6):
    """n independent answers that all start by pasting the same question."""
    answers = [ORIGINAL, HASHING, NETWORKS,
               "Binary search halves the sorted range at every step until the key is found.",
               "Dynamic programming stores the answers of overlapping subproblems in a table.",
               "A heap is a complete binary tree where every parent is larger than its children.",
               "Graphs are traversed with breadth first search using a queue of frontier nodes."]
    return [(f"s{i}.txt", f"{QUESTION}\n\n{answers[i % len(answers)]}") for i in range(n)]


def test_common_question_is_ignored():
    settings = AnalysisSettings()
    texts = class_batch(6)
    raw = [prepare_document(i, n, t, settings) for i, n, t in ((i, *x) for i, x in enumerate(texts))]
    stripped, ignored = prepare_batch(texts, settings)
    assert ignored and ignored <= common_ngrams(raw, settings)
    question_words = set(QUESTION.lower().replace(":", "").replace(".", "").split())
    assert not ({"recurrence", "relation"} & set(stripped[3].tokens))
    assert stripped[3].length < raw[3].length
    assert question_words  # sanity


def test_common_text_needs_enough_documents():
    settings = AnalysisSettings()
    _, ignored = prepare_batch(class_batch(4), settings)
    assert ignored == set()


def test_common_text_can_be_turned_off():
    _, ignored = prepare_batch(class_batch(6), AnalysisSettings(ignore_common_text=False))
    assert ignored == set()


def test_template_text_is_ignored_even_in_small_batches():
    _, ignored = prepare_batch(class_batch(2), AnalysisSettings(), template_texts=[QUESTION])
    assert ignored


def test_question_no_longer_makes_independent_answers_similar(client):
    texts = class_batch(6)
    body = {"documents": docs(*texts)}
    on = post_json(client, "/api/analyze", body).get_json()
    off = post_json(client, "/api/analyze", {**body, "settings": {"ignore_common_text": False}}).get_json()
    assert max(p["scores"]["final"] for p in on["pairs"]) < 0.15
    assert max(p["scores"]["final"] for p in off["pairs"]) > max(p["scores"]["final"] for p in on["pairs"])


def test_strip_ngrams_keeps_offsets_aligned():
    settings = AnalysisSettings()
    text = f"{QUESTION} Heaps keep the largest element at the root."
    doc = prepare_document(0, "a", text, settings)
    question = prepare_document(1, "q", QUESTION, settings)
    stripped = strip_ngrams(doc, set(question.fingerprint), settings)
    assert stripped.tokens[0] == "heaps"
    for token, (start, end) in zip(stripped.tokens, stripped.offsets):
        assert text[start:end].lower() == token


# ---- JSON /api/pair ------------------------------------------------------------

def test_pair_json_matches_stored_run_including_ignored_text(client):
    texts = class_batch(6)
    texts[5] = ("copy.txt", f"{QUESTION}\n\n{ORIGINAL}")       # s0 and copy.txt share ORIGINAL
    analysis = post_json(client, "/api/analyze", {"documents": docs(*texts)}).get_json()
    assert analysis["ignored_ngrams"]
    stored = client.get("/api/pair?a=0&b=5").get_json()
    fresh = create_app({"TESTING": True}).test_client()
    stateless = post_json(fresh, "/api/pair", {
        "a": {"name": texts[0][0], "text": texts[0][1]},
        "b": {"name": texts[5][0], "text": texts[5][1]},
        "settings": analysis["settings"],
        "ignored_ngrams": analysis["ignored_ngrams"],
    }).get_json()
    assert stateless["scores"] == stored["scores"]
    assert stateless["matches"] == stored["matches"]


@pytest.mark.parametrize("body, message", [
    ({"a": {"text": ORIGINAL}}, "exactly 2"),
    ({"a": {"text": ORIGINAL}, "b": {"text": COPIED}, "ignored_ngrams": ["abc"]}, "hash strings"),
    ({"a": {"text": ORIGINAL}, "b": {"text": COPIED}, "ignored_ngrams": "{bad"}, "JSON list"),
])
def test_pair_json_errors(client, body, message):
    response = post_json(client, "/api/pair", body)
    assert response.status_code == 400
    assert message in response.get_json()["error"]
