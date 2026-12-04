"""Flask application factory."""

from __future__ import annotations

import gzip
import re
from typing import Any

from flask import Flask, request, send_from_directory
from werkzeug.routing import PathConverter

import config
from api.errors import register_error_handlers
from api.routes import bp
from api.storage import RunStore

COMPRESS_MIN_BYTES = 32 * 1024


class FrontendPathConverter(PathConverter):
    """A path that does not start with "api/".

    Without this, the catch-all frontend route would also match e.g.
    GET /api/analyze and answer 404 instead of 405 Method Not Allowed.
    """

    regex = r"(?!api/)[^/].*?"


def _add_compression(app: Flask) -> None:
    """Gzip large JSON responses when the browser accepts it.

    The results for 200 documents (19,900 pairs) are several MB of JSON;
    Vercel refuses function responses over 4.5 MB. Pair results compress
    about 8x, which keeps the response far below that and makes it faster
    on a slow connection.
    """

    @app.after_request
    def compress(response):
        if (response.mimetype == "application/json"
                and response.status_code < 300
                and not response.direct_passthrough
                and "Content-Encoding" not in response.headers
                and "gzip" in request.headers.get("Accept-Encoding", "").lower()):
            data = response.get_data()
            if len(data) >= COMPRESS_MIN_BYTES:
                response.set_data(gzip.compress(data, compresslevel=6))
                response.headers["Content-Encoding"] = "gzip"
                response.headers.add("Vary", "Accept-Encoding")
        return response


def _add_cors(app: Flask) -> None:
    """Allow local origins (config.CORS_ORIGIN_PATTERN) to call /api/.

    Hand-written instead of flask-cors to avoid a dependency for a few
    headers. Only matching origins get Access-Control-Allow-Origin, so a
    random website cannot read the API's responses from a teacher's browser.
    """
    pattern = re.compile(app.config["CORS_ORIGIN_PATTERN"])

    @app.after_request
    def cors_headers(response):
        origin = request.headers.get("Origin")
        if origin and request.path.startswith("/api/") and pattern.match(origin):
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, Content-Encoding"
            response.headers["Access-Control-Max-Age"] = "600"
            response.headers.add("Vary", "Origin")
        return response


def create_app(overrides: dict[str, Any] | None = None) -> Flask:
    """Build the Flask app.

    - Serves public/ as static files: "/" -> index.html, "/css/..." etc.
      (On Vercel the CDN serves public/ before requests reach Flask; these
      routes make the same files work when running locally.)
    - Registers the API blueprint under /api.
    - Limits the request size to config.MAX_UPLOAD_MB (larger -> JSON 413).
    - Adds CORS headers for local origins and JSON error handlers.

    Args:
        overrides: Extra config values (e.g. {"TESTING": True,
            "MAX_DOCUMENTS": 5}); used by the tests.

    Returns:
        The configured app.
    """
    app = Flask(__name__, static_folder=None)
    app.url_map.converters["frontend"] = FrontendPathConverter
    app.config.update(
        MAX_CONTENT_LENGTH=int(config.MAX_UPLOAD_MB * 2**20),
        MAX_DOCUMENTS=config.MAX_DOCUMENTS,
        MIN_DOCUMENTS=config.MIN_DOCUMENTS,
        MAX_STORED_RUNS=config.MAX_STORED_RUNS,
        CORS_ORIGIN_PATTERN=config.CORS_ORIGIN_PATTERN,
    )
    if overrides:
        app.config.update(overrides)
    # Keep keys in the order report.py builds them (rank, doc_a, doc_b, scores, ...).
    # Flask 3 ignores the old JSON_SORT_KEYS setting; this is its replacement.
    app.json.sort_keys = False

    app.extensions["runs"] = RunStore(app.config["MAX_STORED_RUNS"])
    app.register_blueprint(bp)
    register_error_handlers(app)
    _add_cors(app)
    _add_compression(app)

    frontend_dir = str(config.FRONTEND_DIR)

    @app.get("/")
    def index():
        return send_from_directory(frontend_dir, "index.html")

    @app.get("/<frontend:filename>")
    def frontend_file(filename: str):
        # send_from_directory rejects paths that escape public/ ("../").
        return send_from_directory(frontend_dir, filename)

    return app
