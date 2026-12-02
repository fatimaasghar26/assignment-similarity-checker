"""JSON error responses for the API.

Every error has the same shape, so the frontend needs one handler:
    {"error": "<message>", "details": [...optional per-file problems...]}
"""

from __future__ import annotations

from typing import Any

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException


class ApiError(Exception):
    """An error with an HTTP status code and an optional list of details."""

    def __init__(self, status: int, message: str,
                 details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.details = details or []


def _error_response(status: int, message: str, details: list | None = None):
    body: dict[str, Any] = {"error": message}
    if details:
        body["details"] = details
    return jsonify(body), status


def register_error_handlers(app: Flask) -> None:
    """Turn ApiError, HTTP errors and unexpected exceptions into JSON."""

    @app.errorhandler(ApiError)
    def handle_api_error(err: ApiError):
        return _error_response(err.status, err.message, err.details)

    @app.errorhandler(413)
    def handle_too_large(_err):
        limit = app.config["MAX_CONTENT_LENGTH"] / 2**20
        return _error_response(413, f"Upload is too large; the limit is {limit:g} MB in total.")

    @app.errorhandler(HTTPException)
    def handle_http_error(err: HTTPException):
        # Non-API paths (e.g. a missing CSS file) keep Flask's normal page.
        if not request.path.startswith("/api/"):
            return err
        return _error_response(err.code or 500, err.description or err.name)

    @app.errorhandler(Exception)
    def handle_unexpected(err: Exception):
        app.logger.exception("Unhandled error: %s", err)
        return _error_response(500, "Internal server error.")
