// Calls to the Flask API. No DOM access here.
"use strict";

/**
 * Base URL of the API. Empty means "same server that served this page"
 * (the normal case: python run.py serves both). For a page opened from
 * another dev server or as a file, add ?api=http://localhost:5000 to the URL.
 *
 * Only local addresses are accepted for ?api=. Otherwise a crafted link such
 * as ...?api=https://attacker.example would make the page upload the
 * teacher's student files to someone else's server.
 */
const LOCAL_API = /^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?$/;
const API_BASE = (() => {
  const fromQuery = (new URLSearchParams(location.search).get("api") || "").replace(/\/+$/, "");
  if (fromQuery && LOCAL_API.test(fromQuery)) return fromQuery;
  if (fromQuery) console.warn(`Ignoring ?api=${fromQuery}: only localhost addresses are allowed.`);
  return location.protocol === "file:" ? "http://localhost:5000" : "";
})();

const UNREACHABLE = "Cannot reach the server. Check your connection (or that `python run.py` is running) and try again.";

/** Error carrying the server's message and optional per-file details. */
class ApiError extends Error {
  /**
   * @param {string} message
   * @param {number} status - HTTP status (0 when the server could not be reached).
   * @param {{file: string, error: string}[]} [details]
   */
  constructor(message, status, details = []) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

/**
 * Turn a response body into data or an ApiError.
 * @param {number} status
 * @param {string} text - Raw response body.
 */
function parseResponse(status, text) {
  let body = null;
  try { body = text ? JSON.parse(text) : null; } catch { /* not JSON */ }
  if (status >= 200 && status < 300) return body;
  const message = (body && body.error) || `Request failed (HTTP ${status}).`;
  throw new ApiError(message, status, (body && body.details) || []);
}

/**
 * GET a JSON endpoint.
 * @param {string} path
 * @returns {Promise<any>}
 */
async function getJson(path) {
  let response;
  try {
    response = await fetch(API_BASE + path, { headers: { Accept: "application/json" } });
  } catch {
    throw new ApiError(UNREACHABLE, 0);
  }
  return parseResponse(response.status, await response.text());
}

/** Default settings and upload limits. */
function getDefaults() {
  return getJson("/api/defaults");
}

/**
 * Upload the files and settings, run the analysis.
 *
 * Uses XMLHttpRequest instead of fetch only because fetch cannot report
 * upload progress, which matters for large PDF batches.
 *
 * @param {File[]} files - Selected submissions.
 * @param {Object<string, string>} settings - Form field name -> value.
 * @param {function(number): void} [onUploadProgress] - Called with 0..100.
 * @returns {Promise<Object>} {run_id, settings, documents, pairs, stats}
 */
function analyzeSubmissions(files, settings, onUploadProgress) {
  const form = new FormData();
  for (const file of files) form.append("files", file, file.name);
  for (const [name, value] of Object.entries(settings)) {
    if (value !== "" && value !== null && value !== undefined) form.append(name, value);
  }

  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", API_BASE + "/api/analyze");
    xhr.setRequestHeader("Accept", "application/json");
    if (onUploadProgress) {
      xhr.upload.addEventListener("progress", (e) => {
        if (e.lengthComputable) onUploadProgress(Math.round((e.loaded / e.total) * 100));
      });
      xhr.upload.addEventListener("load", () => onUploadProgress(100));
    }
    xhr.addEventListener("load", () => {
      try { resolve(parseResponse(xhr.status, xhr.responseText)); }
      catch (err) { reject(err); }
    });
    xhr.addEventListener("error", () =>
      reject(new ApiError(UNREACHABLE, 0)));
    xhr.send(form);
  });
}

/**
 * Ranked results of an earlier run (used after a page reload).
 * @param {string} runId
 */
function fetchRun(runId) {
  return getJson(`/api/runs/${encodeURIComponent(runId)}`);
}

/**
 * Both texts of one pair with highlight segments.
 * @param {string} runId
 * @param {number} aId
 * @param {number} bId
 * @returns {Promise<Object>} {doc_a, doc_b, scores, matches, lcs}
 */
function fetchPairDetail(runId, aId, bId) {
  const query = new URLSearchParams({ run: runId, a: String(aId), b: String(bId) });
  return getJson(`/api/pair?${query}`);
}

/**
 * Pair detail computed from the two files themselves (no stored run needed).
 * Used when the server no longer has the run, e.g. on Vercel, where the next
 * request can reach a different server instance.
 * @param {File} fileA
 * @param {File} fileB
 * @param {Object<string, string>} settings - The settings used for the analysis.
 * @returns {Promise<Object>} same shape as fetchPairDetail
 */
async function postPairDetail(fileA, fileB, settings) {
  const form = new FormData();
  form.append("files", fileA, fileA.name);
  form.append("files", fileB, fileB.name);
  for (const [name, value] of Object.entries(settings)) {
    if (value !== "" && value !== null && value !== undefined) form.append(name, value);
  }
  let response;
  try {
    response = await fetch(API_BASE + "/api/pair", {
      method: "POST", body: form, headers: { Accept: "application/json" },
    });
  } catch {
    throw new ApiError(UNREACHABLE, 0);
  }
  return parseResponse(response.status, await response.text());
}
