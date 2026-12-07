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
 * POST multipart form data with upload progress.
 * (XMLHttpRequest instead of fetch only because fetch cannot report upload progress.)
 * @param {string} path
 * @param {FormData} form
 * @param {function(number): void} [onProgress] - bytes sent so far
 */
function postForm(path, form, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", API_BASE + path);
    xhr.setRequestHeader("Accept", "application/json");
    if (onProgress) xhr.upload.addEventListener("progress", (e) => onProgress(e.loaded));
    xhr.addEventListener("load", () => {
      try { resolve(parseResponse(xhr.status, xhr.responseText)); }
      catch (err) { reject(err); }
    });
    xhr.addEventListener("error", () => reject(new ApiError(UNREACHABLE, 0)));
    xhr.send(form);
  });
}

/** Room left in each request for the multipart headers around the files. */
const BATCH_FILL = 0.9;

/**
 * Split files into batches whose total size fits in one request.
 * A file larger than maxBytes gets a batch of its own (the caller refuses
 * such files before uploading; the server would answer 413).
 * @param {File[]} files
 * @param {number} maxBytes
 * @returns {File[][]}
 */
function batchesBySize(files, maxBytes) {
  const batches = [];
  let current = [];
  let size = 0;
  for (const file of files) {
    if (current.length && size + file.size > maxBytes * BATCH_FILL) {
      batches.push(current);
      current = [];
      size = 0;
    }
    current.push(file);
    size += file.size;
  }
  if (current.length) batches.push(current);
  return batches;
}

/**
 * Extract the text of every file, uploading them in batches that each fit
 * the server's request limit (4 MB on Vercel), up to 3 batches at a time.
 * @param {File[]} files
 * @param {number} maxBytes - The server's request limit.
 * @param {function(number, number): void} [onProgress] - (bytes sent, total bytes)
 * @returns {Promise<{documents: {name: string, text: string}[], errors: {file: string, error: string}[]}>}
 *   documents in the same order as files (bad files left out, listed in errors).
 */
async function extractFiles(files, maxBytes, onProgress) {
  const batches = batchesBySize(files, maxBytes);
  const total = files.reduce((sum, f) => sum + f.size, 0);
  const sent = batches.map(() => 0);
  const results = new Array(batches.length);
  let next = 0;
  const report = () => onProgress && onProgress(sent.reduce((a, b) => a + b, 0), total);

  async function worker() {
    while (next < batches.length) {
      const index = next++;
      const form = new FormData();
      for (const file of batches[index]) form.append("files", file, file.name);
      results[index] = await postForm("/api/extract", form, (bytes) => {
        sent[index] = Math.min(bytes, batches[index].reduce((s, f) => s + f.size, 0));
        report();
      });
    }
  }
  await Promise.all([worker(), worker(), worker()].slice(0, batches.length));
  return {
    documents: results.flatMap((r) => r.documents),
    errors: results.flatMap((r) => r.errors),
  };
}

/**
 * gzip a string in the browser (CompressionStream), or null if unsupported.
 * @param {string} text
 * @returns {Promise<Blob|null>}
 */
async function gzipText(text) {
  if (typeof CompressionStream === "undefined") return null;
  const stream = new Blob([text]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Response(stream).blob();
}

/**
 * POST a JSON body, gzip-compressed when the browser can. Student texts
 * compress about 3-4x, which keeps a whole class of text well under the
 * request limit.
 * @param {string} path
 * @param {Object} body
 */
async function postJson(path, body) {
  const json = JSON.stringify(body);
  const zipped = json.length > 32 * 1024 ? await gzipText(json) : null;
  const headers = { "Content-Type": "application/json", Accept: "application/json" };
  if (zipped) headers["Content-Encoding"] = "gzip";
  let response;
  try {
    response = await fetch(API_BASE + path, { method: "POST", headers, body: zipped || json });
  } catch {
    throw new ApiError(UNREACHABLE, 0);
  }
  return parseResponse(response.status, await response.text());
}

/**
 * Run the analysis on extracted texts.
 * @param {{name: string, text: string}[]} documents
 * @param {{name: string, text: string}[]} templates - question / starter texts to ignore
 * @param {Object<string, string>} settings - Form field name -> value.
 * @returns {Promise<Object>} {run_id, settings, documents, pairs, groups, stats, ignored_phrases}
 */
function analyzeTexts(documents, templates, settings) {
  return postJson("/api/analyze", { documents, templates, settings });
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
 * Pair detail computed from the two texts themselves (no stored run needed).
 * Used when the server no longer has the run, e.g. on Vercel, where the next
 * request can reach a different server instance.
 * @param {{name: string, text: string}} docA
 * @param {{name: string, text: string}} docB
 * @param {Object} settings - The settings the analysis used.
 * @param {string[]} ignoredPhrases - The analysis's ignored_phrases, so shared
 *   text is removed exactly as in the ranking.
 * @returns {Promise<Object>} same shape as fetchPairDetail
 */
function postPairDetail(docA, docB, settings, ignoredPhrases) {
  return postJson("/api/pair", { a: docA, b: docB, settings, ignored_phrases: ignoredPhrases || [] });
}
