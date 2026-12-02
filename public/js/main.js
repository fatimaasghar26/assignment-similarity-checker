// App state, routing and event wiring.
"use strict";

const $ = (id) => document.getElementById(id);

const PAGE_SIZE = 100;            // results rows rendered at a time
const RUN_KEY = "similarity-checker:run";
const RESULTS_KEY = "similarity-checker:results";

const state = {
  files: [],                       // File objects chosen for upload
  limits: { max_upload_mb: 50, min_documents: 2, max_documents: 200,
            allowed_extensions: ["docx", "pdf", "txt"] },
  defaults: null,                  // settings from /api/defaults
  analysis: null,                  // response of /api/analyze or /api/runs/<id>
  // Snapshot of what the current analysis was run on: document id i = analyzedFiles[i].
  // Needed to re-send a pair when the server no longer has the run (Vercel).
  analyzedFiles: [],
  analyzedSettings: null,
  visibleRows: PAGE_SIZE,
  compareToken: 0,                 // ignores responses of outdated pair requests
};

// ---- small storage wrapper (may be blocked in private mode) -----------------
// The whole results JSON is kept for this tab, so a reload of the results page
// works even when the server has forgotten the run (a restart, or a different
// Vercel instance). Very large results may not fit (about 5 MB); then only the
// run id is kept and the server is asked for the run.

function saveRun(data) {
  try { sessionStorage.setItem(RUN_KEY, data.run_id); } catch { /* ignore */ }
  try { sessionStorage.setItem(RESULTS_KEY, JSON.stringify(data)); }
  catch { try { sessionStorage.removeItem(RESULTS_KEY); } catch { /* ignore */ } }
}
function loadRunId() {
  try { return sessionStorage.getItem(RUN_KEY); } catch { return null; }
}
function loadSavedResults() {
  try { return JSON.parse(sessionStorage.getItem(RESULTS_KEY) || "null"); } catch { return null; }
}
function clearRun() {
  try { sessionStorage.removeItem(RUN_KEY); sessionStorage.removeItem(RESULTS_KEY); } catch { /* ignore */ }
}

// =============================================================================
// Settings
// =============================================================================

const WEIGHT_FIELDS = ["w_lcs", "w_rabin_karp", "w_jaccard"];

/** Weights as fractions that sum to 1 (all zero -> null). */
function normalisedWeights() {
  const raw = WEIGHT_FIELDS.map((name) => Number($(name).value));
  const total = raw.reduce((a, b) => a + b, 0);
  return total > 0 ? raw.map((v) => v / total) : null;
}

/** Refresh every slider's printed value and the weight bar. */
function updateSettingOutputs() {
  const words = (v) => `${v} ${Number(v) === 1 ? "word" : "words"}`;
  $("ngram_size-out").textContent = words($("ngram_size").value);
  $("phrase_length-out").textContent = words($("phrase_length").value);
  $("filter_threshold-out").textContent = pct(Number($("filter_threshold").value));
  $("suspicious_threshold-out").textContent = pct(Number($("suspicious_threshold").value));

  const weights = normalisedWeights();
  const bars = document.querySelectorAll(".weight-bar .seg");
  WEIGHT_FIELDS.forEach((name, i) => {
    const share = weights ? weights[i] : 0;
    $(`${name}-out`).textContent = pct(share);
    bars[i].style.width = `${share * 100}%`;
  });
  updateUploadState();
}

/**
 * Read the settings form into the API's form fields.
 * @returns {Object<string, string>}
 */
function readSettings() {
  const weights = normalisedWeights() || [0, 0, 0];
  return {
    ngram_size: $("ngram_size").value,
    phrase_length: $("phrase_length").value,
    filter_threshold: $("filter_threshold").value,
    suspicious_threshold: $("suspicious_threshold").value,
    w_lcs: weights[0].toFixed(4),
    w_rabin_karp: weights[1].toFixed(4),
    w_jaccard: weights[2].toFixed(4),
    top_k: $("top_k").value.trim(),
    ranking_method: $("ranking_method").value,
    remove_stopwords: $("remove_stopwords").checked ? "true" : "false",
  };
}

/** Put default settings into the form. */
function applySettings(s) {
  $("ngram_size").value = s.ngram_size;
  $("phrase_length").value = s.phrase_length;
  $("filter_threshold").value = s.filter_threshold;
  $("suspicious_threshold").value = s.suspicious_threshold;
  $("w_lcs").value = Math.round(s.weights.lcs * 100);
  $("w_rabin_karp").value = Math.round(s.weights.rabin_karp * 100);
  $("w_jaccard").value = Math.round(s.weights.jaccard * 100);
  $("top_k").value = s.top ?? "";
  $("ranking_method").value = s.ranking_method;
  $("remove_stopwords").checked = s.remove_stopwords;
  updateSettingOutputs();
}

async function loadDefaults() {
  try {
    const data = await getDefaults();
    state.defaults = data.settings;
    state.limits = data.limits;
    applySettings(data.settings);
    $("dropzone-hint").textContent =
      `${state.limits.allowed_extensions.map((e) => e.toUpperCase()).join(", ")} · ` +
      `at least ${state.limits.min_documents} files · up to ${state.limits.max_upload_mb} MB in total`;
  } catch (err) {
    renderNotice($("upload-error"), err.message);
  }
}

// =============================================================================
// Files
// =============================================================================

const fileKey = (f) => `${f.name}|${f.size}|${f.lastModified}`;

/** Add dropped or chosen files, rejecting unsupported, empty and duplicate ones. */
function addFiles(fileList) {
  const known = new Set(state.files.map(fileKey));
  const rejected = [];
  for (const file of fileList) {
    const ext = extensionOf(file.name);
    if (!state.limits.allowed_extensions.includes(ext)) {
      rejected.push({ file: file.name, error: "unsupported type" });
    } else if (file.size === 0) {
      rejected.push({ file: file.name, error: "empty file" });
    } else if (known.has(fileKey(file))) {
      rejected.push({ file: file.name, error: "already added" });
    } else {
      state.files.push(file);
      known.add(fileKey(file));
    }
  }
  renderNotice($("rejected"), rejected.length ? `${rejected.length} file(s) not added` : null, rejected);
  renderNotice($("upload-error"), null);
  refreshFiles();
}

function removeFile(index) {
  state.files.splice(index, 1);
  refreshFiles();
}

function refreshFiles() {
  renderFileList($("file-list"), state.files, removeFile);
  const total = state.files.reduce((sum, f) => sum + f.size, 0);
  $("file-toolbar").hidden = state.files.length === 0;
  $("file-summary").textContent =
    `${state.files.length} file${state.files.length === 1 ? "" : "s"} · ${formatBytes(total)}`;
  updateUploadState();
}

/** Enable the Analyze button only when the batch can be sent; explain why not. */
function updateUploadState() {
  const n = state.files.length;
  const total = state.files.reduce((sum, f) => sum + f.size, 0);
  const { min_documents: min, max_documents: max, max_upload_mb: maxMb } = state.limits;
  let problem = null;
  if (n === 0) problem = `Add at least ${min} files to start.`;
  else if (n < min) problem = `Add at least ${min - n} more file${min - n === 1 ? "" : "s"}.`;
  else if (n > max) problem = `Too many files: ${n} (the limit is ${max}).`;
  else if (total > maxMb * 1024 * 1024) problem = `Total size ${formatBytes(total)} is over the ${maxMb} MB limit.`;
  else if (!normalisedWeights()) problem = "Set at least one score weight above 0%.";
  else if ($("top_k").value.trim() && !/^[1-9]\d*$/.test($("top_k").value.trim())) {
    problem = "“Show top” must be a whole number of at least 1 (or empty for all pairs).";
  }

  const pairs = (n * (n - 1)) / 2;
  $("upload-hint").textContent = problem || `${n} files · ${num(pairs)} pairs to compare`;
  if (!$("analyze-button").classList.contains("loading")) {
    $("analyze-button").disabled = Boolean(problem);
  }
}

// =============================================================================
// Analyze
// =============================================================================

async function handleSubmit(event) {
  event.preventDefault();
  const button = $("analyze-button");
  if (button.disabled) return;

  renderNotice($("upload-error"), null);
  button.disabled = true;
  setButtonLoading(button, true, "Uploading…");
  document.querySelectorAll("#upload-form input, #upload-form select, #upload-form button:not(#analyze-button)")
    .forEach((c) => { c.disabled = true; });

  try {
    const files = [...state.files];
    const settings = readSettings();
    const data = await analyzeSubmissions(files, settings, (percent) => {
      setButtonLoading(button, true, percent < 100 ? `Uploading ${percent}%` : "Analyzing…");
    });
    state.analyzedFiles = files;
    state.analyzedSettings = settings;
    setAnalysis(data);
    location.hash = "#/results";
  } catch (err) {
    renderNotice($("upload-error"), err.message, err.details || []);
    $("upload-error").scrollIntoView({ behavior: "smooth", block: "center" });
  } finally {
    document.querySelectorAll("#upload-form input, #upload-form select, #upload-form button")
      .forEach((c) => { c.disabled = false; });
    setButtonLoading(button, false, "Analyze");
    updateUploadState();
  }
}

function setAnalysis(data) {
  state.analysis = data;
  state.visibleRows = PAGE_SIZE;
  saveRun(data);
  $("search").value = "";
  renderResults();
}

// =============================================================================
// Results
// =============================================================================

function filteredPairs() {
  const query = $("search").value.trim().toLowerCase();
  const showFiltered = $("show-filtered").checked;
  return state.analysis.pairs.filter((p) =>
    (showFiltered || !p.filtered) &&
    (!query || p.doc_a.name.toLowerCase().includes(query) || p.doc_b.name.toLowerCase().includes(query)));
}

function renderResults() {
  const data = state.analysis;
  if (!data) return;
  const s = data.settings;
  const method = s.ranking_method === "heap" ? "max-heap" : "Merge Sort";
  const ms = data.stats.total_ms;
  const duration = ms < 1000 ? `${Math.max(1, Math.round(ms))} ms` : `${(ms / 1000).toFixed(1)} s`;
  $("results-lead").textContent =
    `${num(data.stats.documents)} submissions · ${num(data.stats.pairs)} pairs · ` +
    `analysed in ${duration} · ranked with ${method}` +
    (s.top ? ` · top ${s.top} shown` : "");
  renderStats($("stats"), data);
  renderLegend($("legend"), s.suspicious_threshold);
  renderRows();
}

function renderRows() {
  const pairs = filteredPairs();
  const shown = pairs.slice(0, state.visibleRows);
  const threshold = state.analysis.settings.suspicious_threshold;
  $("results-body").replaceChildren(...shown.map((p) => renderPairRow(p, threshold, openPair)));
  $("results-empty").hidden = pairs.length > 0;
  if (!pairs.length) {
    $("results-empty").textContent = $("search").value.trim()
      ? "No pairs match your search."
      : "Every pair was skipped by the n-gram filter. Tick “Show pairs skipped by the filter” to see them.";
  }
  $("results-count").textContent = pairs.length
    ? `Showing ${num(shown.length)} of ${num(pairs.length)} pairs` : "";
  $("show-more").hidden = shown.length >= pairs.length;
}

function openPair(pair) {
  location.hash = `#/compare/${pair.doc_a.id}/${pair.doc_b.id}`;
}

// =============================================================================
// Comparison
// =============================================================================

async function showComparison(aId, bId) {
  const token = ++state.compareToken;
  const data = state.analysis;
  const docA = data.documents.find((d) => d.id === aId);
  const docB = data.documents.find((d) => d.id === bId);

  $("compare-title").textContent = docA && docB ? `${docA.name} vs ${docB.name}` : "Comparison";
  $("compare-scores").replaceChildren();
  renderNotice($("compare-error"), null);
  $("compare-content").hidden = true;
  $("compare-loading").hidden = false;

  try {
    const detail = await loadPairDetail(data, aId, bId);
    if (token !== state.compareToken) return;           // user moved on
    renderScoreChips($("compare-scores"), detail.scores, data.settings.suspicious_threshold);
    $("doc-a-name").textContent = detail.doc_a.name;
    $("doc-b-name").textContent = detail.doc_b.name;
    const matchedWords = detail.matches.reduce((sum, m) => sum + m.words, 0);
    $("doc-a-meta").textContent = `${num(detail.doc_a.words)} words`;
    $("doc-b-meta").textContent = `${num(detail.doc_b.words)} words`;
    $("passages-summary").textContent = detail.matches.length
      ? `${detail.matches.length} passage${detail.matches.length === 1 ? "" : "s"} · ` +
        `${num(matchedWords)} words · LCS ${num(detail.lcs.length)} words`
      : `LCS ${num(detail.lcs.length)} words`;
    renderPassageChips($("passages"), detail.matches, (id) => jumpToPassage(id, null));
    renderHighlightedText($("doc-a-text"), detail.doc_a.segments);
    renderHighlightedText($("doc-b-text"), detail.doc_b.segments);
    $("compare-content").hidden = false;
  } catch (err) {
    if (token !== state.compareToken) return;
    renderNotice($("compare-error"), err.message);
  } finally {
    if (token === state.compareToken) $("compare-loading").hidden = true;
  }
}

/**
 * Get one pair's detail: from the stored run if the server still has it,
 * otherwise by sending the two files again (stateless).
 */
async function loadPairDetail(data, aId, bId) {
  const fileA = state.analyzedFiles[aId];
  const fileB = state.analyzedFiles[bId];
  try {
    return await fetchPairDetail(data.run_id, aId, bId);
  } catch (err) {
    if (err.status !== 404) throw err;
    if (fileA && fileB) return postPairDetail(fileA, fileB, state.analyzedSettings || {});
    if (!state.analyzedFiles.length) {
      throw new Error("The server no longer has these results, and the files are not in this " +
                      "browser tab any more (the page was reloaded). Run the analysis again to compare pairs.");
    }
    throw err;                                          // a document id that is not in this run
  }
}

const isWide = () => window.matchMedia("(min-width: 900px)").matches;

function marksFor(id) {
  return document.querySelectorAll(`#view-compare mark[data-match="${id}"]`);
}

/** Outline every mark (and chip) of one passage in both documents. */
function setActivePassage(id) {
  document.querySelectorAll("#view-compare .active").forEach((n) => n.classList.remove("active"));
  if (id === null) return;
  marksFor(id).forEach((m) => m.classList.add("active"));
  document.querySelector(`.passage-chip[data-match="${id}"]`)?.classList.add("active");
}

/**
 * Scroll to a passage. From a chip (fromSide null): document A, and also B
 * when the panes are side by side. From a mark in one document: the same
 * passage in the other document.
 */
function jumpToPassage(id, fromSide) {
  let targets;
  if (fromSide === "a") targets = ["doc-b-text"];
  else if (fromSide === "b") targets = ["doc-a-text"];
  else targets = isWide() ? ["doc-a-text", "doc-b-text"] : ["doc-a-text"];
  for (const containerId of targets) {
    const mark = $(containerId).querySelector(`mark[data-match="${id}"]`);
    if (!mark) continue;
    mark.scrollIntoView({ behavior: "smooth", block: "center" });
    mark.classList.remove("flash");
    void mark.offsetWidth;                      // restart the animation
    mark.classList.add("flash");
  }
  setActivePassage(id);
}

function wireHighlightEvents(containerId, side) {
  const container = $(containerId);
  container.addEventListener("mouseover", (e) => {
    const mark = e.target.closest("mark.hl");
    if (mark) setActivePassage(mark.dataset.match);
  });
  container.addEventListener("mouseleave", () => setActivePassage(null));
  container.addEventListener("click", (e) => {
    const mark = e.target.closest("mark.hl");
    if (mark) jumpToPassage(mark.dataset.match, side);
  });
}

// =============================================================================
// Routing: #/upload, #/results, #/compare/<a>/<b>
// =============================================================================

function showView(name) {
  for (const view of ["upload", "results", "compare"]) {
    $(`view-${view}`).hidden = view !== name;
  }
  document.querySelectorAll(".step").forEach((step) => {
    step.classList.toggle("active", step.dataset.step === name);
    if (step.dataset.step === "results") step.classList.toggle("disabled", !state.analysis);
  });
  const titles = { upload: "Upload", results: "Results", compare: "Compare" };
  document.title = `${titles[name]} · Similarity Checker`;
  window.scrollTo(0, 0);
}

/** Make sure results are loaded, restoring them after a page reload. */
async function ensureAnalysis() {
  if (state.analysis) return true;
  const saved = loadSavedResults();
  if (saved && Array.isArray(saved.pairs)) {
    setAnalysis(saved);
    return true;
  }
  const runId = loadRunId();
  if (!runId) return false;
  try {
    setAnalysis(await fetchRun(runId));
    return true;
  } catch (err) {
    clearRun();
    renderNotice($("upload-error"), err.status === 404
      ? "Your previous results have expired (the server was restarted). Please analyze again."
      : err.message);
    return false;
  }
}

async function route() {
  const parts = location.hash.replace(/^#\/?/, "").split("/");
  const page = parts[0] || "upload";

  if (page === "results" || page === "compare") {
    if (!(await ensureAnalysis())) {
      location.replace("#/upload");
      return;
    }
  }
  if (page === "results") {
    showView("results");
  } else if (page === "compare" && parts.length === 3) {
    showView("compare");
    const isId = (s) => /^\d+$/.test(s);
    if (!isId(parts[1]) || !isId(parts[2]) || parts[1] === parts[2]) {
      // A hand-edited or broken link: say so instead of showing the API's message.
      state.compareToken++;
      $("compare-title").textContent = "Comparison";
      $("compare-scores").replaceChildren();
      $("compare-content").hidden = true;
      $("compare-loading").hidden = true;
      renderNotice($("compare-error"), "This comparison link is not valid. Go back to the results and press View on a pair.");
      return;
    }
    showComparison(Number(parts[1]), Number(parts[2]));
  } else {
    showView("upload");
  }
}

// =============================================================================
// Start-up
// =============================================================================

function wireDropzone() {
  const zone = $("dropzone");
  let depth = 0;                                // dragenter/leave fire for children too
  zone.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; zone.classList.add("dragover"); });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; });
  zone.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; zone.classList.remove("dragover"); } });
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    depth = 0;
    zone.classList.remove("dragover");
    addFiles(e.dataTransfer.files);
  });
  // A file dropped outside the zone would otherwise open in the tab.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  $("file-input").addEventListener("change", (e) => {
    addFiles(e.target.files);
    e.target.value = "";                        // allow choosing the same file again
  });
}

function init() {
  wireDropzone();
  $("clear-files").addEventListener("click", () => { state.files = []; refreshFiles(); });
  $("upload-form").addEventListener("input", (e) => {
    if (e.target.matches("input[type=range]")) updateSettingOutputs();
    else if (e.target.id === "top_k") updateUploadState();
  });
  $("reset-settings").addEventListener("click", () => { if (state.defaults) applySettings(state.defaults); });
  $("upload-form").addEventListener("submit", handleSubmit);

  $("search").addEventListener("input", () => { state.visibleRows = PAGE_SIZE; renderRows(); });
  $("show-filtered").addEventListener("change", () => { state.visibleRows = PAGE_SIZE; renderRows(); });
  $("show-more").addEventListener("click", () => { state.visibleRows += PAGE_SIZE; renderRows(); });

  wireHighlightEvents("doc-a-text", "a");
  wireHighlightEvents("doc-b-text", "b");

  window.addEventListener("hashchange", route);
  updateSettingOutputs();
  refreshFiles();
  loadDefaults();
  route();
}

document.addEventListener("DOMContentLoaded", init);
