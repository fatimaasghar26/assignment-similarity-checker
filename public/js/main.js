// App state, routing and event wiring.
"use strict";

const $ = (id) => document.getElementById(id);

const PAGE_SIZE = 100;            // results rows rendered at a time
const RUN_KEY = "similarity-checker:run";
const RESULTS_KEY = "similarity-checker:results";
const TEXTS_KEY = "similarity-checker:texts";

const state = {
  files: [],                       // File objects chosen for upload
  templates: [],                   // optional question / starter files whose text is ignored
  limits: { max_upload_mb: 50, min_documents: 2, max_documents: 200,
            allowed_extensions: ["docx", "pdf", "txt"] },
  defaults: null,                  // settings from /api/defaults
  analysis: null,                  // response of /api/analyze or /api/runs/<id>
  // What the current analysis was run on: document id i = analyzedTexts[i]
  // ({name, text}). Needed to re-send a pair when the server no longer has
  // the run (Vercel); kept in the tab, so it also works after a reload.
  analyzedTexts: [],
  analyzedSettings: null,
  visibleRows: PAGE_SIZE,
  compareToken: 0,                 // ignores responses of outdated pair requests
  group: null,                     // copy group the results table is limited to
};

// ---- small storage wrapper (may be blocked in private mode) -----------------
// The results JSON and the extracted texts are kept for this tab, so reloading
// the results or a comparison works even when the server has forgotten the run
// (a restart, or a different Vercel instance). Storage holds about 5 MB; if the
// results do not fit, only the run id is kept and the server is asked for them.

function trySave(key, value) {
  try { sessionStorage.setItem(key, value); return true; }
  catch { try { sessionStorage.removeItem(key); } catch { /* ignore */ } return false; }
}
function tryLoad(key) {
  try { return JSON.parse(sessionStorage.getItem(key) || "null"); } catch { return null; }
}
function saveRun(data) {
  trySave(RUN_KEY, JSON.stringify(data.run_id));
  trySave(RESULTS_KEY, JSON.stringify(data));
}
function saveTexts() {
  trySave(TEXTS_KEY, JSON.stringify({ texts: state.analyzedTexts, settings: state.analyzedSettings }));
}
function loadRunId() { return tryLoad(RUN_KEY); }
function loadSavedResults() { return tryLoad(RESULTS_KEY); }
function clearRun() {
  try { [RUN_KEY, RESULTS_KEY, TEXTS_KEY].forEach((k) => sessionStorage.removeItem(k)); } catch { /* ignore */ }
}

// =============================================================================
// Settings
// =============================================================================

const WEIGHT_FIELDS = ["w_lcs", "w_rabin_karp"];

/** Weights as fractions that sum to 1 (all zero -> null). */
function normalisedWeights() {
  const raw = WEIGHT_FIELDS.map((name) => Number($(name).value));
  const total = raw.reduce((a, b) => a + b, 0);
  return total > 0 ? raw.map((v) => v / total) : null;
}

/** Refresh every slider's printed value and the weight bar. */
function updateSettingOutputs() {
  const words = (v) => `${v} ${Number(v) === 1 ? "word" : "words"}`;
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
  const weights = normalisedWeights() || [0, 0];
  return {
    phrase_length: $("phrase_length").value,
    filter_threshold: $("filter_threshold").value,
    suspicious_threshold: $("suspicious_threshold").value,
    w_lcs: weights[0].toFixed(4),
    w_rabin_karp: weights[1].toFixed(4),
    top_k: $("top_k").value.trim(),
    remove_stopwords: $("remove_stopwords").checked ? "true" : "false",
    ignore_common_text: $("ignore_common_text").checked ? "true" : "false",
  };
}

/** Put default settings into the form. */
function applySettings(s) {
  $("phrase_length").value = s.phrase_length;
  $("filter_threshold").value = s.filter_threshold;
  $("suspicious_threshold").value = s.suspicious_threshold;
  $("w_lcs").value = Math.round(s.weights.lcs * 100);
  $("w_rabin_karp").value = Math.round(s.weights.rabin_karp * 100);
  $("top_k").value = s.top ?? "";
  $("remove_stopwords").checked = s.remove_stopwords;
  $("ignore_common_text").checked = s.ignore_common_text !== false;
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
      `at least ${state.limits.min_documents} files · up to ${state.limits.max_upload_mb} MB per file`;
    refreshFiles();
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

const maxFileBytes = () => state.limits.max_upload_mb * 1024 * 1024 * BATCH_FILL;

function refreshFiles() {
  renderFileList($("file-list"), state.files, removeFile, maxFileBytes());
  const total = state.files.reduce((sum, f) => sum + f.size, 0);
  $("file-toolbar").hidden = state.files.length === 0;
  $("file-summary").textContent =
    `${state.files.length} file${state.files.length === 1 ? "" : "s"} · ${formatBytes(total)}`;
  renderFileList($("template-list"), state.templates, removeTemplate, maxFileBytes());
  $("clear-templates").hidden = state.templates.length === 0;
  updateUploadState();
}

/** Accept only supported, non-empty template files. */
function setTemplates(fileList) {
  state.templates = [...fileList].filter((f) =>
    state.limits.allowed_extensions.includes(extensionOf(f.name)) && f.size > 0);
  refreshFiles();
}

function removeTemplate(index) {
  state.templates.splice(index, 1);
  if (!state.templates.length) $("template-input").value = "";
  refreshFiles();
}

/** Enable the Analyze button only when the batch can be sent; explain why not. */
function updateUploadState() {
  const n = state.files.length;
  const { min_documents: min, max_documents: max, max_upload_mb: maxMb } = state.limits;
  const tooBig = [...state.files, ...state.templates].find((f) => f.size > maxFileBytes());
  let problem = null;
  if (n === 0) problem = `Add at least ${min} files to start.`;
  else if (n < min) problem = `Add at least ${min - n} more file${min - n === 1 ? "" : "s"}.`;
  else if (n > max) problem = `Too many files: ${n} (the limit is ${max}).`;
  else if (tooBig) problem = `${tooBig.name} is ${formatBytes(tooBig.size)}; each file must be under ${maxMb} MB. Save it as a smaller PDF or as DOCX.`;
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
  setButtonLoading(button, true, "Reading files…");
  document.querySelectorAll("#upload-form input, #upload-form select, #upload-form button:not(#analyze-button)")
    .forEach((c) => { c.disabled = true; });

  try {
    const settings = readSettings();
    const limit = state.limits.max_upload_mb * 1024 * 1024;
    // 1. Text out of every file, in batches that fit the server's request limit.
    const files = [...state.files, ...state.templates];
    const extracted = await extractFiles(files, limit, (sent, total) => {
      setButtonLoading(button, true, `Reading files ${Math.round((sent / Math.max(total, 1)) * 100)}%`);
    });
    if (extracted.errors.length) {
      throw new ApiError(`${extracted.errors.length} file(s) could not be used.`, 400, extracted.errors);
    }
    const documents = extracted.documents.slice(0, state.files.length);
    const templates = extracted.documents.slice(state.files.length);
    // 2. Compare the texts.
    setButtonLoading(button, true, "Analyzing…");
    const data = await analyzeTexts(documents, templates, settings);
    state.analyzedTexts = documents;
    state.analyzedSettings = settings;
    setAnalysis(data);
    saveTexts();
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
  state.group = null;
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
  const members = state.group ? new Set(state.group.members.map((m) => m.id)) : null;
  return state.analysis.pairs.filter((p) =>
    (showFiltered || !p.filtered) &&
    (!members || (members.has(p.doc_a.id) && members.has(p.doc_b.id))) &&
    (!query || p.doc_a.name.toLowerCase().includes(query) || p.doc_b.name.toLowerCase().includes(query)));
}

function renderResults() {
  const data = state.analysis;
  if (!data) return;
  const s = data.settings;
  const ms = data.stats.total_ms;
  const skipped = data.stats.pairs ? Math.round((data.stats.filtered / data.stats.pairs) * 100) : 0;
  const duration = ms < 1000 ? `${Math.max(1, Math.round(ms))} ms` : `${(ms / 1000).toFixed(1)} s`;
  $("results-lead").textContent =
    `${num(data.stats.documents)} submissions · ${num(data.stats.pairs)} pairs · ` +
    `analysed in ${duration} · ${skipped}% of pairs skipped LCS · ranked with Merge Sort` +
    (s.top ? ` · top ${s.top} shown` : "");
  renderStats($("stats"), data);
  renderGroups($("groups"), $("groups-summary"), data.groups || [], state.group, selectGroup);
  renderLegend($("legend"), s.suspicious_threshold);
  renderRows();
}

/** Show only the pairs inside one copy group (null shows every pair again). */
function selectGroup(group) {
  state.group = group && (!state.group || state.group.group !== group.group) ? group : null;
  state.visibleRows = PAGE_SIZE;
  renderGroups($("groups"), $("groups-summary"), state.analysis.groups || [], state.group, selectGroup);
  renderRows();
  if (state.group) $("results-body").closest(".table-card").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderRows() {
  const pairs = filteredPairs();
  const shown = pairs.slice(0, state.visibleRows);
  const threshold = state.analysis.settings.suspicious_threshold;
  $("results-body").replaceChildren(...shown.map((p) => renderPairRow(p, threshold, openPair)));
  $("group-filter").hidden = !state.group;
  if (state.group) {
    $("group-filter-label").textContent =
      `Group ${state.group.group} only (${state.group.size} students)`;
  }
  $("results-empty").hidden = pairs.length > 0;
  if (!pairs.length) {
    $("results-empty").textContent = $("search").value.trim()
      ? "No pairs match your search."
      : "Every pair skipped LCS. Tick “Show pairs that skipped LCS” to see them.";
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
 * otherwise by sending the two texts again (stateless) together with the
 * shared text the analysis ignored, so the scores match the ranking.
 */
async function loadPairDetail(data, aId, bId) {
  const docA = state.analyzedTexts[aId];
  const docB = state.analyzedTexts[bId];
  try {
    return await fetchPairDetail(data.run_id, aId, bId);
  } catch (err) {
    if (err.status !== 404) throw err;
    if (docA && docB) {
      return postPairDetail(docA, docB, state.analyzedSettings || {}, data.ignored_phrases);
    }
    if (!state.analyzedTexts.length) {
      throw new Error("The server no longer has these results, and this browser tab could not " +
                      "keep the texts (they were too large to store). Run the analysis again to compare pairs.");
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
  const savedTexts = tryLoad(TEXTS_KEY);
  if (savedTexts && Array.isArray(savedTexts.texts)) {
    state.analyzedTexts = savedTexts.texts;
    state.analyzedSettings = savedTexts.settings;
  }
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

// ---- light / dark theme -------------------------------------------------------
// The inline script in index.html sets data-theme before the page is drawn.
// Until the user clicks the button the site follows the system setting; after
// that their choice is saved in localStorage and kept on every visit.

const THEME_KEY = "similarity-checker:theme";
const systemDark = window.matchMedia("(prefers-color-scheme: dark)");

function savedTheme() {
  try {
    const theme = localStorage.getItem(THEME_KEY);
    return theme === "light" || theme === "dark" ? theme : null;
  } catch { return null; }
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
  const button = $("theme-toggle");
  button.setAttribute("aria-label", label);
  button.title = label;
}

function wireThemeToggle() {
  applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light");
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    try { localStorage.setItem(THEME_KEY, next); } catch { /* not saved, still applied */ }
    applyTheme(next);
  });
  systemDark.addEventListener("change", (e) => {
    if (!savedTheme()) applyTheme(e.matches ? "dark" : "light");
  });
}

function init() {
  wireThemeToggle();
  wireDropzone();
  $("clear-files").addEventListener("click", () => { state.files = []; refreshFiles(); });
  $("template-input").addEventListener("change", (e) => setTemplates(e.target.files));
  $("clear-templates").addEventListener("click", () => {
    state.templates = [];
    $("template-input").value = "";
    refreshFiles();
  });
  $("upload-form").addEventListener("input", (e) => {
    if (e.target.matches("input[type=range]")) updateSettingOutputs();
    else if (e.target.id === "top_k") updateUploadState();
  });
  $("reset-settings").addEventListener("click", () => { if (state.defaults) applySettings(state.defaults); });
  $("upload-form").addEventListener("submit", handleSubmit);

  $("search").addEventListener("input", () => { state.visibleRows = PAGE_SIZE; renderRows(); });
  $("show-filtered").addEventListener("change", () => { state.visibleRows = PAGE_SIZE; renderRows(); });
  $("show-more").addEventListener("click", () => { state.visibleRows += PAGE_SIZE; renderRows(); });
  $("clear-group").addEventListener("click", () => selectGroup(null));

  wireHighlightEvents("doc-a-text", "a");
  wireHighlightEvents("doc-b-text", "b");

  window.addEventListener("hashchange", route);
  updateSettingOutputs();
  refreshFiles();
  loadDefaults();
  route();
}

document.addEventListener("DOMContentLoaded", init);
