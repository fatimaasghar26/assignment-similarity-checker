// Rendering helpers. All text from files or the server is inserted with
// textContent (via el()), never innerHTML, so a submission cannot inject HTML.
"use strict";

const PASSAGE_COLOURS = 8;   // .m0 ... .m7 in styles.css

/**
 * Create an element.
 * @param {string} tag
 * @param {Object} [attrs] - class, text, dataset, and any other attributes.
 * @param {...(Node|string|null)} children
 */
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

/** Inline SVG icon from a list of path definitions. */
function icon(paths) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const d of paths) {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    svg.append(path);
  }
  return svg;
}

const ICON_CLOSE = ["M6 6l12 12", "M18 6L6 18"];

/** 1536 -> "1.5 KB". */
function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

/** 0.6785 -> "68%"; null -> "—". */
function pct(value) {
  return value === null || value === undefined ? "—" : `${Math.round(value * 100)}%`;
}

/** Number with thousands separators. */
function num(value) {
  return Number(value).toLocaleString();
}

/**
 * Colour level of a final score: red at or above the suspicious threshold,
 * orange from half of it, green below.
 * @returns {"high"|"medium"|"low"}
 */
function scoreLevel(score, suspiciousThreshold) {
  if (score >= suspiciousThreshold) return "high";
  if (score >= suspiciousThreshold / 2) return "medium";
  return "low";
}

/** Lower-case extension of a file name ("Essay.PDF" -> "pdf"). */
function extensionOf(name) {
  const dot = name.lastIndexOf(".");
  return dot === -1 ? "" : name.slice(dot + 1).toLowerCase();
}

// ---- upload view -------------------------------------------------------------

/**
 * Show the chosen files with type badge, size and a remove button.
 * @param {HTMLElement} list
 * @param {File[]} files
 * @param {function(number): void} onRemove - Called with the file's index.
 * @param {number} [maxBytes] - Files larger than this are marked as too big.
 */
function renderFileList(list, files, onRemove, maxBytes = Infinity) {
  list.replaceChildren(...files.map((file, index) => {
    const ext = extensionOf(file.name);
    const tooBig = file.size > maxBytes;
    return el("li", { class: tooBig ? "file-item too-big" : "file-item" },
      el("span", { class: `file-type ${ext}`, text: ext || "?" }),
      el("span", { class: "file-name", text: file.name, title: file.name }),
      el("span", { class: "file-size", text: tooBig ? `${formatBytes(file.size)}, too big` : formatBytes(file.size) }),
      el("button", {
        type: "button", class: "icon-btn", "aria-label": `Remove ${file.name}`,
        onclick: () => onRemove(index),
      }, icon(ICON_CLOSE)));
  }));
}

/**
 * Show a message, optionally with a list of per-file problems.
 * @param {HTMLElement} box
 * @param {string|null} message - null hides the box.
 * @param {{file: string, error: string}[]} [details]
 */
function renderNotice(box, message, details = []) {
  if (!message) {
    box.hidden = true;
    box.replaceChildren();
    return;
  }
  box.replaceChildren(el("strong", { text: message }));
  if (details.length) {
    box.append(el("ul", {}, ...details.map((d) =>
      el("li", {}, el("strong", { text: `${d.file}: ` }), d.error))));
  }
  box.hidden = false;
}

/**
 * Put a button into (or out of) its loading state.
 * @param {HTMLButtonElement} button
 * @param {boolean} loading
 * @param {string} label - Text to show on the button.
 */
function setButtonLoading(button, loading, label) {
  button.classList.toggle("loading", loading);
  button.querySelector(".btn-label").textContent = label;
  button.setAttribute("aria-busy", String(loading));
}

// ---- results view -------------------------------------------------------------

/** The four summary cards above the table. */
function renderStats(container, data) {
  const s = data.stats;
  const card = (value, label, extraClass = "") =>
    el("div", { class: `card stat ${extraClass}` },
      el("div", { class: "stat-value", text: value }),
      el("div", { class: "stat-label", text: label }));
  container.replaceChildren(
    card(num(s.documents), "submissions"),
    card(num(s.pairs), "pairs compared"),
    card(num(s.suspicious), "flagged as suspicious", s.suspicious ? "alert" : ""),
    card(num(s.groups ?? 0), s.groups === 1 ? "copy group" : "copy groups", s.groups ? "alert" : ""));
}

/**
 * Copy groups (Union-Find components) as clickable cards.
 * @param {HTMLElement} container
 * @param {HTMLElement} summary - Short text next to the heading.
 * @param {Object[]} groups - {group, members: [{id, name}], size, links, max_score}
 * @param {(Object|null)} selected - The group the table is limited to.
 * @param {function(Object): void} onSelect
 */
function renderGroups(container, summary, groups, selected, onSelect) {
  summary.textContent = groups.length
    ? `${groups.length} group${groups.length === 1 ? "" : "s"} · ` +
      `${groups.reduce((n, g) => n + g.size, 0)} students involved`
    : "";
  if (!groups.length) {
    container.replaceChildren(el("p", { class: "muted",
      text: "No copy groups: no pair reached the suspicious threshold." }));
    return;
  }
  container.replaceChildren(...groups.map((g) => {
    const active = selected && selected.group === g.group;
    return el("button", {
      type: "button", class: `group${active ? " active" : ""}`,
      "aria-pressed": String(Boolean(active)),
      onclick: () => onSelect(g),
    },
      el("div", { class: "group-head" },
        el("b", { text: `Group ${g.group}` }),
        el("span", { class: "muted",
          text: `${g.size} students · ${g.links} suspicious pair${g.links === 1 ? "" : "s"} · highest ${pct(g.max_score)}` })),
      el("div", { class: "group-members" },
        ...g.members.map((m) => el("span", { class: "member", text: m.name }))));
  }));
}

/** Colour legend for the final score. */
function renderLegend(container, threshold) {
  container.replaceChildren(
    el("span", { class: "high" }, el("i"), `≥ ${pct(threshold)} suspicious`),
    el("span", { class: "medium" }, el("i"), `${pct(threshold / 2)}–${pct(threshold)}`),
    el("span", { class: "low" }, el("i"), `< ${pct(threshold / 2)}`));
}

/**
 * One table row (a card on phones).
 * @param {Object} pair - Ranked pair from the API.
 * @param {number} threshold - Suspicious threshold.
 * @param {function(Object): void} onView
 */
function renderPairRow(pair, threshold, onView) {
  const s = pair.scores;
  const level = scoreLevel(s.final, threshold);
  const skippedTitle = "LCS skipped: Rabin-Karp score below the filter threshold";
  const sub = (label, value) => el("td", {
    class: "col-sub", dataset: { label },
    title: value === null ? skippedTitle : null,
  }, value === null ? el("span", { class: "skipped", text: "—" }) : pct(value));

  return el("tr", { class: pair.filtered ? "is-filtered" : null },
    el("td", { class: "col-rank" }, el("span", { class: "rank", text: String(pair.rank) })),
    el("td", { class: "col-names", dataset: { rank: String(pair.rank) } },
      el("div", { class: "pair-names" },
        el("span", { text: pair.doc_a.name }),
        el("span", { class: "vs", text: "vs" }),
        el("span", {},
          pair.doc_b.name,
          pair.filtered ? el("span", { class: "tag", text: "filtered", title: skippedTitle }) : null))),
    el("td", { class: "col-final" },
      el("div", { class: "score" },
        el("span", { class: `pill ${level}`, text: pct(s.final) }),
        el("span", { class: "meter", "aria-hidden": "true" },
          el("i", { class: level, style: `width:${Math.max(2, s.final * 100)}%` })))),
    sub("LCS", s.lcs),
    sub("Rabin-Karp", s.rabin_karp),
    el("td", { class: "col-action" },
      el("button", {
        type: "button", class: "btn secondary small",
        "aria-label": `View ${pair.doc_a.name} and ${pair.doc_b.name} side by side`,
        onclick: () => onView(pair),
      }, "View")));
}

// ---- comparison view ------------------------------------------------------------

/** Score chips in the comparison header. */
function renderScoreChips(container, scores, threshold) {
  const chip = (label, value, extra = "") =>
    el("div", { class: `score-chip ${extra}` }, el("b", { text: pct(value) }), el("small", { text: label }));
  container.replaceChildren(
    chip("Final", scores.final, `final ${scoreLevel(scores.final, threshold)}`),
    chip("LCS", scores.lcs),
    chip("Rabin-Karp", scores.rabin_karp));
}

/**
 * Render a document as text with <mark> elements for matched segments.
 * Passage t gets colour class m(t mod 8) in both documents.
 * @param {HTMLElement} container
 * @param {{text: string, match: boolean, match_id: (number|null)}[]} segments
 */
function renderHighlightedText(container, segments) {
  const nodes = segments.map((seg) => {
    if (!seg.match) return document.createTextNode(seg.text);
    return el("mark", {
      class: `hl m${seg.match_id % PASSAGE_COLOURS}`,
      dataset: { match: String(seg.match_id) },
      title: `Passage ${seg.match_id + 1}`,
    }, seg.text);
  });
  container.replaceChildren(...nodes);
  container.scrollTop = 0;
}

/**
 * Chips listing every matching passage, in the passage's colour.
 * @param {HTMLElement} container
 * @param {{a: number[], b: number[], words: number}[]} matches
 * @param {function(number): void} onSelect - Called with the passage id.
 */
function renderPassageChips(container, matches, onSelect) {
  if (!matches.length) {
    container.replaceChildren(el("span", { class: "muted",
      text: "No shared phrases of the chosen length were found." }));
    return;
  }
  container.replaceChildren(...matches.map((m, id) =>
    el("button", {
      type: "button", class: `passage-chip m${id % PASSAGE_COLOURS}`,
      dataset: { match: String(id) },
      onclick: () => onSelect(id),
    }, `#${id + 1} · ${m.words} words`)));
}
