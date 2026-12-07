# Assignment Similarity Checker

Design and Analysis of Algorithms project, COMSATS University Islamabad (Wah Campus), BCS-5B.
Fatima Asghar (FA24-BCS-091) and Saher Irfan (FA24-BCS-189). Instructor: Dr. Kashif Ayyub.

A teacher uploads d student submissions (TXT, DOCX, PDF). The system compares all
d(d−1)/2 pairs, scores each pair, ranks them from most to least suspicious, and
joins suspicious pairs into **copy groups** (students who all copied together),
with the matching passages highlighted. All algorithms are written by hand:
no `difflib`, no plagiarism libraries, no `sorted()` for ranking.

Core algorithms:

| Algorithm | Technique | Used for |
|---|---|---|
| Rabin-Karp (rolling hash) | Hashing | shared phrases, and the fast filter on every pair |
| Longest Common Subsequence | Dynamic programming | order-aware score of the pairs that pass the filter |
| Merge Sort | Divide and conquer | ranking all pairs |
| Union-Find | Disjoint sets (graph components) | copy groups |

A naive phrase matcher is kept only as the baseline for the runtime comparison.

## Project structure

```
assignment-similarity-checker/
├── run.py                  # starts the Flask server locally
├── app.py                  # entry point for Vercel (exposes `app`)
├── vercel.json             # Vercel settings (what to leave out of the deployment)
├── config.py               # default settings (phrase length, weights, thresholds, hash constants)
├── models.py               # dataclasses: Document, PairScores, PairResult, CopyGroup, AnalysisSettings
├── pipeline.py             # orchestration: documents -> filter -> score -> rank -> groups (+ naive baseline)
├── report.py               # results -> JSON, highlight ranges and text segments
├── preprocessing/
│   ├── extractors.py       # TXT / DOCX / PDF -> raw text
│   ├── normalizer.py       # tokenize with offsets, lower-case, strip punctuation, stop words
│   └── stopwords.py        # stop-word list
├── algorithms/
│   ├── hashing.py          # deterministic word hash, polynomial rolling hash
│   ├── naive.py            # brute-force phrase matching (baseline)
│   ├── phrases.py          # window score and passage merging shared by both matchers
│   ├── rabin_karp.py       # shared phrases with a rolling hash; the fast filter
│   ├── lcs.py              # LCS: two-row DP, full table + traceback, Hirschberg
│   └── union_find.py       # disjoint sets: union by rank + path compression
├── ranking/
│   ├── scoring.py          # weighted combined score
│   ├── merge_sort.py       # Merge Sort, O(k log k)
│   ├── ranker.py           # ranks the pairs with Merge Sort
│   └── groups.py           # copy groups from the suspicious pairs (Union-Find)
├── api/
│   ├── app.py              # Flask app factory, serves public/, CORS, size limit
│   ├── errors.py           # JSON error responses
│   ├── routes.py           # /api/analyze, /api/pair, /api/runs/..., /api/health
│   ├── validation.py       # file and settings checks
│   └── storage.py          # in-memory store of analysis runs
├── benchmarks/
│   ├── dataset_generator.py# synthetic datasets with known copied pairs
│   ├── timing.py           # timing helper
│   ├── run_benchmarks.py   # experiments: per-pair length and 10–200 documents
│   └── plots.py            # matplotlib graphs
├── public/                 # the web pages (served by Flask locally, by Vercel's CDN online)
│   ├── index.html          # upload + settings, ranked table, side-by-side view
│   ├── css/styles.css      # responsive layout (web and mobile)
│   └── js/                 # api.js (fetch), ui.js (rendering), main.js (events)
├── tests/                  # pytest tests
├── data/samples/           # 20 sample submissions + ground_truth.csv, for demos
├── data/uploads/           # (git-ignored)
├── results/                # benchmark CSVs, PNG graphs and summary.txt
├── requirements.txt        # what the app needs to run (all Vercel installs)
└── requirements-dev.txt    # + matplotlib, pytest, pyflakes for tests and benchmarks
```

## How to run

You need Python 3.10 or newer (https://www.python.org/downloads/; tick "Add Python to PATH").

```powershell
cd assignment-similarity-checker
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes everything; `requirements.txt` alone is enough
to run the web app, but not the tests or benchmarks.

Use `python -m pip`, not plain `pip`: `pip.exe` stores the folder's absolute
path, so it stops working if the project folder is moved, while `python -m pip`
keeps working. If PowerShell refuses to run `Activate.ps1`, skip activation
and call the environment's Python directly, e.g. `.venv\Scripts\python.exe run.py`.

Start the web app, then open http://localhost:5000:

```powershell
python run.py
```

To open it on a phone, connect the phone to the same Wi-Fi and go to
`http://<your-PC's-IP>:5000` (find the IP with `ipconfig`). Windows may ask
to allow Python through the firewall the first time.

While developing, `python run.py --debug` adds auto-reload and the Flask
debugger. It only listens on this PC, because the debugger can run code.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | `{"status": "ok"}` |
| GET | `/api/defaults` | default settings and upload limits |
| POST | `/api/extract` | files (field `files`) → `{documents: [{name, text}], errors: [{file, error}]}` |
| POST | `/api/analyze` | JSON `{documents: [{name, text}], templates: [...], settings: {...}}` (may be gzip-compressed), or multipart files + form fields → ranked pairs and copy groups |
| GET | `/api/runs/<run_id>` | ranked pairs of an earlier run |
| GET | `/api/pair?a=0&b=3[&run=<run_id>]` | both texts with match ranges and highlight segments (latest run by default) |
| POST | `/api/pair` | the same from the two texts themselves: JSON `{a, b, settings, ignored_phrases}`; needs no stored run |

The web page uploads files to `/api/extract` in batches that each fit the
request limit, then sends only the extracted text to `/api/analyze`. So the
size limit (50 MB locally, 4 MB on Vercel) applies to **each file**, not to the
whole class. Large JSON responses are gzip-compressed.

Settings (form fields, or keys of `settings`): `phrase_length`,
`filter_threshold` (or `threshold`), `suspicious_threshold`, `w_lcs`,
`w_rabin_karp` (rescaled to sum to 1), `top_k`, `remove_stopwords`,
`ignore_common_text`.

**Scores are containment**: the share of the *shorter* document found in the
other, so a short answer copied whole from a longer source scores close to 1.

**Shared text is ignored**: 5-word phrases found in 80% or more of the
submissions (with 5 or more files), or in an optional template file (the
assignment question, a starter file), are removed before comparing. The
analysis returns them as `ignored_phrases` so `POST /api/pair` can remove the
same ones.

Errors are JSON, `{"error": "...", "details": [{"file": ..., "error": ...}]}`:
400 for fewer than 2 files, too many files, unsupported, empty or unreadable
files (all listed at once), or an invalid setting; 413 for an upload over the
size limit; 404 for an unknown run or document id.

CORS is enabled for `localhost` / `127.0.0.1` origins only, so a frontend served
from another local dev server (e.g. VS Code Live Server) can call the API.

## Deploying on Vercel

Live: **https://assignment-similarity-checker-eta.vercel.app**

Vercel finds the Flask `app` in `app.py`, installs `requirements.txt`, serves
`public/` from its CDN and uses Python 3.12 (`.python-version`). To deploy a
new version from this folder (after `vercel login`):

```powershell
vercel deploy --prod
```

`.vercelignore` keeps `.venv`, tests, benchmarks, results and data out of the
upload. Alternatively, import the GitHub repository in the Vercel dashboard
(**Add New → Project**) to redeploy automatically on every push.

How the app behaves differently there:

- **4 MB per file.** Vercel functions reject request bodies over 4.5 MB, so
  the limit drops automatically when the `VERCEL` environment variable is set.
  Files are uploaded in batches that fit and only the extracted text goes to
  the analysis, so a whole class of PDFs works. Set `MAX_UPLOAD_MB` to change it.
- **No shared server memory.** Each request can reach a different server
  instance, so a stored run may be missing when you press **View**. The page
  then sends the two texts to `POST /api/pair` and gets the same result. The
  results and the texts are kept in the browser tab, so reloading works too.
- Benchmarks, tests, results and sample data are left out of the deployed
  function (`vercel.json`), so `matplotlib` and `pytest` are not installed.

Run the tests:

```powershell
pytest
```

Run the benchmarks (CSV files, PNG graphs and `summary.txt` are written to `results/`):

```powershell
python -m benchmarks.run_benchmarks --quick
python -m benchmarks.run_benchmarks
```

The full run takes several minutes. It generates synthetic batches of 10–200
documents (300–800 words, about 20% planted copies disguised with insertions,
deletions and synonym swaps) and times naive matching, Rabin-Karp, LCS and the
full pipeline with and without the Rabin-Karp filter (mean of 3 runs).
It then varies one pair's length from 100 to 5000 words and reports precision
and recall on the planted pairs. Methods that would take longer than `--budget`
seconds are timed on a random sample of pairs and scaled up; those points are
marked as estimated in the CSV files and drawn hollow in the graphs.

Measure accuracy on **real student answers** (the Clough & Stevenson corpus of
plagiarised short answers; download it separately, it is not in this repo):

```powershell
python -m benchmarks.evaluate_real path\to\corpus
```

With the default settings: precision 1.00 and recall 0.75 (41 of 55 copied
answers flagged, no independent answer flagged), AUC 0.96. See
`results/real_corpus_summary.txt`.

Generate a demo batch to upload in the web app:

```powershell
python -m benchmarks.dataset_generator --docs 20 --out data/samples
```

## How data flows from upload to ranked results

1. **Upload**: the browser sends the files to `POST /api/extract` in batches
   (text extraction; PDF hyphenation and page numbers are cleaned up, DOCX
   headers, footers, tables and text boxes are read), then the texts and
   settings to `POST /api/analyze`.
2. **Per document, once** (`pipeline.prepare_batch`, O(L) each):
   tokenize and normalise, recording each word's character offsets →
   hash each word to an integer → rolling hash of every 5-word window →
   remove shared text (template files, and phrases in 80%+ of the submissions).
3. **Every pair: Rabin-Karp filter** (`rabin_karp.rabin_karp_filter`): look up each
   window hash of one document in the other's hash set, O(m + n) per pair. This
   gives the Rabin-Karp score. Pairs below the filter threshold (2%) skip step 4.
4. **Remaining pairs: detailed scoring**:
   - Rabin-Karp again, now verifying each hash hit word by word, gives the shared
     phrases, merged into passages for highlighting (O(m + n) average).
   - LCS measures the ordered overlap with the two-row DP
     (O(m·n) time, O(min(m, n)) space).
5. **Combine and rank**: S = 0.60·LCS + 0.40·Rabin-Karp (weights are adjustable;
   both are containment scores). Pairs with S ≥ 0.30 are flagged. All
   k = d(d−1)/2 pairs are ranked with Merge Sort in O(k log k).
6. **Copy groups**: Union-Find joins the two documents of every flagged pair, so
   students linked by a chain of suspicious pairs form one group,
   O(k·α(d)). The run is stored in memory and the results are returned.
7. **Detail view**: clicking a pair calls `GET /api/pair?a=…&b=…` (or `POST
   /api/pair` with the two texts if the server no longer has the run). The
   matched token spans are mapped back to character ranges through the saved
   offsets and returned as text segments, which the frontend shows with `<mark>`.

Total cost: O(d·L + d²·L + p·L² + k log k + k·α(d)), where p is the number of pairs
that pass the filter. The naive baseline is O(d²·L²·w) (w = phrase length), because it runs
brute-force matching on every pair.

## Complexity summary (two documents of m and n words)

| Method | Time | Space | Role |
|---|---|---|---|
| Naive phrase matching | O(m·n·k) | O(1) extra | Baseline |
| LCS, score only | O(m·n) | O(min(m, n)) | Word order |
| LCS with traceback | O(m·n) | O(m·n) (O(m+n) with Hirschberg) | Detail view |
| Rabin-Karp, all shared phrases | O(m + n) average, O(m·n·k) worst | O(m) hash table | Phrases |
| Rabin-Karp filter (precomputed hashes) | O(m + n) per pair | O(1) extra | Fast filter |
| Shared-text removal | O(d · L) for the whole batch | O(d · L) | Ignore questions / templates |
| Merge Sort ranking | O(k log k) | O(k) | Ranking |
| Union-Find copy groups | O(k · α(d)), α(d) ≤ 4 | O(d) | Copy groups |

## Work division

- **Fatima Asghar**: `public/`, `report.py`, `algorithms/lcs.py`, `ranking/`
- **Saher Irfan**: `preprocessing/`, `algorithms/rabin_karp.py`, `algorithms/hashing.py`,
  `benchmarks/`
- **Both**: `pipeline.py`, `algorithms/naive.py`, `algorithms/union_find.py`, analysis,
  graphs, report
