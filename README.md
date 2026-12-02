# Assignment Similarity Checker

Design and Analysis of Algorithms project, COMSATS University Islamabad (Wah Campus), BCS-5B.
Fatima Asghar (FA24-BCS-091) and Saher Irfan (FA24-BCS-189). Instructor: Dr. Kashif Ayyub.

A teacher uploads d student submissions (TXT, DOCX, PDF). The system compares all
d(d−1)/2 pairs, scores each pair, and ranks them from most to least suspicious,
with the matching passages highlighted. All similarity algorithms are written by
hand: no `difflib`, no plagiarism libraries, no `sorted()` or `heapq` for ranking.

## Project structure

```
assignment-similarity-checker/
├── run.py                  # starts the Flask server locally
├── app.py                  # entry point for Vercel (exposes `app`)
├── vercel.json             # Vercel settings (what to leave out of the deployment)
├── config.py               # default settings (n-gram size, weights, thresholds, hash constants)
├── models.py               # dataclasses: Document, MatchSpan, PairScores, PairResult, AnalysisSettings
├── pipeline.py             # orchestration: documents -> filter -> score -> rank (+ naive baseline)
├── report.py               # results -> JSON, highlight ranges and text segments
├── preprocessing/
│   ├── extractors.py       # TXT / DOCX / PDF -> raw text
│   ├── normalizer.py       # tokenize with offsets, lower-case, strip punctuation, stop words
│   └── stopwords.py        # stop-word list
├── algorithms/
│   ├── hashing.py          # deterministic word hash, polynomial rolling hash
│   ├── naive.py            # brute-force phrase matching and Jaccard (baseline)
│   ├── phrases.py          # window score and passage merging shared by both matchers
│   ├── rabin_karp.py       # shared phrases with a rolling hash, merged into passages
│   ├── ngram.py            # n-gram fingerprints + Jaccard similarity (fast filter)
│   └── lcs.py              # LCS: two-row DP, full table + traceback, Hirschberg
├── ranking/
│   ├── scoring.py          # weighted combined score
│   ├── merge_sort.py       # Merge Sort, O(k log k)
│   ├── max_heap.py         # max-heap, heap sort, top-t
│   └── ranker.py           # picks the ranking method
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
| POST | `/api/analyze` | upload files (field `files`, 2–200 files, 50 MB total locally, 4 MB on Vercel) + settings → ranked pairs |
| GET | `/api/runs/<run_id>` | ranked pairs of an earlier run |
| GET | `/api/pair?a=0&b=3[&run=<run_id>]` | both texts with match ranges and highlight segments (latest run by default) |
| POST | `/api/pair` | the same, computed from two uploaded files (field `files`) + the same settings; needs no stored run |

Optional settings for `/api/analyze` (form fields): `ngram_size`, `phrase_length`,
`filter_threshold` (or `threshold`), `suspicious_threshold`, `w_lcs`,
`w_rabin_karp`, `w_jaccard` (rescaled to sum to 1), `top_k`, `ranking_method`
(`merge` or `heap`), `remove_stopwords`.

Errors are JSON, `{"error": "...", "details": [{"file": ..., "error": ...}]}`:
400 for fewer than 2 files, too many files, unsupported, empty or unreadable
files (all listed at once), or an invalid setting; 413 for an upload over the
size limit; 404 for an unknown run or document id.

CORS is enabled for `localhost` / `127.0.0.1` origins only, so a frontend served
from another local dev server (e.g. VS Code Live Server) can call the API.

## Deploying on Vercel

Live: **https://assignment-similarity-checker-xi.vercel.app**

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

- **Upload limit 4 MB per analysis.** Vercel functions reject request bodies
  over 4.5 MB, so the limit drops automatically when the `VERCEL` environment
  variable is set. Plain-text batches fit easily; for larger PDF batches run
  the app locally. Set the `MAX_UPLOAD_MB` environment variable to change it.
- **No shared server memory.** Each request can reach a different server
  instance, so a stored run may be missing when you press **View**. The page
  then sends the two files to `POST /api/pair` and gets the same result. The
  results page is also kept in the browser tab, so reloading it works. After a
  reload the uploaded files themselves are gone, so viewing a pair may ask you
  to analyze again.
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
deletions and synonym swaps) and times naive matching, Rabin-Karp, n-gram
Jaccard, LCS and the full pipeline with and without the filter (mean of 3 runs).
It then varies one pair's length from 100 to 5000 words and reports precision
and recall on the planted pairs. Methods that would take longer than `--budget`
seconds are timed on a random sample of pairs and scaled up; those points are
marked as estimated in the CSV files and drawn hollow in the graphs.

Generate a demo batch to upload in the web app:

```powershell
python -m benchmarks.dataset_generator --docs 20 --out data/samples
```

## How data flows from upload to ranked results

1. **Upload**: the browser sends the files and settings to `POST /api/analyze`.
   `api/validation.py` checks the file types and the settings.
2. **Per document, once** (`pipeline.load_document`, O(L) each):
   extract text → tokenize and normalise, recording each word's character offsets →
   hash each word to an integer → build the set of hashed word n-grams.
3. **Every pair: fast filter** (`ngram.jaccard_similarity`): compare the two n-gram
   sets, which costs O(L) per pair instead of a pass over both texts. Pairs below the
   filter threshold are kept but skip step 4.
4. **Remaining pairs: detailed scoring**:
   - Rabin-Karp finds the shared k-word phrases, then merges them into passages
     (O(m + n) average).
   - LCS measures the ordered overlap with the two-row DP
     (O(m·n) time, O(min(m, n)) space).
5. **Combine and rank**: S = 0.40·LCS + 0.35·Rabin-Karp + 0.25·Jaccard (weights are
   adjustable). All k = d(d−1)/2 pairs are ranked with Merge Sort or the max-heap in
   O(k log k). The run is stored in memory and the ranked table is returned.
6. **Detail view**: clicking a pair calls `GET /api/runs/<id>/pairs/<a>/<b>`. The
   matched token spans are mapped back to character ranges through the saved offsets
   and returned as text segments, which the frontend shows with `<mark>`.

Total cost: O(d·L + d²·L + p·L² + k log k), where p is the number of pairs that pass
the filter. The naive baseline is O(d²·L²·w) (w = phrase length), because it runs
brute-force matching on every pair.

## Complexity summary (two documents of m and n words)

| Method | Time | Space | Role |
|---|---|---|---|
| Naive phrase matching | O(m·n·k) | O(1) extra | Baseline |
| LCS, score only | O(m·n) | O(min(m, n)) | Word order |
| LCS with traceback | O(m·n) | O(m·n) (O(m+n) with Hirschberg) | Detail view |
| Rabin-Karp, all shared phrases | O(m + n) average, O(m·n·k) worst | O(m) hash table | Phrases |
| N-gram Jaccard | O(m + n) to build, O(min) to compare | O(m + n) | Fast filter |
| Merge Sort / heap ranking | O(k log k) | O(k) | Ranking |

## Work division

- **Fatima Asghar**: `frontend/`, `report.py`, `algorithms/lcs.py`, `ranking/`
- **Saher Irfan**: `preprocessing/`, `algorithms/rabin_karp.py`, `algorithms/ngram.py`,
  `algorithms/hashing.py`, `benchmarks/`
- **Both**: `pipeline.py`, `algorithms/naive.py`, analysis, graphs, report
