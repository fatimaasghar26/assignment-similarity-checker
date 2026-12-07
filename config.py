"""Project-wide default settings.

Every value here can be overridden per request from the frontend settings panel
(see api/validation.py -> parse_settings).
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# The web pages live in public/ because Vercel serves that folder from its CDN.
# Locally, Flask serves the same folder (api/app.py).
FRONTEND_DIR = BASE_DIR / "public"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
RESULTS_DIR = BASE_DIR / "results"

# Vercel sets VERCEL=1 in every deployment.
ON_VERCEL = os.environ.get("VERCEL") == "1"

# ---- Uploads -------------------------------------------------------------
ALLOWED_EXTENSIONS = {"txt", "docx", "pdf"}
# Total size of one upload request. Vercel functions reject request bodies over
# 4.5 MB, so the default there is 4 MB (leaving room for the form's own
# overhead); locally it is 50 MB. The MAX_UPLOAD_MB environment variable
# overrides both.
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", 4 if ON_VERCEL else 50))
MAX_DOCUMENTS = 200
MIN_DOCUMENTS = 2

# ---- API -----------------------------------------------------------------
MAX_STORED_RUNS = 10        # analysis runs kept in memory for the detail view

# CORS: browser pages served from these origins may call the API. Only local
# addresses, for testing the frontend from another dev server (e.g. VS Code
# Live Server on port 5500). "null" is the origin of a page opened as a file.
CORS_ORIGIN_PATTERN = r"^(https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?|null)$"

# ---- Preprocessing -------------------------------------------------------
REMOVE_STOPWORDS = True

# ---- Hashing (Rabin-Karp window hashes) ------------------------------------
# Polynomial rolling hash: h = sum(code_i * BASE^(k-1-i)) mod MOD.
# MOD is the Mersenne prime 2^61 - 1, which makes collisions very unlikely.
HASH_BASE = 1_000_003
HASH_MOD = (1 << 61) - 1

# ---- Algorithm parameters -----------------------------------------------
PHRASE_LENGTH = 5         # words per Rabin-Karp window (shortest shared phrase)
# Rabin-Karp is run on every pair first. Pairs whose Rabin-Karp score is below
# this skip LCS, the O(m * n) dynamic programming step. Tuned on real student
# answers: 0.02 skips every independent answer and keeps 47 of 55 copies.
FILTER_THRESHOLD = 0.02
# Combined score at or above this is flagged. Tuned on real student answers
# (Clough & Stevenson corpus, 95 answers to 5 questions): independent answers
# scored at most 0.265, so 0.30 flags no independent pair and still catches
# 75% of the copied ones (the old 0.50 caught 19%). The ranking order does
# not depend on this value; it only decides what is marked "suspicious".
SUSPICIOUS_THRESHOLD = 0.30

# Scores are containment (share of the SHORTER document found in the other).
# A document shorter than this many words (after stop words are removed) is
# scored as if it had this many, so a few common words cannot look like a
# complete copy.
CONTAINMENT_MIN_WORDS = 20

# Shared text: phrases (PHRASE_LENGTH-word windows) found in at least COMMON_TEXT_SHARE of the
# submissions (the assignment question, a course name in every header) are
# ignored when comparing, once a batch has COMMON_TEXT_MIN_DOCS or more files.
IGNORE_COMMON_TEXT = True
COMMON_TEXT_SHARE = 0.8
COMMON_TEXT_MIN_DOCS = 5

# Weights of the combined score; they must sum to 1.0. LCS gets more weight
# because it still sees a copy after words are changed or added.
WEIGHTS = {
    "lcs": 0.60,
    "rabin_karp": 0.40,
}

# LCS traceback needs the full (m+1) x (n+1) table. Above this many cells the
# detail view falls back to Hirschberg's linear-space algorithm.
LCS_MAX_TABLE_CELLS = 4_000_000
