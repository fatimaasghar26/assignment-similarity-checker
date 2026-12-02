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

# ---- Hashing (shared by Rabin-Karp and n-gram fingerprints) --------------
# Polynomial rolling hash: h = sum(code_i * BASE^(k-1-i)) mod MOD.
# MOD is the Mersenne prime 2^61 - 1, which makes collisions very unlikely.
HASH_BASE = 1_000_003
HASH_MOD = (1 << 61) - 1

# ---- Algorithm parameters -----------------------------------------------
NGRAM_SIZE = 3            # words per n-gram for the Jaccard filter
PHRASE_LENGTH = 5         # minimum shared phrase (in words) for Rabin-Karp
FILTER_THRESHOLD = 0.05   # pairs with Jaccard below this skip LCS / Rabin-Karp
SUSPICIOUS_THRESHOLD = 0.50  # combined score at or above this is flagged

# Weights of the combined score; they must sum to 1.0.
WEIGHTS = {
    "lcs": 0.40,
    "rabin_karp": 0.35,
    "jaccard": 0.25,
}

RANKING_METHOD = "merge"  # "merge" (Merge Sort) or "heap" (max-heap)

# LCS traceback needs the full (m+1) x (n+1) table. Above this many cells the
# detail view falls back to Hirschberg's linear-space algorithm.
LCS_MAX_TABLE_CELLS = 4_000_000
