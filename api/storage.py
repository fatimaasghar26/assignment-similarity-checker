"""In-memory store of analysis runs, so the detail view can reuse documents.

Runs are lost on server restart, which is fine for a single-teacher demo.
Once max_runs are stored, the oldest run is evicted (documents keep their
full text, so this bounds memory use).
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict

from models import AnalysisResult


class RunStore:
    """Thread-safe store of AnalysisResult objects keyed by a random run id.

    The Flask dev server handles requests in threads, so access is locked.
    """

    def __init__(self, max_runs: int) -> None:
        self._max_runs = max_runs
        self._runs: OrderedDict[str, AnalysisResult] = OrderedDict()
        self._lock = threading.Lock()

    def save(self, analysis: AnalysisResult) -> str:
        """Store a run under a new id and return the id. Time O(1)."""
        run_id = uuid.uuid4().hex
        with self._lock:
            self._runs[run_id] = analysis
            while len(self._runs) > self._max_runs:
                self._runs.popitem(last=False)          # evict the oldest
        return run_id

    def get(self, run_id: str) -> AnalysisResult | None:
        """The run, or None if the id is unknown or was evicted. Time O(1)."""
        with self._lock:
            return self._runs.get(run_id)

    def latest(self) -> tuple[str, AnalysisResult] | None:
        """(id, run) of the most recent run, or None. Time O(1)."""
        with self._lock:
            if not self._runs:
                return None
            run_id = next(reversed(self._runs))
            return run_id, self._runs[run_id]

    def __len__(self) -> int:
        with self._lock:
            return len(self._runs)
