"""A tiny in-memory, per-client rate limiter for POST /predict.

Good enough for a single-instance free deployment: no extra dependency, no external store.
Limits are per client IP over a sliding 60-second window. Set RATE_LIMIT_PER_MINUTE=0 to disable.
"""
import os
import time
from collections import defaultdict, deque
from threading import Lock

WINDOW_SECONDS = 60


class RateLimiter:
    def __init__(self, limit_per_minute: int | None = None):
        if limit_per_minute is None:
            limit_per_minute = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
        self.limit = limit_per_minute
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    def check(self, client_id: str) -> int:
        """Record a request. Return 0 if allowed, else seconds until the client may retry."""
        if self.limit <= 0:
            return 0
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client_id]
            while hits and now - hits[0] >= WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(1, int(WINDOW_SECONDS - (now - hits[0])) + 1)
            hits.append(now)
            if len(self._hits) > 10_000:  # keep memory bounded
                self._hits = defaultdict(deque, {k: v for k, v in self._hits.items() if v})
            return 0
