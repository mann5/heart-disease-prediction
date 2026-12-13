"""Small in-memory sliding-window rate limiter for /predict.

Two limits are checked on every request:

* a per-client limit (default 30 requests per minute, env RATE_LIMIT_PER_MINUTE), and
* a global limit for the whole service (default 300 per minute, env
  RATE_LIMIT_GLOBAL_PER_MINUTE). Nothing a client sends can get around this one, so
  even if a client found a way to appear as many different clients, the total load
  stays bounded.

Memory stays bounded:

* a client's list never holds more timestamps than its limit (rejected requests are
  not stored);
* at most once per window, every client's expired timestamps are dropped and clients
  with nothing left are deleted, so idle clients do not pile up;
* at most `max_clients` clients are tracked. When the table is full, new clients share
  one "overflow" bucket instead of evicting anyone, so an active client's count is never
  reset by cleanup.

The service runs one process, and FastAPI runs sync endpoints in a thread pool, so a
lock guards all state. Setting RATE_LIMIT_PER_MINUTE=0 turns limiting off (used by tests).
"""
import os
import time
from collections import deque
from threading import Lock
from typing import Callable

WINDOW_SECONDS = 60
DEFAULT_MAX_CLIENTS = 10_000
OVERFLOW_KEY = "__overflow__"
# When the table is full, try a cleanup at most this often (seconds), so a flood of
# new clients cannot force a full scan on every request.
FULL_TABLE_SWEEP_INTERVAL = 1.0


class RateLimiter:
    def __init__(
        self,
        limit_per_minute: int | None = None,
        global_limit_per_minute: int | None = None,
        max_clients: int = DEFAULT_MAX_CLIENTS,
        window_seconds: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        if limit_per_minute is None:
            limit_per_minute = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
        if global_limit_per_minute is None:
            global_limit_per_minute = int(os.getenv("RATE_LIMIT_GLOBAL_PER_MINUTE", "300"))
        self.limit = limit_per_minute
        self.global_limit = global_limit_per_minute
        self.max_clients = max_clients
        self.window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque] = {}
        self._global_hits: deque = deque()
        self._lock = Lock()
        self._last_sweep = clock()
        self._last_full_sweep = float("-inf")

    def tracked_clients(self) -> int:
        """Number of client buckets currently held in memory (for tests and monitoring)."""
        with self._lock:
            return len(self._hits)

    def _expire(self, hits: deque, now: float) -> None:
        while hits and now - hits[0] >= self.window:
            hits.popleft()

    def _sweep(self, now: float) -> None:
        """Drop expired timestamps for every client and forget clients with none left."""
        for key in list(self._hits):
            hits = self._hits[key]
            self._expire(hits, now)
            if not hits:
                del self._hits[key]
        self._last_sweep = now

    def _retry_after(self, hits: deque, now: float) -> int:
        return max(1, int(self.window - (now - hits[0])) + 1)

    def check(self, client_id: str) -> int:
        """Record one request. Return 0 if it is allowed, else the seconds to wait."""
        if self.limit <= 0:
            return 0
        now = self._clock()
        with self._lock:
            if now - self._last_sweep >= self.window:
                self._sweep(now)

            key = client_id
            if key not in self._hits and len(self._hits) >= self.max_clients:
                if now - self._last_full_sweep >= FULL_TABLE_SWEEP_INTERVAL:
                    self._last_full_sweep = now
                    self._sweep(now)
                if len(self._hits) >= self.max_clients:
                    key = OVERFLOW_KEY  # table still full: share one bucket, evict nobody

            hits = self._hits.get(key)
            if hits is not None:
                self._expire(hits, now)
                if len(hits) >= self.limit:
                    return self._retry_after(hits, now)

            if self.global_limit > 0:
                self._expire(self._global_hits, now)
                if len(self._global_hits) >= self.global_limit:
                    return self._retry_after(self._global_hits, now)
                self._global_hits.append(now)

            if hits is None:
                hits = self._hits[key] = deque()
            hits.append(now)
            return 0
