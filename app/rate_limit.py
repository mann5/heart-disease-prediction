"""Small in-memory sliding-window rate limiter for /predict.

Two independent limits:

* a per-client limit (default 30 requests per minute, env RATE_LIMIT_PER_MINUTE), and
* a global limit for the whole service (default 300 per minute, env
  RATE_LIMIT_GLOBAL_PER_MINUTE). Nothing a client sends can get around this one, so
  even if a client found a way to appear as many different clients, the total load
  stays bounded.

Each limit is turned off by setting it to 0, without affecting the other. Negative
values are rejected at startup. The tests set both to 0.

Memory stays bounded:

* a client's list never holds more timestamps than its limit (rejected requests are
  not stored), and the global list never holds more than the global limit;
* at most once per window, every client's expired timestamps are dropped and clients
  with nothing left are deleted, so idle clients do not pile up;
* the client table never holds more than `max_clients` entries, the shared "overflow"
  bucket included: `max_clients - 1` individual clients plus one overflow bucket. When
  the table is full, new clients share the overflow bucket instead of evicting anyone,
  so an active client's count is never reset by cleanup.

The service runs one process, and FastAPI runs sync endpoints in a thread pool, so a
lock guards all state.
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


def _limit(value: int | None, env: str, default: str) -> int:
    if value is None:
        value = int(os.getenv(env, default))
    if value < 0:
        raise ValueError(f"{env} must be 0 (off) or a positive number, got {value}")
    return value


class RateLimiter:
    def __init__(
        self,
        limit_per_minute: int | None = None,
        global_limit_per_minute: int | None = None,
        max_clients: int = DEFAULT_MAX_CLIENTS,
        window_seconds: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_clients < 2:
            raise ValueError("max_clients must be at least 2 (one client plus the overflow bucket)")
        self.limit = _limit(limit_per_minute, "RATE_LIMIT_PER_MINUTE", "30")
        self.global_limit = _limit(global_limit_per_minute, "RATE_LIMIT_GLOBAL_PER_MINUTE", "300")
        self.max_clients = max_clients
        self.window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque] = {}
        self._global_hits: deque = deque()
        self._lock = Lock()
        self._last_sweep = clock()
        self._last_full_sweep = float("-inf")

    def tracked_clients(self) -> int:
        """Entries in the client table, overflow bucket included (for tests and monitoring)."""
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

    def _individual_clients(self) -> int:
        return len(self._hits) - (OVERFLOW_KEY in self._hits)

    def _retry_after(self, hits: deque, now: float) -> int:
        return max(1, int(self.window - (now - hits[0])) + 1)

    def _bucket_key(self, client_id: str, now: float) -> str:
        """The client's own bucket, or the shared overflow bucket if the table is full."""
        if client_id in self._hits:
            return client_id
        capacity = self.max_clients - 1  # one slot is kept for the overflow bucket
        if self._individual_clients() >= capacity and now - self._last_full_sweep >= FULL_TABLE_SWEEP_INTERVAL:
            self._last_full_sweep = now
            self._sweep(now)
        if self._individual_clients() >= capacity:
            return OVERFLOW_KEY  # still full: share one bucket, evict nobody
        return client_id

    def check(self, client_id: str) -> int:
        """Record one request. Return 0 if it is allowed, else the seconds to wait."""
        if self.limit == 0 and self.global_limit == 0:
            return 0
        now = self._clock()
        with self._lock:
            hits = key = None
            if self.limit:
                if now - self._last_sweep >= self.window:
                    self._sweep(now)
                key = self._bucket_key(client_id, now)
                hits = self._hits.get(key)
                if hits is not None:
                    self._expire(hits, now)
                    if len(hits) >= self.limit:
                        return self._retry_after(hits, now)

            if self.global_limit:
                self._expire(self._global_hits, now)
                if len(self._global_hits) >= self.global_limit:
                    return self._retry_after(self._global_hits, now)
                self._global_hits.append(now)

            if self.limit:
                if hits is None:
                    hits = self._hits[key] = deque()
                hits.append(now)
            return 0
