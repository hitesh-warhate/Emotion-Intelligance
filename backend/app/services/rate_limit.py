"""In-process token-bucket rate limiter (TRD SEC-06). Redis-backed in multi-instance deployments."""

import threading
import time

from fastapi import HTTPException, status


class TokenBucket:
    def __init__(
        self, capacity: int = 10, refill_per_s: float = 10 / 60, max_buckets: int = 10_000
    ) -> None:
        if capacity < 1 or refill_per_s < 0 or max_buckets < 1:
            raise ValueError(
                "Capacity and bucket limit must be positive; refill rate cannot be negative"
            )
        self.capacity, self.refill, self.max_buckets = capacity, refill_per_s, max_buckets
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        """Drop fully-refilled buckets (and oldest entries if still over max_buckets)."""
        stale = [
            k
            for k, (tokens, last) in self._buckets.items()
            if tokens + (now - last) * self.refill >= self.capacity
        ]
        for k in stale:
            del self._buckets[k]
        if len(self._buckets) >= self.max_buckets:
            oldest = sorted(self._buckets.items(), key=lambda item: item[1][1])
            for k, _ in oldest[: len(self._buckets) - self.max_buckets + 1]:
                del self._buckets[k]

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            if key not in self._buckets and len(self._buckets) >= self.max_buckets:
                self._prune(now)
            tokens, last = self._buckets.get(key, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill)
            if tokens < 1:
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS, "Too many attempts, try again shortly"
                )
            self._buckets[key] = (tokens - 1, now)


limiter = TokenBucket()
