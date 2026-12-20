import pytest
from fastapi import HTTPException

from app.services.rate_limit import TokenBucket


def test_allows_up_to_capacity_then_throttles() -> None:
    bucket = TokenBucket(capacity=2, refill_per_s=0.0)
    bucket.check("ip:1")
    bucket.check("ip:1")
    with pytest.raises(HTTPException) as exc:
        bucket.check("ip:1")
    assert exc.value.status_code == 429


def test_refills_tokens_over_time(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr("app.services.rate_limit.time.monotonic", lambda: clock[0])
    bucket = TokenBucket(capacity=1, refill_per_s=1.0)
    bucket.check("ip:1")
    with pytest.raises(HTTPException):
        bucket.check("ip:1")
    clock[0] += 1.0
    bucket.check("ip:1")


def test_prunes_stale_buckets_when_full(monkeypatch) -> None:
    clock = [0.0]
    monkeypatch.setattr("app.services.rate_limit.time.monotonic", lambda: clock[0])
    bucket = TokenBucket(capacity=2, refill_per_s=1.0, max_buckets=2)
    bucket.check("ip:1")
    bucket.check("ip:2")
    clock[0] += 5.0
    bucket.check("ip:3")
    assert len(bucket._buckets) == 1
    assert "ip:3" in bucket._buckets
