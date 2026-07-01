from __future__ import annotations

import random
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt

T = TypeVar("T")

_RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")
_UNIT_SECONDS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}


def _parse_duration(value: str | None) -> float | None:
    if not value:
        return None
    matches = _DURATION.findall(value.strip())
    if matches:
        return sum(float(num) * _UNIT_SECONDS[unit] for num, unit in matches)
    try:
        return float(value)
    except ValueError:
        return None


def _as_int(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


@dataclass
class RateLimitConfig:
    max_concurrency: int = 8
    max_attempts: int = 6
    min_remaining_requests: int = 2
    min_remaining_tokens: int = 3_000
    backoff_initial: float = 1.0
    backoff_max: float = 30.0


# Bounds *global* in-flight API calls with one semaphore (so nesting scenario-level
# and chunk-level parallelism cannot exceed the quota), proactively pauses every
# caller when the rate-limit headers say we are nearly out, and retries transient
# failures with tenacity (honouring Retry-After on 429).
class RateLimiter:
    def __init__(self, config: RateLimitConfig | None = None) -> None:
        self._config = config or RateLimitConfig()
        self._semaphore = threading.BoundedSemaphore(self._config.max_concurrency)
        self._lock = threading.Lock()
        self._resume_at = 0.0

    @property
    def max_concurrency(self) -> int:
        return self._config.max_concurrency

    def call(self, fn: Callable[[], tuple[T, Mapping[str, str]]]) -> T:
        def attempt() -> T:
            with self._semaphore:
                self._wait_until_clear()
                result, headers = fn()
                self._observe(headers)
                return result

        retrying = Retrying(
            retry=retry_if_exception_type(_RETRYABLE),
            stop=stop_after_attempt(self._config.max_attempts),
            wait=self._backoff,
            reraise=True,
        )
        return retrying(attempt)

    def _wait_until_clear(self) -> None:
        while True:
            with self._lock:
                remaining = self._resume_at - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.5))

    def _observe(self, headers: Mapping[str, str]) -> None:
        reset = 0.0
        requests_left = _as_int(headers.get("x-ratelimit-remaining-requests"))
        if requests_left is not None and requests_left <= self._config.min_remaining_requests:
            reset = max(reset, _parse_duration(headers.get("x-ratelimit-reset-requests")) or 0.0)
        tokens_left = _as_int(headers.get("x-ratelimit-remaining-tokens"))
        if tokens_left is not None and tokens_left <= self._config.min_remaining_tokens:
            reset = max(reset, _parse_duration(headers.get("x-ratelimit-reset-tokens")) or 0.0)
        if reset > 0:
            with self._lock:
                self._resume_at = max(self._resume_at, time.monotonic() + reset)

    def _backoff(self, retry_state: object) -> float:
        exception = retry_state.outcome.exception()  # type: ignore[attr-defined]
        if isinstance(exception, RateLimitError):
            retry_after = self._retry_after(exception)
            if retry_after is not None:
                return retry_after + random.random()
        attempt_number = retry_state.attempt_number  # type: ignore[attr-defined]
        base = min(self._config.backoff_max, self._config.backoff_initial * 2 ** (attempt_number - 1))
        return base * (0.5 + random.random() * 0.5)

    @staticmethod
    def _retry_after(exception: RateLimitError) -> float | None:
        headers = getattr(getattr(exception, "response", None), "headers", None)
        if not headers:
            return None
        for key in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            seconds = _parse_duration(headers.get(key))
            if seconds is not None:
                return seconds
        return None


_default_lock = threading.Lock()
_default: RateLimiter | None = None


def get_limiter() -> RateLimiter:
    global _default
    with _default_lock:
        if _default is None:
            _default = RateLimiter()
        return _default


def configure(**kwargs: object) -> RateLimiter:
    global _default
    with _default_lock:
        _default = RateLimiter(RateLimitConfig(**kwargs))  # type: ignore[arg-type]
        return _default
