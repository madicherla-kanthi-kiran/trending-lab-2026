"""Zero-cost operation: result caching and bundled offline datasets.

Every mini-system in this lab is local and stdlib-only, so the free
path is mostly about not recomputing and not needing downloads:

* ``ResultCache`` -- memoises pure-function results (profiles, scans,
  evaluations) by a hash of their inputs, with a TTL and a size cap.
  ``cached`` wraps any callable.
* ``sample_rows`` / ``sample_manifest`` -- small bundled datasets so
  the data-quality and Kubernetes-scanner demos run offline with no
  fixture download and no account.
* ``offline_mode`` -- reads ``TRENDING_LAB_OFFLINE`` so demos and CI
  can assert they never touch the network.

Standard library only.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Callable, Mapping, Optional


def offline_mode(env: Optional[Mapping[str, str]] = None) -> bool:
    environ = os.environ if env is None else env
    return environ.get("TRENDING_LAB_OFFLINE", "").strip().lower() in {
        "1", "true", "yes"}


def input_key(*parts) -> str:
    """Stable hash of JSON-serialisable inputs (order-sensitive)."""
    raw = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ResultCache:
    """Thread-safe bounded LRU cache with TTL for computed results."""

    def __init__(self, maxsize: int = 128, ttl_seconds: float = 3600.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._entries: "OrderedDict[str, tuple[float, object]]" = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str):
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            stored_at, value = entry
            if now - stored_at > self.ttl_seconds:
                del self._entries[key]
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return value

    def put(self, key: str, value) -> None:
        with self._lock:
            self._entries[key] = (self._clock(), value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def cached(self, func):
        """Decorator: memoise ``func`` on its JSON-serialisable args."""
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            key = input_key(func.__qualname__, args, kwargs)
            value = self.get(key)
            if value is not None:
                return value
            value = func(*args, **kwargs)
            self.put(key, value)
            return value
        return wrapper

    def stats(self) -> dict:
        with self._lock:
            total = self._hits + self._misses
            return {"size": len(self._entries), "maxsize": self.maxsize,
                    "hits": self._hits, "misses": self._misses,
                    "hit_rate": round(self._hits / total, 4) if total else 0.0}


def sample_rows() -> list[dict]:
    """Small offline dataset for the data-quality demo (fresh copies)."""
    return [
        {"id": 1, "score": 0.91, "label": "ok"},
        {"id": 2, "score": 0.87, "label": "ok"},
        {"id": 3, "score": None, "label": "missing-score"},
        {"id": 4, "score": 0.42, "label": "review"},
        {"id": 5, "score": 0.95, "label": "ok"},
    ]


def sample_manifest() -> str:
    """Offline Kubernetes manifest text for the scanner demo.

    Intentionally includes one risky setting (a ``latest`` image tag)
    so the scanner has something real to report with no cluster.
    """
    return (
        "apiVersion: apps/v1\n"
        "kind: Deployment\n"
        "metadata:\n"
        "  name: demo\n"
        "spec:\n"
        "  replicas: 1\n"
        "  template:\n"
        "    spec:\n"
        "      containers:\n"
        "        - name: app\n"
        "          image: example/app:latest\n"
    )
