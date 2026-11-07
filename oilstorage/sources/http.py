"""A tiny caching HTTP layer.

Every network pull lands in ``data/raw`` so that a replication can be re-run
offline and so that the exact bytes behind a result stay auditable.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import requests

from ..config import RAW

#: We send ``requests``' own default User-Agent (``python-requests/x.y``), which
#: identifies this as an ordinary Python HTTP client.  Public statistical
#: agencies (FRED, EIA, BLS, OWID) serve these files to it without a key, and
#: we do not impersonate a browser.  Set ``OILSTORAGE_USER_AGENT`` to override.
USER_AGENT = os.environ.get("OILSTORAGE_USER_AGENT")

DEFAULT_MAX_AGE = 24 * 3600  # re-download cached files older than a day


class FetchError(RuntimeError):
    """Raised when a download fails or returns something unusable."""


def _cache_path(url: str, suffix: str) -> Path:
    key = hashlib.sha1(url.encode()).hexdigest()[:12]
    return RAW / f"{key}{suffix}"


def fetch(
    url: str,
    *,
    suffix: str = ".dat",
    max_age: float | None = DEFAULT_MAX_AGE,
    timeout: float = 60.0,
    min_bytes: int = 64,
    retries: int = 3,
) -> Path:
    """Download ``url`` to the raw cache and return the local path.

    Parameters
    ----------
    max_age:
        Reuse the cached copy if it is younger than this many seconds.  Pass
        ``None`` to always reuse a cached copy, or ``0`` to force a refresh.
    min_bytes:
        Guard against silently caching an error page.
    retries:
        Statistical agencies time out under load often enough to matter; retry
        with linear backoff before giving up.
    """
    path = _cache_path(url, suffix)
    if path.exists():
        if max_age is None or (time.time() - path.stat().st_mtime) < max_age:
            return path

    last: Exception | None = None
    for attempt in range(retries):
        try:
            headers = {"User-Agent": USER_AGENT} if USER_AGENT else None
            resp = requests.get(url, timeout=timeout, headers=headers)
        except requests.RequestException as exc:  # pragma: no cover - network
            last = exc
            time.sleep(2.0 * (attempt + 1))
            continue

        if resp.status_code != 200:
            last = FetchError(f"HTTP {resp.status_code}")
            if 500 <= resp.status_code < 600:
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        if len(resp.content) < min_bytes:
            last = FetchError(f"only {len(resp.content)} bytes")
            break

        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(resp.content)
        tmp.replace(path)
        return path

    if path.exists():
        return path  # fall back to a stale cache rather than failing
    raise FetchError(f"GET {url} failed: {last}")
