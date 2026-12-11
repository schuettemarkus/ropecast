"""Shared paths, timezone helpers and a polite HTTP client."""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CONFIG = ROOT / "config"
SITE = ROOT / "site"
MT = ZoneInfo("America/Denver")
UTC = timezone.utc

USER_AGENT = "RopeCast/0.1 (hobby forecast; polls every 15 min, 6am-4pm MT; github.com/schuettemarkus/ropecast)"

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ropecast")


def now_utc() -> datetime:
    override = os.environ.get("ROPECAST_NOW")  # ISO timestamp, for tests and replays
    if override:
        dt = datetime.fromisoformat(override)
        return dt if dt.tzinfo else dt.replace(tzinfo=MT)
    return datetime.now(UTC)


def now_mt() -> datetime:
    return now_utc().astimezone(MT)


def to_mt(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("naive datetime: refuse to guess its timezone")
    return dt.astimezone(MT)


def mt_date(dt: datetime) -> date:
    """Calendar date in Mountain Time (handles the UTC day rollover at 5/6pm MT)."""
    return to_mt(dt).date()


def load_env() -> None:
    """Minimal .env loader (KEY=VALUE lines); real env vars win."""
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_session: Optional[requests.Session] = None


def http_get(url: str, *, params: Optional[dict] = None, headers: Optional[dict] = None,
             retries: int = 3, timeout: int = 30, backoff: float = 5.0) -> requests.Response:
    """GET with a descriptive User-Agent, a few spaced-out retries, and no hammering."""
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers["User-Agent"] = USER_AGENT
    last: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            r = _session.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r
        except requests.RequestException as e:  # network or HTTP error
            last = e
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                break  # client errors will not fix themselves
            log.warning("GET %s failed (attempt %d/%d): %s", url, attempt, retries, e)
            if attempt < retries:
                time.sleep(backoff * attempt)
    raise RuntimeError(f"GET {url} failed: {last}")


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text())


def write_json(path: Path, obj: Any) -> bool:
    """Write only when content changed. Returns True if the file changed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n"
    if path.exists() and path.read_text() == text:
        return False
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)
    return True
