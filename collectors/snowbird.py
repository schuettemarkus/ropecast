"""Poll Snowbird's public trail + lift status and record every change event.

Source: https://api.snowbird.com/api/v1/dor/agent-friendly/{trails,lifts}
Snowbird links these "agent-friendly" Markdown tables from its lift & trail report
page. robots.txt allows everything; we still poll only every 15 min, 6am-4pm MT.

Writes (all idempotent; re-running with an unchanged feed changes nothing but coverage):
  data/status/latest.json          current status of every trail and lift
  data/events/YYYY-MM.csv          one row per status change (the label source)
  data/status/coverage.json        first/last poll time and poll count per MT day
"""
from __future__ import annotations

import csv
import re
import sys
from datetime import datetime
from typing import Dict, List

from common import DATA, MT, http_get, log, now_mt, now_utc, read_json, write_json

BASE = "https://api.snowbird.com/api/v1/dor/agent-friendly"
EVENT_FIELDS = ["ts_utc", "ts_mt", "kind", "key", "name", "sector", "old_status", "new_status"]
OPEN_STATES = {"open"}


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def item_key(name: str, sector: str) -> str:
    # Names repeat across sectors (e.g. "Rothman Way"), so key on both.
    return f"{slug(sector)}/{slug(name)}"


def parse_markdown_table(text: str) -> List[Dict[str, str]]:
    """Parse the first Markdown table in `text` into a list of dicts."""
    rows: List[List[str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            if rows:
                break  # table ended
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            continue  # separator row
        rows.append(cells)
    if not rows:
        return []
    header = [h.lower().replace(" ", "_") for h in rows[0]]
    out = []
    for r in rows[1:]:
        if len(r) != len(header):
            log.warning("skipping malformed row: %s", r)
            continue
        out.append({h: (None if v == "N/A" else v) for h, v in zip(header, r)})
    return out


def fetch(kind: str) -> Dict[str, dict]:
    text = http_get(f"{BASE}/{kind}").text
    rows = parse_markdown_table(text)
    if len(rows) < (100 if kind == "trails" else 5):
        raise RuntimeError(f"{kind}: only {len(rows)} rows parsed; feed format may have changed")
    items = {}
    for r in rows:
        items[item_key(r["name"], r["sector"])] = {
            "name": r["name"],
            "sector": r["sector"],
            "status": (r.get("status") or "unknown").lower(),
            **({"difficulty": r.get("difficulty")} if kind == "trails" else {"hours": r.get("hours")}),
        }
    return items


def diff_events(old: Dict[str, dict], new: Dict[str, dict], kind: str, ts: datetime) -> List[dict]:
    events = []
    for key in sorted(set(old) | set(new)):
        o = old.get(key, {}).get("status")
        n = new.get(key, {}).get("status")
        if o == n:
            continue
        ref = new.get(key) or old.get(key)
        events.append({
            "ts_utc": ts.isoformat(timespec="seconds"),
            "ts_mt": ts.astimezone(MT).isoformat(timespec="seconds"),
            "kind": kind, "key": key, "name": ref["name"], "sector": ref["sector"],
            "old_status": o or "", "new_status": n or "removed",
        })
    return events


def append_events(events: List[dict]) -> None:
    by_month: Dict[str, List[dict]] = {}
    for e in events:
        by_month.setdefault(e["ts_mt"][:7], []).append(e)
    for month, rows in by_month.items():
        path = DATA / "events" / f"{month}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
            if new_file:
                w.writeheader()
            w.writerows(rows)


def in_poll_window(force: bool = False) -> bool:
    t = now_mt()
    return force or 6 <= t.hour < 17  # 6:00-16:59 MT; the closing state is caught after 4pm


def poll(force: bool = False) -> int:
    """One poll. Returns the number of change events written."""
    if not in_poll_window(force):
        log.info("outside 6am-5pm MT poll window; skipping")
        return 0
    ts = now_utc().replace(microsecond=0)
    # Politeness guard: however often runs get triggered, never poll Snowbird more than every 13 min.
    last = read_json(DATA / "status" / "coverage.json", {}).get(now_mt().date().isoformat(), {}).get("last_poll")
    if last and not force and (ts - datetime.fromisoformat(last)).total_seconds() < 13 * 60:
        log.info("polled %s ago; skipping", ts - datetime.fromisoformat(last))
        return 0
    trails, lifts = fetch("trails"), fetch("lifts")
    latest_path = DATA / "status" / "latest.json"
    prev = read_json(latest_path, {"trails": {}, "lifts": {}})
    events = diff_events(prev.get("trails", {}), trails, "trail", ts) + diff_events(prev.get("lifts", {}), lifts, "lift", ts)
    if events:
        append_events(events)
        write_json(latest_path, {"changed_at": ts.isoformat(), "trails": trails, "lifts": lifts})
    cov_path = DATA / "status" / "coverage.json"
    cov = read_json(cov_path, {})
    day = now_mt().date().isoformat()
    d = cov.setdefault(day, {"first_poll": ts.isoformat(), "polls": 0})
    d["last_poll"] = ts.isoformat()
    d["polls"] += 1
    write_json(cov_path, cov)
    n_open = sum(1 for t in trails.values() if t["status"] in OPEN_STATES)
    log.info("polled %d trails (%d open), %d lifts; %d change events", len(trails), n_open, len(lifts), len(events))
    return len(events)


if __name__ == "__main__":
    poll(force="--force" in sys.argv)
