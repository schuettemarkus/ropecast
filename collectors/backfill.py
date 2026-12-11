"""Backfill historical per-run labels from the open-source ski-run-scraper project.

github.com/jacobschulman/ski-run-scraper keeps one nightly snapshot (~10-11pm MT) of
every Snowbird run's status for 2025-26 (data/snowbird/terrain/YYYY-MM-DD.json).
That gives an "open at end of day" label per run per day, but no opening times.

Output: data/backfill/trail_eod.csv  (date, key, name, sector, status)
Snapshot timestamps are UTC; the MT calendar date is derived from them, not from the filename.
Run once (or again to pick up new days); it skips dates already present.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta

from collectors.snowbird import item_key
from common import DATA, MT, http_get, log

REPO = "jacobschulman/ski-run-scraper"
LIST_URL = f"https://api.github.com/repos/{REPO}/contents/data/snowbird/terrain"
RAW = f"https://raw.githubusercontent.com/{REPO}/main/data/snowbird/terrain/{{name}}"
OUT = DATA / "backfill" / "trail_eod.csv"
FIELDS = ["date", "key", "name", "sector", "status", "snapshot_utc"]


def parse_snapshot(doc: dict) -> list:
    ts = datetime.fromisoformat(doc["Date"].replace("Z", "+00:00"))
    local = ts.astimezone(MT)
    # A snapshot taken after midnight MT still describes the previous ski day.
    day = local.date() - timedelta(days=1) if local.hour < 5 else local.date()
    rows = []
    for area in doc.get("GroomingAreas", []):
        for t in area.get("Trails", []):
            sector = t.get("_dorSector") or area.get("Name")
            rows.append({"date": day.isoformat(), "key": item_key(t["Name"], sector), "name": t["Name"],
                         "sector": sector, "status": "open" if t.get("IsOpen") else "closed",
                         "snapshot_utc": ts.isoformat(timespec="seconds")})
    return rows


def run() -> int:
    have_dates = set()
    if OUT.exists():
        with OUT.open() as f:
            have_dates = {r["date"] for r in csv.DictReader(f)}
    names = [x["name"] for x in http_get(LIST_URL, headers={"Accept": "application/vnd.github+json"}).json()
             if x["name"].endswith(".json") and x["name"] != "latest.json"]
    new_rows = []
    for name in sorted(names):
        if name[:10] in have_dates:
            continue
        try:
            rows = parse_snapshot(http_get(RAW.format(name=name)).json())
        except Exception as e:
            log.warning("backfill %s failed: %s", name, e)
            continue
        if rows and rows[0]["date"] not in have_dates:
            new_rows += rows
            have_dates.add(rows[0]["date"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new_file = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerows(new_rows)
    log.info("backfill: %d new rows, %d days total", len(new_rows), len(have_dates))
    return len(new_rows)


if __name__ == "__main__":
    run()
