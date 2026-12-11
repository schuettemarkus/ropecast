"""Lift status history (every 15 min) from ski-run-scraper, plus our own lift events.

Each lift-day yields:
  sched_6am   pre-opening status (last seen before 8:45am MT): "expected" = scheduled to run,
              "closed" = not. (Column name kept for compatibility; 2025-26 polling starts ~7am.)
  first_open  first time (MT) it showed Open during the day, e.g. "12:02" (None = never)
  on_hold     whether it was ever "on hold" that day

This is the only public record of WHEN things opened, so it is the timing label source:
a zone's access lift spinning late (Tram on hold until 1:17pm on 2026-12-09) is a rope-drop delay.
Output: data/backfill/lift_daily.csv
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, time
from typing import Dict, List, Optional

from common import DATA, MT, http_get, log, read_json

REPO = "jacobschulman/ski-run-scraper"
LIST_URL = f"https://api.github.com/repos/{REPO}/contents/data/snowbird/lifts"
RAW = f"https://raw.githubusercontent.com/{REPO}/main/data/snowbird/lifts/{{name}}"
OUT = DATA / "backfill" / "lift_daily.csv"
FIELDS = ["date", "lift", "sched_6am", "first_open", "on_hold", "n_obs", "source"]


def norm(status: Optional[str]) -> str:
    s = (status or "").strip().lower().replace(" ", "_")
    return {"hold": "on_hold"}.get(s, s or "unknown")


def summarize(obs: List[tuple]) -> Dict[str, dict]:
    """obs: (datetime_mt, lift, status) -> per-lift summary for one day."""
    out: Dict[str, dict] = {}
    for t, lift, st in sorted(obs):
        d = out.setdefault(lift, {"sched_6am": None, "first_open": None, "on_hold": False, "n_obs": 0})
        d["n_obs"] += 1
        if t.time() < time(8, 45):
            d["sched_6am"] = st  # last pre-opening status
        if st == "open" and d["first_open"] is None and t.time() >= time(7, 0):
            # A polling gap can make an on-time opening look late: only trust a late first-open
            # time if the lift was actually SEEN not-open after 9:45; otherwise record it as 9:45.
            late_seen = d.get("_last_not_open") and d["_last_not_open"] >= time(9, 45)
            d["first_open"] = t.strftime("%H:%M") if (t.time() <= time(9, 45) or late_seen) else "09:45"
        elif st != "open" and d["first_open"] is None:
            d["_last_not_open"] = t.time()
        d["on_hold"] |= st == "on_hold"
    for d in out.values():
        d.pop("_last_not_open", None)
    return out


def parse_day(text: str) -> Dict[str, dict]:
    obs = []
    for line in text.splitlines():
        try:
            r = json.loads(line)
            t = datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00")).astimezone(MT)
            obs.append((t, r["name"], norm(r.get("status"))))
        except (ValueError, KeyError):
            continue
    return summarize(obs)


def live_lift_days() -> Dict[str, Dict[str, dict]]:
    """Same summary from our own event log (lift rows), for days we polled."""
    from features.labels import load_events  # local import: avoids a cycle
    import csv as _csv
    rows = []
    for p in sorted((DATA / "events").glob("*.csv")):
        with p.open() as f:
            rows += [r for r in _csv.DictReader(f) if r["kind"] == "lift"]
    rows.sort(key=lambda r: r["ts_utc"])
    cov = read_json(DATA / "status" / "coverage.json", {})
    out: Dict[str, Dict[str, dict]] = {}
    for day in cov:
        state = {}
        obs = []
        for r in rows:
            t = datetime.fromisoformat(r["ts_utc"]).astimezone(MT)
            if t.date().isoformat() > day:
                break
            if t.date().isoformat() < day:
                state[r["name"]] = norm(r["new_status"])
            else:
                obs.append((t, r["name"], norm(r["new_status"])))
        start = datetime.fromisoformat(day + "T05:59:00").replace(tzinfo=MT)
        obs = [(start, n, s) for n, s in state.items()] + obs  # carry overnight state into the day
        if obs:
            out[day] = summarize(obs)
    return out


def read() -> Dict[str, Dict[str, dict]]:
    """{date: {lift: summary}} with our own log winning over the backfill."""
    out: Dict[str, Dict[str, dict]] = {}
    if OUT.exists():
        with OUT.open() as f:
            for r in csv.DictReader(f):
                out.setdefault(r["date"], {})[r["lift"]] = {
                    "sched_6am": r["sched_6am"] or None, "first_open": r["first_open"] or None,
                    "on_hold": r["on_hold"] == "True", "n_obs": int(r["n_obs"])}
    try:
        for day, lifts in live_lift_days().items():
            if sum(v["n_obs"] for v in lifts.values()) > 20:  # a real day of polling, not one evening poll
                out[day] = lifts
    except Exception as e:
        log.warning("live lift summary failed: %s", e)
    return out


def run() -> int:
    have = set()
    if OUT.exists():
        with OUT.open() as f:
            have = {r["date"] for r in csv.DictReader(f)}
    names = sorted(x["name"] for x in http_get(LIST_URL, headers={"Accept": "application/vnd.github+json"}).json()
                   if x["name"].endswith(".ndjson"))
    today = datetime.now(MT).date().isoformat()
    rows = []
    for name in names:
        day = name[:10]
        if day in have and day < today:
            continue
        try:
            summ = parse_day(http_get(RAW.format(name=name), timeout=60).text)
        except Exception as e:
            log.warning("lift backfill %s failed: %s", name, e)
            continue
        have.discard(day)
        rows += [{"date": day, "lift": lift, **{k: v[k] for k in ("sched_6am", "first_open", "on_hold", "n_obs")},
                  "source": "ski-run-scraper"} for lift, v in summ.items()]
    # rewrite, replacing re-fetched days (today's file grows during the day)
    keep = []
    if OUT.exists():
        refetched = {r["date"] for r in rows}
        with OUT.open() as f:
            keep = [r for r in csv.DictReader(f) if r["date"] not in refetched]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sorted(keep + rows, key=lambda r: (r["date"], r["lift"])))
    log.info("lift backfill: %d lift-days written", len(rows))
    return len(rows)


if __name__ == "__main__":
    run()
