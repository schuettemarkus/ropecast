"""Turn raw status data into daily labels per terrain zone.

Two sources:
  live      data/events/*.csv + data/status/coverage.json  (our own 15-min polling)
  backfill  data/backfill/trail_eod.csv                     (nightly snapshots, end-of-day only)

Zone label for a day:
  opened      bool   share of the zone's runs open reached `open_fraction` during lift hours
  frac_close  float  share open at close (4pm MT, or the nightly snapshot for backfill)
  first_open  str    MT time the zone first crossed the threshold (live only; "09:00" = open at lifts-up)
"""
from __future__ import annotations

import csv
from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional

import pandas as pd

from common import DATA, MT, read_json
from features.zones import zone_of, zones

OPEN = "open"
LIFTS_UP = time(9, 0)
MIN_COVERAGE = 0.9
CLOSE = time(16, 0)


def _zone_sizes() -> Dict[str, int]:
    return {zid: len(z["runs"]) for zid, z in zones().items()}


def zone_fracs(state: Dict[str, str], names: Dict[str, tuple]) -> Dict[str, float]:
    """state: key -> status; names: key -> (name, sector). Returns zone -> share of runs open."""
    # Share of the runs actually REPORTED. Some sources omit runs (ski-run-scraper lists ~150 of
    # ~200 runs in 2026-27); counting a missing run as closed would under-count whole zones.
    sizes = _zone_sizes()
    opened = {z: 0 for z in sizes}
    seen = {z: 0 for z in sizes}
    for key, status in state.items():
        z = zone_of(*names[key])
        if z:
            seen[z] += 1
            opened[z] += status == OPEN
    return {z: (opened[z] / seen[z] if seen[z] else 0.0) for z in sizes}


def backfill_labels() -> pd.DataFrame:
    path = DATA / "backfill" / "trail_eod.csv"
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with path.open() as f:
        by_day: Dict[str, dict] = {}
        for r in csv.DictReader(f):
            by_day.setdefault(r["date"], {})[r["key"]] = r
    sizes = _zone_sizes()
    for day, trails in sorted(by_day.items()):
        fr = zone_fracs({k: t["status"] for k, t in trails.items()}, {k: (t["name"], t["sector"]) for k, t in trails.items()})
        seen = {z: 0 for z in sizes}
        for t in trails.values():
            z = zone_of(t["name"], t["sector"])
            if z:
                seen[z] += 1
        for zid, z in zones().items():
            # The 2026-27 snapshots omit ~50 runs. A zone missing >10% of its runs is marked partial:
            # usable as "yesterday's state" (better than unknown), never as a training target,
            # because comparing a subset's share with our full log invents openings and closings.
            partial = seen[zid] < MIN_COVERAGE * sizes[zid]
            rows.append({"date": day, "zone": zid, "frac_close": fr[zid], "frac_max": fr[zid],
                         "opened": fr[zid] >= z["open_fraction"], "first_open": None,
                         "source": "backfill-partial" if partial else "backfill"})
    return pd.DataFrame(rows)


def load_events() -> List[dict]:
    out = []
    for p in sorted((DATA / "events").glob("*.csv")):
        with p.open() as f:
            out += [r for r in csv.DictReader(f) if r["kind"] == "trail"]
    out.sort(key=lambda r: r["ts_utc"])
    return out


def live_labels(events: Optional[List[dict]] = None, coverage: Optional[dict] = None) -> pd.DataFrame:
    events = load_events() if events is None else events
    coverage = read_json(DATA / "status" / "coverage.json", {}) if coverage is None else coverage
    if not events:
        return pd.DataFrame()
    names = {e["key"]: (e["name"], e["sector"]) for e in events}
    rows = []
    for day_s, cov in sorted(coverage.items()):
        day = date.fromisoformat(day_s)
        first_poll = datetime.fromisoformat(cov["first_poll"]).astimezone(MT)
        last_poll = datetime.fromisoformat(cov["last_poll"]).astimezone(MT)
        if last_poll.time() < time(15, 30):
            continue  # never saw the end of the day
        if first_poll.time() > time(10, 30):
            # Saw only the close: an end-of-day label like the backfill's, no opening time.
            state = {}
            for e in events:
                if datetime.fromisoformat(e["ts_utc"]) > last_poll:
                    break
                state[e["key"]] = e["new_status"]
            fr = zone_fracs(state, names)
            for zid, z in zones().items():
                rows.append({"date": day_s, "zone": zid, "frac_close": fr[zid], "frac_max": fr[zid],
                             "opened": fr[zid] >= z["open_fraction"], "first_open": None, "source": "live-close"})
            continue
        start = datetime.combine(day, LIFTS_UP, MT)
        end = datetime.combine(day, CLOSE, MT)
        state: Dict[str, str] = {}
        it = iter(events)
        pending = None
        for e in it:
            if datetime.fromisoformat(e["ts_utc"]) > start:
                pending = e
                break
            state[e["key"]] = e["new_status"]
        fr = zone_fracs(state, names)
        best = dict(fr)
        first = {z: ("09:00" if fr[z] >= zones()[z]["open_fraction"] else None) for z in fr}
        for e in ([pending] if pending else []) + list(it):
            t = datetime.fromisoformat(e["ts_utc"]).astimezone(MT)
            if t > end:
                break
            state[e["key"]] = e["new_status"]
            fr = zone_fracs(state, names)
            for z, v in fr.items():
                best[z] = max(best[z], v)
                if first[z] is None and v >= zones()[z]["open_fraction"]:
                    first[z] = t.strftime("%H:%M")
        for zid, z in zones().items():
            rows.append({"date": day_s, "zone": zid, "frac_close": fr[zid], "frac_max": best[zid],
                         "opened": best[zid] >= z["open_fraction"], "first_open": first[zid], "source": "live"})
    return pd.DataFrame(rows)


def all_labels() -> pd.DataFrame:
    """Live labels win over backfill on days both exist."""
    b, l = backfill_labels(), live_labels()
    df = pd.concat([x for x in (l, b) if not x.empty], ignore_index=True)
    if df.empty:
        return df
    df = df.drop_duplicates(["date", "zone"], keep="first").sort_values(["date", "zone"]).reset_index(drop=True)
    # Days with (almost) nothing open are resort-closed days (pre-season, post-season, canyon
    # closures), not patrol decisions about specific terrain. Drop them.
    operating = df.groupby("date").frac_max.transform("max") >= 0.2
    return df[operating].reset_index(drop=True)


def current_zone_status() -> Dict[str, float]:
    """Share of each zone's runs open right now, from the latest poll."""
    latest = read_json(DATA / "status" / "latest.json", {})
    trails = latest.get("trails", {})
    return zone_fracs({k: t["status"] for k, t in trails.items()}, {k: (t["name"], t["sector"]) for k, t in trails.items()})


def run_states_by_day() -> Dict[str, Dict[str, tuple]]:
    """{date: {key: (name, sector, status)}} at end of day. Our own log wins over the backfill."""
    out: Dict[str, Dict[str, tuple]] = {}
    path = DATA / "backfill" / "trail_eod.csv"
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                out.setdefault(r["date"], {})[r["key"]] = (r["name"], r["sector"], r["status"])
    coverage = read_json(DATA / "status" / "coverage.json", {})
    events = load_events()
    for day_s, cov in coverage.items():
        last = datetime.fromisoformat(cov["last_poll"])
        state: Dict[str, tuple] = {}
        for e in events:
            if datetime.fromisoformat(e["ts_utc"]) > last:
                break
            state[e["key"]] = (e["name"], e["sector"], e["new_status"])
        if state:
            out[day_s] = state
    return out


def recent_openings(today: date, days: int = 3) -> Dict[str, dict]:
    """Per zone: runs that went closed -> open in the last `days` days, and the day the zone itself opened."""
    hist = run_states_by_day()
    dates = sorted(d for d in hist if d <= today.isoformat())
    res: Dict[str, dict] = {z: {"runs": [], "zone_opened": None} for z in zones()}
    for prev, cur in zip(dates, dates[1:]):
        if date.fromisoformat(cur) <= today - timedelta(days=days):
            continue
        if (date.fromisoformat(cur) - date.fromisoformat(prev)).days > 3:
            continue  # gap in data: can't say when it changed
        a, b = hist[prev], hist[cur]
        by_name_prev = {(v[0], v[1]): v[2] for v in a.values()}
        fr_a = zone_fracs({k: v[2] for k, v in a.items()}, {k: (v[0], v[1]) for k, v in a.items()})
        fr_b = zone_fracs({k: v[2] for k, v in b.items()}, {k: (v[0], v[1]) for k, v in b.items()})
        for name, sector, status in b.values():
            z = zone_of(name, sector)
            if z and status == OPEN and by_name_prev.get((name, sector)) == "closed":
                res[z]["runs"].append({"name": name, "date": cur})
        for z, zc in zones().items():
            if fr_b[z] >= zc["open_fraction"] > fr_a[z]:
                res[z]["zone_opened"] = cur
    return res
