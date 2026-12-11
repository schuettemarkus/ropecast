"""Feature-data collectors: SNOTEL, NWS, Utah Avalanche Center, Synoptic (MesoWest).

  SNOTEL Snowbird #766   free, no key       hourly depth / SWE / precip / temp
  NWS api.weather.gov    free, no key       gridpoint forecast at Hidden Peak (SLC 107,165)
  UAC                    free API token     UAC_TOKEN env var; skipped when absent
  Synoptic Data          free-tier token    SYNOPTIC_TOKEN env var; skipped when absent

Every collector is idempotent: it merges by timestamp or overwrites one file per day.
"""
from __future__ import annotations

import csv
import io
import os
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional

from common import DATA, UTC, http_get, load_env, log, now_mt, now_utc, write_json

# --- SNOTEL ---------------------------------------------------------------
SNOTEL_SITES = {"766:UT:SNTL": "snowbird"}  # add e.g. 628:UT:SNTL (Mill-D North) later if useful
SNOTEL_URL = ("https://wcc.sc.egov.usda.gov/reportGenerator/view_csv/customSingleStationReport/hourly/"
              "start_of_period/{site}%7Cid=%22%22%7Cname/{start},{end}/SNWD::value,WTEQ::value,PREC::value,TOBS::value")
# SNOTEL reports in local STANDARD time all year (no DST): fixed UTC-7 in Utah.
SNOTEL_TZ = timezone(timedelta(hours=-7))
SNOTEL_FIELDS = ["ts_utc", "snow_depth_in", "swe_in", "precip_accum_in", "temp_f"]


def snotel_path(name: str):
    return DATA / "weather" / f"snotel_{name}_hourly.csv"


def parse_snotel_csv(text: str) -> List[dict]:
    lines = [l for l in text.splitlines() if l and not l.startswith("#")]
    rows = []
    for r in csv.reader(lines[1:]):
        if len(r) < 5:
            continue
        local = datetime.strptime(r[0], "%Y-%m-%d %H:%M").replace(tzinfo=SNOTEL_TZ)

        def num(x: str) -> Optional[float]:
            return float(x) if x.strip() else None

        rows.append({"ts_utc": local.astimezone(UTC).isoformat(timespec="minutes"),
                     "snow_depth_in": num(r[1]), "swe_in": num(r[2]),
                     "precip_accum_in": num(r[3]), "temp_f": num(r[4])})
    return rows


def read_snotel(name: str = "snowbird") -> Dict[str, dict]:
    p = snotel_path(name)
    if not p.exists():
        return {}
    out = {}
    with p.open() as f:
        for r in csv.DictReader(f):
            out[r["ts_utc"]] = {"ts_utc": r["ts_utc"], **{k: (float(v) if v else None) for k, v in r.items() if k != "ts_utc"}}
    return out


def collect_snotel(start: Optional[date] = None) -> int:
    added = 0
    for site, name in SNOTEL_SITES.items():
        existing = read_snotel(name)
        if start is None:
            start_d = max(existing)[:10] if existing else "2025-11-01"
            start_s = (date.fromisoformat(start_d) - timedelta(days=2)).isoformat()  # re-pull 2 days: late QC edits
        else:
            start_s = start.isoformat()
        end_s = (now_mt().date() + timedelta(days=1)).isoformat()
        rows = parse_snotel_csv(http_get(SNOTEL_URL.format(site=site, start=start_s, end=end_s), timeout=90).text)
        for r in rows:
            if existing.get(r["ts_utc"]) != r:
                added += r["ts_utc"] not in existing
                existing[r["ts_utc"]] = r
        p = snotel_path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SNOTEL_FIELDS)
            w.writeheader()
            for k in sorted(existing):
                w.writerow({f: ("" if existing[k][f] is None else existing[k][f]) for f in SNOTEL_FIELDS})
        log.info("SNOTEL %s: %d new hourly rows (%d total)", name, added, len(existing))
    return added


# --- NWS gridpoint forecast ---------------------------------------------
NWS_GRID = "https://api.weather.gov/gridpoints/SLC/107,165"  # Hidden Peak area, 3230 m
NWS_FIELDS = ["snowfallAmount", "windGust", "windSpeed", "windDirection", "temperature", "quantitativePrecipitation"]


def collect_nws() -> Optional[dict]:
    """Save today's raw gridpoint forecast (one file per MT day, latest pull wins)."""
    try:
        props = http_get(NWS_GRID, headers={"Accept": "application/geo+json"}).json()["properties"]
    except Exception as e:
        log.error("NWS forecast failed: %s", e)
        return None
    snap = {"fetched_at": now_utc().isoformat(timespec="seconds"), "updateTime": props.get("updateTime"),
            **{k: props[k] for k in NWS_FIELDS if k in props}}
    write_json(DATA / "weather" / "nws" / f"{now_mt().date().isoformat()}.json", snap)
    return snap


# --- Utah Avalanche Center ----------------------------------------------
UAC_URL = "https://utahavalanchecenter.org/forecast/salt-lake/json"


def collect_uac() -> Optional[dict]:
    """UAC's JSON feed now requires a (free) token: request at utahavalanchecenter.org/api-access."""
    token = os.environ.get("UAC_TOKEN")
    if not token:
        log.info("UAC_TOKEN not set; skipping avalanche forecast")
        return None
    try:
        # NOTE: confirm the token parameter name in the docs UAC sends with the token.
        data = http_get(UAC_URL, params={"token": token}).json()
    except Exception as e:
        log.error("UAC forecast failed: %s", e)
        return None
    write_json(DATA / "avalanche" / f"{now_mt().date().isoformat()}.json", data)  # archive: past forecasts disappear
    return data


# --- Synoptic / MesoWest ridge-top wind ---------------------------------
SYNOPTIC_STATIONS = os.environ.get("SYNOPTIC_STATIONS", "")  # e.g. "SBDU1,..." once found via metadata endpoint


def collect_synoptic() -> Optional[dict]:
    token = os.environ.get("SYNOPTIC_TOKEN")
    if not token:
        log.info("SYNOPTIC_TOKEN not set; skipping ridge-top wind")
        return None
    try:
        if not SYNOPTIC_STATIONS:
            meta = http_get("https://api.synopticdata.com/v2/stations/metadata",
                            params={"token": token, "radius": "40.5600,-111.6560,5", "status": "active", "vars": "wind_gust"}).json()
            write_json(DATA / "weather" / "synoptic_stations.json", meta)
            stids = ",".join(s["STID"] for s in meta.get("STATION", [])[:6])
        else:
            stids = SYNOPTIC_STATIONS
        data = http_get("https://api.synopticdata.com/v2/stations/timeseries",
                        params={"token": token, "stid": stids, "recent": 1440,
                                "vars": "wind_speed,wind_gust,wind_direction,air_temp", "units": "english"}).json()
    except Exception as e:
        log.error("Synoptic failed: %s", e)
        return None
    write_json(DATA / "weather" / "synoptic" / f"{now_mt().date().isoformat()}.json", data)
    return data


def collect_all() -> None:
    load_env()
    for fn in (collect_snotel, collect_nws, collect_uac, collect_synoptic):
        try:
            fn()
        except Exception as e:  # one source failing must not stop the others
            log.error("%s failed: %s", fn.__name__, e)


if __name__ == "__main__":
    if "--snotel-backfill" in sys.argv:
        collect_snotel(start=date(2025, 11, 1))
    else:
        collect_all()
