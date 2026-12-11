"""Feature-data collectors: SNOTEL, NWS, Utah Avalanche Center, Synoptic (MesoWest).

  SNOTEL Snowbird #766   free, no key       hourly depth / SWE / precip / temp
  NWS api.weather.gov    free, no key       gridpoint forecast at Hidden Peak (SLC 107,165)
  avalanche.org          free, no key       UAC Salt Lake overall danger rating, daily + history
  Open-Meteo             free, no key       hourly model wind/snow/temp, archived forecasts for training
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

from common import DATA, MT, UTC, http_get, load_env, log, now_mt, now_utc, write_json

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


# --- Avalanche danger (avalanche.org public API, no key) ----------------
# The National Avalanche Center republishes every UAC forecast: one overall danger rating
# per zone per day (1 low .. 5 extreme; 0/-1 = no rating). No danger rose or problem types.
AVY_URL = "https://api.avalanche.org/v2/public/products"
AVY_ZONE = "Salt Lake"
AVY_PATH = DATA / "avalanche" / "uac_salt_lake.csv"
AVY_FIELDS = ["date_mt", "published_utc", "danger_rating", "danger_text", "bottom_line"]


def read_avalanche() -> Dict[str, dict]:
    if not AVY_PATH.exists():
        return {}
    with AVY_PATH.open() as f:
        return {r["date_mt"]: r for r in csv.DictReader(f)}


def collect_avalanche(start: Optional[date] = None) -> int:
    """Merge UAC Salt Lake forecasts since `start` (default: 3 days before the newest stored)."""
    have = read_avalanche()
    if start is None:
        start = (date.fromisoformat(max(have)) - timedelta(days=3)) if have else date(2025, 11, 1)
    end = now_mt().date() + timedelta(days=1)
    added = 0
    chunk = start
    while chunk < end:  # month-sized requests
        stop = min(end, chunk + timedelta(days=31))
        items = http_get(AVY_URL, params={"avalanche_center_id": "UAC", "date_start": chunk.isoformat(),
                                          "date_end": stop.isoformat()}).json()
        for it in items:
            zones_ = [z.get("name") for z in it.get("forecast_zone") or []]
            if it.get("product_type") != "forecast" or AVY_ZONE not in zones_ or not it.get("published_time"):
                continue
            pub = datetime.fromisoformat(it["published_time"])
            row = {"date_mt": pub.astimezone(MT).date().isoformat(), "published_utc": pub.astimezone(UTC).isoformat(),
                   "danger_rating": it.get("danger_rating"), "danger_text": it.get("danger_level_text") or "",
                   "bottom_line": " ".join((it.get("bottom_line") or "").split())[:400]}
            old = have.get(row["date_mt"])
            if old is None or old["published_utc"] <= row["published_utc"]:  # latest issue of the day wins
                added += old is None
                have[row["date_mt"]] = {k: str(v) for k, v in row.items()}
        chunk = stop
    AVY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with AVY_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=AVY_FIELDS)
        w.writeheader()
        for k in sorted(have):
            w.writerow(have[k])
    log.info("avalanche: %d new days (%d total)", added, len(have))
    return added


# --- Open-Meteo model weather (free, no key, non-commercial) -------------
# Hourly wind/gust/direction, snowfall and temperature at Hidden Peak elevation. The point:
# the historical-forecast archive lets the model TRAIN on the same kind of forecast data it
# sees live (NWS forecasts are not archived). Model snowfall runs low in the mountains; we use
# it for its day-to-day signal, SNOTEL for amounts.
OM_PARAMS = {"latitude": 40.5607, "longitude": -111.6566, "elevation": 3350,
             "hourly": "temperature_2m,snowfall,wind_speed_10m,wind_gusts_10m,wind_direction_10m",
             "wind_speed_unit": "mph", "temperature_unit": "fahrenheit", "precipitation_unit": "inch", "timezone": "UTC"}
OM_PATH = DATA / "weather" / "openmeteo_hourly.csv"
OM_FIELDS = ["ts_utc", "temp_f", "snow_in", "wind_mph", "gust_mph", "dir_deg"]


def read_openmeteo() -> Dict[str, dict]:
    if not OM_PATH.exists():
        return {}
    with OM_PATH.open() as f:
        return {r["ts_utc"]: r for r in csv.DictReader(f)}


def _om_rows(doc: dict) -> List[dict]:
    h = doc["hourly"]
    keys = ["temperature_2m", "snowfall", "wind_speed_10m", "wind_gusts_10m", "wind_direction_10m"]
    return [{"ts_utc": t + "+00:00", **{f: ("" if h[k][i] is None else h[k][i]) for f, k in zip(OM_FIELDS[1:], keys)}}
            for i, t in enumerate(h["time"])]


def collect_openmeteo(start: Optional[date] = None) -> int:
    have = read_openmeteo()
    today = now_mt().date()
    if start is None:
        start = date.fromisoformat(max(have)[:10]) - timedelta(days=3) if have else date(2025, 11, 1)
    rows: List[dict] = []
    hist_end = today - timedelta(days=3)
    if start <= hist_end:  # archived forecasts for the past
        rows += _om_rows(http_get("https://historical-forecast-api.open-meteo.com/v1/forecast",
                                  params={**OM_PARAMS, "start_date": start.isoformat(), "end_date": hist_end.isoformat()},
                                  timeout=90).json())
    # latest forecast for the last few days and the next two (overrides the archive where both exist)
    rows += _om_rows(http_get("https://api.open-meteo.com/v1/forecast",
                              params={**OM_PARAMS, "past_days": 3, "forecast_days": 2}).json())
    added = 0
    for r in rows:
        added += r["ts_utc"] not in have
        have[r["ts_utc"]] = {k: str(v) for k, v in r.items()}
    OM_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OM_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OM_FIELDS)
        w.writeheader()
        for k in sorted(have):
            w.writerow(have[k])
    log.info("Open-Meteo: %d new hourly rows (%d total)", added, len(have))
    return added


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
    for fn in (collect_snotel, collect_nws, collect_avalanche, collect_openmeteo, collect_synoptic):
        try:
            fn()
        except Exception as e:  # one source failing must not stop the others
            log.error("%s failed: %s", fn.__name__, e)


if __name__ == "__main__":
    if "--snotel-backfill" in sys.argv:
        collect_snotel(start=date(2025, 11, 1))
        collect_avalanche(start=date(2025, 11, 1))
        collect_openmeteo(start=date(2025, 11, 1))
    else:
        collect_all()
