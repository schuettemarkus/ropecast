"""Assemble the per-(day, zone) feature table used for training and prediction.

Every feature is computed "as of 6:00am MT" on the forecast day, so training rows
and the live morning forecast see the same information.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from collectors.weather import read_avalanche, read_openmeteo, read_snotel
from features.weather import days_since_storm, om_features, snow_features
from features.zones import TIER_CODE, zones
from common import DATA, read_json

LIFT_SCHED = {"expected": 1.0, "open": 1.0, "on_hold": 0.5, "closed": 0.0}


def live_lift_sched() -> dict:
    """Current status of every lift. After close, "expected" = scheduled tomorrow; before 8:45am = today."""
    latest = read_json(DATA / "status" / "latest.json", {})
    return {l["name"]: l["status"] for l in latest.get("lifts", {}).values()}

SNOW_COLS = ["new_snow_12h", "new_snow_24h", "new_snow_48h", "new_snow_72h", "swe_24h", "swe_72h",
             "density_24h", "settlement_72h", "base_depth", "temp_max_24h", "temp_min_24h", "days_since_6in"]
AVY_COLS = ["avy_danger"]
OM_COLS = ["om_gust_night", "om_wind_night", "om_west_night", "om_snow_night", "om_snow_day", "om_snow_48h",
           "om_gust_day", "om_temp_day", "om_warming"]
PERSIST_COLS = ["open_yday", "frac_yday", "days_since_open", "zone_open_rate_30d"]
CAL_COLS = ["day_of_season", "weekend_or_holiday"]
ZONE_COLS = ["zone_code", "tier_code"]
FEATURES = SNOW_COLS + AVY_COLS + OM_COLS + PERSIST_COLS + CAL_COLS + ZONE_COLS

HOLIDAYS = {(12, 24), (12, 25), (12, 26), (12, 31), (1, 1)}  # plus MLK / Presidents Day below


def season_start(day: date) -> date:
    return date(day.year if day.month >= 9 else day.year - 1, 11, 15)


def is_holiday(day: date) -> bool:
    if (day.month, day.day) in HOLIDAYS:
        return True
    third_monday = day.weekday() == 0 and 15 <= day.day <= 21
    return third_monday and day.month in (1, 2)  # MLK Day, Presidents Day


def snotel_frame() -> pd.DataFrame:
    rows = read_snotel("snowbird")
    if not rows:
        return pd.DataFrame(columns=["snow_depth_in", "swe_in", "precip_accum_in", "temp_f"])
    df = pd.DataFrame(rows.values())
    df.index = pd.to_datetime(df.pop("ts_utc"), utc=True)
    return df.sort_index().astype(float)


def openmeteo_frame() -> pd.DataFrame:
    rows = read_openmeteo()
    if not rows:
        return pd.DataFrame(columns=["temp_f", "snow_in", "wind_mph", "gust_mph", "dir_deg"])
    df = pd.DataFrame(rows.values())
    df.index = pd.to_datetime(df.pop("ts_utc"), utc=True)
    return df.sort_index().apply(pd.to_numeric, errors="coerce")


def weather_table(days: Iterable[date], sn: Optional[pd.DataFrame] = None,
                  asof: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    sn = snotel_frame() if sn is None else sn
    days = sorted(set(days))
    if not days:
        return pd.DataFrame(columns=SNOW_COLS)
    # daily 24h totals over the whole span, for "days since last 6in storm"
    span = [days[0] - timedelta(days=31) + timedelta(days=i) for i in range((days[-1] - days[0]).days + 32)]
    daily = {d: snow_features(sn, d, asof) for d in span}
    new24 = pd.Series({d: f["new_snow_24h"] for d, f in daily.items()})
    om = openmeteo_frame()
    out = {}
    for d in days:
        f = dict(daily[d])
        f["days_since_6in"] = days_since_storm(new24, d)
        f.update(om_features(om, d, asof))
        out[d] = f
    return pd.DataFrame.from_dict(out, orient="index")


def avy_danger(day: date, asof: Optional[pd.Timestamp], avy: dict) -> float:
    """UAC Salt Lake danger (1-5) for `day`: that morning's forecast if it was out by `asof`,
    else the previous day's. Training rows (asof=None) use that morning's forecast."""
    def rating(d: date) -> float:
        r = avy.get(d.isoformat())
        try:
            v = float(r["danger_rating"]) if r else float("nan")
        except ValueError:
            return float("nan")
        return v if v >= 1 else float("nan")  # 0 / -1 = no rating
    r = avy.get(day.isoformat())
    if r and (asof is None or pd.Timestamp(r["published_utc"]) <= asof):
        return rating(day)
    return rating(day - timedelta(days=1))


def persistence_features(labels: pd.DataFrame, day: date, zone: str) -> dict:
    """What the zone did before `day`. Uses only labels from earlier days."""
    z = labels[(labels.zone == zone)]
    z = z[pd.to_datetime(z.date).dt.date < day]
    if z.empty:
        return {"open_yday": np.nan, "frac_yday": np.nan, "days_since_open": 60.0, "zone_open_rate_30d": np.nan}
    zd = z.assign(d=pd.to_datetime(z.date).dt.date).sort_values("d")
    last = zd.iloc[-1]
    gap = (day - last.d).days
    # Partial snapshots (subset of runs) may stand in for yesterday's state, but their open/closed
    # call is unreliable, so they never count toward "last opened" or the 30-day open rate.
    full = zd[zd.source != "backfill-partial"] if "source" in zd else zd
    recent = full[full.d >= day - timedelta(days=30)]
    opened = full[full.opened.astype(bool)]
    return {
        # yesterday's state, if we know it within 3 days (lifts can be on hold, data can have gaps)
        "open_yday": float(last.frac_close >= zones()[zone]["open_fraction"]) if gap <= 3 else np.nan,
        "frac_yday": float(last.frac_close) if gap <= 3 else np.nan,
        "days_since_open": float(min(60, (day - opened.iloc[-1].d).days)) if len(opened) else 60.0,
        "zone_open_rate_30d": float(recent.opened.mean()) if len(recent) else np.nan,
    }


def feature_rows(labels: pd.DataFrame, days: List[date], sn: Optional[pd.DataFrame] = None,
                 asof: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    wx = weather_table(days, sn, asof)
    avy = read_avalanche()
    from collectors.lifts_backfill import read as read_lifts
    lifts_hist = read_lifts()
    live_lifts = live_lift_sched() if asof is not None else {}
    zlist = list(zones())
    rows = []
    for d in days:
        for i, zid in enumerate(zlist):
            r = {"date": d.isoformat(), "zone": zid, **wx.loc[d].to_dict(), **persistence_features(labels, d, zid)}
            r["avy_danger"] = avy_danger(d, asof, avy)
            lift = zones()[zid]["access_lift"]
            hist = (lifts_hist.get(d.isoformat()) or {}).get(lift) or {}
            # Prediction rows read the live schedule; training rows the recorded pre-opening status.
            st = live_lifts.get(lift) if asof is not None and lift in live_lifts else hist.get("sched_6am")
            r["lift_sched"] = LIFT_SCHED.get((st or "").lower(), np.nan)
            r["lift_first_open"] = hist.get("first_open")
            r["day_of_season"] = float((d - season_start(d)).days)
            r["weekend_or_holiday"] = float(d.weekday() >= 5 or is_holiday(d))
            r["zone_code"] = float(i)
            r["tier_code"] = float(TIER_CODE[zones()[zid]["tier"]])
            rows.append(r)
    return pd.DataFrame(rows)


def training_table(labels: pd.DataFrame, sn: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    days = sorted({date.fromisoformat(d) for d in labels.date})
    X = feature_rows(labels, days, sn)
    y = labels[labels.source != "backfill-partial"][["date", "zone", "opened", "first_open", "source"]]
    # lift_first_open is a LABEL for the delay model, never a feature
    return X.merge(y, on=["date", "zone"], how="inner")
