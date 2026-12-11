"""Weather feature derivation. Pure functions over pandas Series indexed by UTC timestamps."""
from __future__ import annotations

import math
import re
from datetime import date, datetime, time, timedelta
from typing import Dict, Optional

import numpy as np
import pandas as pd

from common import MT, UTC

ISSUE_TIME = time(6, 0)  # features are computed as of 6:00am MT on the forecast day


def issue_ts(day: date) -> pd.Timestamp:
    """6:00am America/Denver on `day`, as a UTC Timestamp (DST-correct)."""
    return pd.Timestamp(datetime.combine(day, ISSUE_TIME, MT)).tz_convert(UTC)


def storm_total(depth: pd.Series, at: pd.Timestamp, hours: int) -> float:
    """New snow (inches) over the `hours` before `at`.

    Depth is smoothed with a trailing 3-hour median (damps sensor jitter); new snow is
    the current smoothed depth minus the lowest smoothed depth in the window. Robust to +/-1" noise; settlement during the storm
    makes it a slight underestimate, which matches how storm totals are usually quoted.
    """
    win = depth[(depth.index > at - pd.Timedelta(hours=hours)) & (depth.index <= at)].dropna()
    if len(win) < max(3, hours // 4):
        return float("nan")
    smooth = win.rolling(3, min_periods=1, center=False).median()
    return float(max(0.0, smooth.iloc[-1] - smooth.min()))


def window_delta(accum: pd.Series, at: pd.Timestamp, hours: int) -> float:
    """Increase of an accumulating series (precip) over the window, never negative."""
    win = accum[(accum.index >= at - pd.Timedelta(hours=hours)) & (accum.index <= at)].dropna()
    if len(win) < 2:
        return float("nan")
    return float(max(0.0, win.iloc[-1] - win.iloc[0]))


def settlement(depth: pd.Series, at: pd.Timestamp, hours: int = 72) -> float:
    win = depth[(depth.index > at - pd.Timedelta(hours=hours)) & (depth.index <= at)].dropna()
    if len(win) < 3:
        return float("nan")
    return float(max(0.0, win.max() - win.iloc[-3:].median()))


def snow_features(sn: pd.DataFrame, day: date, asof: Optional[pd.Timestamp] = None) -> Dict[str, float]:
    """sn: SNOTEL hourly frame (UTC index) with snow_depth_in, precip_accum_in, temp_f.

    Computed as of 6am MT on `day`, or `asof` if earlier (preliminary forecasts issued the day before).
    """
    at = issue_ts(day) if asof is None else min(issue_ts(day), asof)
    depth, prec, temp = sn["snow_depth_in"], sn["precip_accum_in"], sn["temp_f"]
    f = {f"new_snow_{h}h": storm_total(depth, at, h) for h in (12, 24, 48, 72)}
    f.update({f"swe_{h}h": window_delta(prec, at, h) for h in (24, 72)})
    f["density_24h"] = f["swe_24h"] / f["new_snow_24h"] if f["new_snow_24h"] and f["new_snow_24h"] >= 2 else float("nan")
    f["settlement_72h"] = settlement(depth, at)
    recent = depth[(depth.index <= at) & (depth.index > at - pd.Timedelta(hours=3))].dropna()
    f["base_depth"] = float(recent.median()) if len(recent) else float("nan")
    t24 = temp[(temp.index > at - pd.Timedelta(hours=24)) & (temp.index <= at)].dropna()
    f["temp_max_24h"] = float(t24.max()) if len(t24) else float("nan")
    f["temp_min_24h"] = float(t24.min()) if len(t24) else float("nan")
    return f


def days_since_storm(daily_new_snow: pd.Series, day: date, threshold: float = 6.0, cap: int = 30) -> float:
    """Days since the last 24h period with >= threshold inches, as of `day` (index: dates)."""
    past = daily_new_snow[[d for d in daily_new_snow.index if d <= day]]
    hits = [d for d, v in past.items() if v is not None and not math.isnan(v) and v >= threshold]
    if not hits:
        return float(cap)
    return float(min(cap, (day - max(hits)).days))


# --- wind ------------------------------------------------------------------
def wind_loading(speed: pd.Series, gust: pd.Series, direction: pd.Series, day: date,
                 start_hour: int = 18, end_hour: int = 6) -> Dict[str, Optional[float]]:
    """Overnight wind loading window: 6pm MT the day before -> 6am MT `day`.

    Returns max gust, mean speed, and the speed-weighted vector-mean direction
    (the direction wind blew FROM; snow loads onto the opposite, lee, aspects).
    """
    start = pd.Timestamp(datetime.combine(day - timedelta(days=1), time(start_hour), MT)).tz_convert(UTC)
    end = pd.Timestamp(datetime.combine(day, time(end_hour), MT)).tz_convert(UTC)

    def cut(s: pd.Series) -> pd.Series:
        return s[(s.index >= start) & (s.index <= end)].dropna()

    sp, gu, di = cut(speed), cut(gust), cut(direction)
    out: Dict[str, Optional[float]] = {"gust_max": float(gu.max()) if len(gu) else None,
                                       "speed_mean": float(sp.mean()) if len(sp) else None, "dir_from": None}
    both = pd.concat([sp.rename("s"), di.rename("d")], axis=1).dropna()
    if len(both):
        rad = np.deg2rad(both["d"])
        u, v = (both["s"] * np.sin(rad)).sum(), (both["s"] * np.cos(rad)).sum()
        if abs(u) + abs(v) > 1e-9:
            out["dir_from"] = float((math.degrees(math.atan2(u, v)) + 360) % 360)
    return out


def compass(deg: Optional[float]) -> str:
    if deg is None:
        return "?"
    pts = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return pts[int(((deg % 360) + 22.5) // 45) % 8]


# --- NWS gridpoint forecast ------------------------------------------------
def iso_hours(dur: str) -> int:
    """'PT6H' -> 6, 'P1DT6H' -> 30, 'P2D' -> 48."""
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?)?", dur)
    if not m:
        raise ValueError(f"bad ISO duration {dur!r}")
    return int(m.group(1) or 0) * 24 + int(m.group(2) or 0)


def _expand(values: list) -> pd.Series:
    """NWS gridpoint values use 'start/duration' intervals; repeat each value hourly."""
    idx, vals = [], []
    for v in values:
        start_s, dur = v["validTime"].split("/")
        start = pd.Timestamp(start_s).tz_convert(UTC)
        for i in range(max(1, iso_hours(dur))):
            idx.append(start + pd.Timedelta(hours=i))
            vals.append(v["value"])
    return pd.Series(vals, index=pd.DatetimeIndex(idx), dtype=float).sort_index()


def nws_day_summary(snap: dict, day: date) -> Dict[str, Optional[float]]:
    """Forecast for lift hours (6am-4pm MT) of `day`: snow (in), max gust (mph), mean wind dir, temps (F)."""
    start = pd.Timestamp(datetime.combine(day, time(6), MT)).tz_convert(UTC)
    end = pd.Timestamp(datetime.combine(day, time(16), MT)).tz_convert(UTC)
    overnight = pd.Timestamp(datetime.combine(day - timedelta(days=1), time(18), MT)).tz_convert(UTC)
    out: Dict[str, Optional[float]] = {}
    try:
        snow = snap["snowfallAmount"]["values"]
        # amounts are totals per interval: assign each interval to its start hour
        s = pd.Series([v["value"] for v in snow], index=pd.DatetimeIndex([pd.Timestamp(v["validTime"].split("/")[0]) for v in snow]).tz_convert(UTC))
        out["snow_overnight_in"] = float(s[(s.index >= overnight) & (s.index < start)].sum() / 25.4)
        out["snow_day_in"] = float(s[(s.index >= start) & (s.index < end)].sum() / 25.4)
        g = _expand(snap["windGust"]["values"])
        g = g[(g.index >= overnight) & (g.index < end)]
        out["gust_max_mph"] = float(g.max() / 1.609) if len(g) else None
        d = _expand(snap["windDirection"]["values"])
        sp = _expand(snap["windSpeed"]["values"])
        wl = wind_loading(sp, g, d, day, end_hour=16)
        out["wind_dir"] = compass(wl["dir_from"])
        t = _expand(snap["temperature"]["values"])
        t = t[(t.index >= start) & (t.index < end)]
        out["temp_high_f"] = float(t.max() * 9 / 5 + 32) if len(t) else None
    except (KeyError, ValueError, TypeError):
        pass
    return out
