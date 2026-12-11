"""Feature derivation tests: storm totals, wind loading windows, America/Denver time handling."""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from collectors.snowbird import diff_events, parse_markdown_table
from collectors.weather import parse_snotel_csv
from common import MT, UTC
from features.labels import live_labels
from features.weather import (compass, days_since_storm, issue_ts, iso_hours, nws_day_summary, settlement,
                              storm_total, wind_loading, window_delta)


def hourly(values, end: pd.Timestamp) -> pd.Series:
    idx = pd.date_range(end=end, periods=len(values), freq="h")
    return pd.Series(values, index=idx, dtype=float)


# --- time zones --------------------------------------------------------------
def test_issue_time_is_6am_mountain_in_winter_and_summer_time():
    assert issue_ts(date(2026, 1, 15)) == pd.Timestamp("2026-01-15 13:00", tz="UTC")  # MST = UTC-7
    assert issue_ts(date(2026, 4, 1)) == pd.Timestamp("2026-04-01 12:00", tz="UTC")   # MDT = UTC-6


def test_snotel_timestamps_are_fixed_standard_time_all_year():
    text = "#comment\nDate,SNWD,WTEQ,PREC,TOBS\n2026-04-01 06:00,50,20.1,30.0,28.0\n"
    row = parse_snotel_csv(text)[0]
    assert row["ts_utc"] == "2026-04-01T13:00+00:00"  # SNOTEL ignores DST: 06:00 local std = 13:00Z
    assert row["snow_depth_in"] == 50 and row["temp_f"] == 28.0


def test_blank_snotel_values_become_none():
    row = parse_snotel_csv("Date,a,b,c,d\n2026-01-01 00:00,,1.0,,\n")[0]
    assert row["snow_depth_in"] is None and row["precip_accum_in"] is None


# --- storm totals ---------------------------------------------------------------
def test_storm_total_counts_new_snow_and_ignores_jitter():
    at = pd.Timestamp("2026-01-15 13:00", tz="UTC")
    flat = hourly([40, 41, 40, 41, 40, 41, 40, 40] * 3, at)
    assert storm_total(flat, at, 24) <= 1.0
    storm = hourly([40] * 12 + list(np.linspace(40, 58, 12)), at)
    assert storm_total(storm, at, 24) == pytest.approx(18 - 1.6, abs=1.0)  # median of last 3 damps the newest reading


def test_storm_total_never_negative_during_settlement():
    at = pd.Timestamp("2026-01-15 13:00", tz="UTC")
    assert storm_total(hourly(list(np.linspace(60, 52, 24)), at), at, 24) == 0.0
    assert settlement(hourly(list(np.linspace(60, 52, 72)), at), at) == pytest.approx(8, abs=0.5)


def test_storm_total_nan_when_sensor_offline():
    at = pd.Timestamp("2026-01-15 13:00", tz="UTC")
    assert np.isnan(storm_total(hourly([np.nan] * 24, at), at, 24))


def test_window_delta_uses_accumulated_precip():
    at = pd.Timestamp("2026-01-15 13:00", tz="UTC")
    s = hourly([10.0] * 12 + [10.5] * 6 + [11.2] * 7, at)
    assert window_delta(s, at, 24) == pytest.approx(1.2)


def test_days_since_storm():
    s = pd.Series({date(2026, 1, d): v for d, v in [(1, 2), (2, 10), (3, 0), (4, 1), (5, 0)]})
    assert days_since_storm(s, date(2026, 1, 5)) == 3
    assert days_since_storm(s, date(2026, 1, 1)) == 30  # none yet -> cap


# --- wind loading ------------------------------------------------------------------
def test_wind_loading_window_is_6pm_to_6am_mountain():
    day = date(2026, 1, 15)
    end = pd.Timestamp(datetime(2026, 1, 15, 12, tzinfo=MT)).tz_convert(UTC)
    idx = pd.date_range(end=end, periods=48, freq="h")
    gust = pd.Series(20.0, index=idx)
    gust[pd.Timestamp(datetime(2026, 1, 15, 2, tzinfo=MT)).tz_convert(UTC)] = 65  # 2am: inside
    gust[pd.Timestamp(datetime(2026, 1, 15, 9, tzinfo=MT)).tz_convert(UTC)] = 90  # 9am: outside
    gust[pd.Timestamp(datetime(2026, 1, 14, 15, tzinfo=MT)).tz_convert(UTC)] = 80  # 3pm day before: outside
    speed = pd.Series(25.0, index=idx)
    direction = pd.Series(270.0, index=idx)
    out = wind_loading(speed, gust, direction, day)
    assert out["gust_max"] == 65
    assert out["dir_from"] == pytest.approx(270)


def test_vector_mean_direction_wraps_north():
    idx = pd.date_range("2026-01-15 01:00", periods=10, freq="h", tz="UTC")
    d = pd.Series([350.0, 10.0] * 5, index=idx)
    out = wind_loading(pd.Series(10.0, index=idx), pd.Series(15.0, index=idx), d, date(2026, 1, 14), 0, 23)
    assert compass(out["dir_from"]) == "N"  # naive mean would say 180 (S)


def test_iso_durations():
    assert iso_hours("PT6H") == 6 and iso_hours("P1DT6H") == 30 and iso_hours("P2D") == 48 and iso_hours("PT1H") == 1


def test_nws_summary_splits_overnight_and_lift_hours():
    day = date(2026, 1, 15)
    snap = {
        # 6pm-midnight MT the night before (01:00Z-07:00Z), and 6am-noon MT (13:00Z-19:00Z)
        "snowfallAmount": {"values": [{"validTime": "2026-01-15T01:00:00+00:00/PT6H", "value": 50.8},
                                      {"validTime": "2026-01-15T13:00:00+00:00/PT6H", "value": 25.4}]},
        "windGust": {"values": [{"validTime": "2026-01-15T01:00:00+00:00/PT12H", "value": 80.45}]},
        "windSpeed": {"values": [{"validTime": "2026-01-15T01:00:00+00:00/PT12H", "value": 40}]},
        "windDirection": {"values": [{"validTime": "2026-01-15T01:00:00+00:00/PT12H", "value": 270}]},
        "temperature": {"values": [{"validTime": "2026-01-15T13:00:00+00:00/PT10H", "value": -10}]},
    }
    s = nws_day_summary(snap, day)
    assert s["snow_overnight_in"] == pytest.approx(2.0)
    assert s["snow_day_in"] == pytest.approx(1.0)
    assert s["gust_max_mph"] == pytest.approx(50, abs=0.1)
    assert s["wind_dir"] == "W" and s["temp_high_f"] == pytest.approx(14)


# --- status feed + labels ------------------------------------------------------------
FEED = """Intro text.

| Name | Sector | Status | Difficulty |
|---|---|---|---|
| Upper Cirque | Peruvian Gulch | open | extreme |
| Rothman Way | Peruvian Gulch | closed | N/A |
| Rothman Way | Lower Peruvian Gulch Trails | closed | more_difficult |

Trailing text."""


def test_parse_markdown_table():
    rows = parse_markdown_table(FEED)
    assert len(rows) == 3 and rows[0]["name"] == "Upper Cirque" and rows[1]["difficulty"] is None


def test_diff_events_only_reports_changes():
    ts = datetime(2026, 1, 15, 17, tzinfo=UTC)
    old = {"a": {"name": "A", "sector": "S", "status": "closed"}, "b": {"name": "B", "sector": "S", "status": "open"}}
    new = {"a": {"name": "A", "sector": "S", "status": "open"}, "b": {"name": "B", "sector": "S", "status": "open"}}
    ev = diff_events(old, new, "trail", ts)
    assert [(e["key"], e["old_status"], e["new_status"]) for e in ev] == [("a", "closed", "open")]
    assert ev[0]["ts_mt"].startswith("2026-01-15T10:00")


def test_live_labels_first_open_time_in_mountain_time():
    # Cirque zone has 6 runs with open_fraction 0.5 -> needs 3 open.
    runs = ["Cirque Traverse", "Upper Cirque", "Middle Cirque", "Lower Cirque", "Great Scott", "Thanks for the Memories"]
    def ev(ts_mt: datetime, name: str, status: str) -> dict:
        return {"ts_utc": ts_mt.astimezone(UTC).isoformat(), "kind": "trail", "key": f"pg/{name}", "name": name,
                "sector": "Peruvian Gulch", "old_status": "", "new_status": status}
    d = datetime(2026, 1, 15, tzinfo=MT)
    events = [ev(d.replace(hour=6), r, "closed") for r in runs]
    events += [ev(d.replace(hour=10, minute=45), r, "open") for r in runs[:2]]
    events += [ev(d.replace(hour=11, minute=30), runs[2], "open")]
    cov = {"2026-01-15": {"first_poll": d.replace(hour=6).isoformat(), "last_poll": d.replace(hour=16, minute=45).isoformat(), "polls": 40}}
    lab = live_labels(events, cov).set_index("zone")
    assert bool(lab.loc["cirque", "opened"]) is True
    assert lab.loc["cirque", "first_open"] == "11:30"
    assert bool(lab.loc["baldy", "opened"]) is False


def test_live_labels_without_morning_coverage_give_close_only_labels():
    d = datetime(2026, 1, 15, tzinfo=MT)
    events = [{"ts_utc": d.replace(hour=12).astimezone(UTC).isoformat(), "kind": "trail", "key": "x", "name": "Upper Cirque",
               "sector": "Peruvian Gulch", "old_status": "", "new_status": "open"}]
    cov = {"2026-01-15": {"first_poll": d.replace(hour=12).isoformat(), "last_poll": d.replace(hour=16).isoformat(), "polls": 9}}
    lab = live_labels(events, cov).set_index("zone")
    assert lab.loc["cirque", "source"] == "live-close" and lab.loc["cirque", "first_open"] is None
    # only one of Cirque's runs was reported, and it is open -> share of REPORTED runs is 100%
    assert lab.loc["cirque", "frac_close"] == 1.0
    cov["2026-01-15"]["last_poll"] = d.replace(hour=13).isoformat()  # never saw the close
    assert live_labels(events, cov).empty
