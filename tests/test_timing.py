"""Delay model: off without enough history; learns that wind and big storms mean late openings."""
from __future__ import annotations

import pandas as pd

from collectors.lifts_backfill import parse_day, summarize
from models.timing import MIN_DAYS, WINDOWS, DelayModel, EmpiricalDelay, is_late, window_for


def test_late_cutoff_absorbs_polling_lag():
    assert is_late("09:00") == 0 and is_late("09:40") == 0 and is_late("09:45") == 0
    assert is_late("09:50") == 1 and is_late("13:17") == 1


def rows(n_days: int) -> pd.DataFrame:
    out = []
    for d in range(n_days):
        storm = d % 3 == 0
        for tier in range(4):
            out.append({"date": f"2027-{1 + d // 28:02d}-{1 + d % 28:02d}", "tier_code": float(tier), "opened": True,
                        "source": "backfill", "first_open": None,
                        "new_snow_24h": 14.0 if storm else 0.0, "om_gust_night": 50.0 if storm else 12.0,
                        "om_snow_night": 2.0 if storm else 0.0, "om_snow_day": 0.5 if storm else 0.0, "avy_danger": 3.0 if storm else 2.0,
                        "lift_first_open": ("11:30" if storm else "09:05")})
    return pd.DataFrame(out)


def test_inactive_until_enough_days():
    assert not DelayModel().fit(rows(MIN_DAYS - 1)).active
    assert not DelayModel().fit(rows(45)).active  # 15 late days < MIN_LATE_DAYS


def test_learns_storm_delays():
    df = rows(66)  # 22 late days: above MIN_LATE_DAYS
    m = DelayModel().fit(df)
    assert m.active
    calm, storm = df[df.new_snow_24h == 0].head(1), df[df.new_snow_24h > 0].head(1)
    assert m.p_late(storm)[0] > 0.5 > m.p_late(calm)[0]
    assert window_for(m.p_late(calm)[0]) == WINDOWS[0]


def test_live_zone_time_wins_over_lift_time():
    df = rows(45)
    df.loc[0, ["source", "first_open"]] = ["live", "09:00"]  # our own log says on time
    from models.timing import labels
    assert labels(df).iloc[0]["late"] == 0


def test_lift_day_summary_tracks_hold_and_first_open():
    lines = "\n".join([
        '{"timestamp":"2026-12-09T14:00:00Z","name":"Aerial Tram","status":"expected"}',   # 7:00 MST
        '{"timestamp":"2026-12-09T15:47:00Z","name":"Aerial Tram","status":"on_hold"}',    # 8:47
        '{"timestamp":"2026-12-09T20:02:00Z","name":"Aerial Tram","status":"on_hold"}',    # 13:02, still holding
        '{"timestamp":"2026-12-09T20:17:00Z","name":"Aerial Tram","status":"Open"}',       # 13:17
    ])
    s = parse_day(lines)["Aerial Tram"]
    assert s["sched_6am"] == "expected" and s["on_hold"] and s["first_open"] == "13:17"


def test_polling_gap_does_not_fake_a_late_start():
    lines = "\n".join([
        '{"timestamp":"2026-01-20T15:30:00Z","name":"Gadzoom","status":"expected"}',  # 8:30
        '{"timestamp":"2026-01-20T17:47:00Z","name":"Gadzoom","status":"Open"}',      # 10:47, nothing seen in between
    ])
    assert parse_day(lines)["Gadzoom"]["first_open"] == "09:45"
    lines = lines.replace("Open", "expected") + '\n{"timestamp":"2026-01-20T18:02:00Z","name":"Gadzoom","status":"Open"}'
    assert parse_day(lines)["Gadzoom"]["first_open"] == "11:02"  # seen closed at 10:47: genuinely late


def test_empirical_delay_rates_by_overnight_gust():
    e = EmpiricalDelay().fit(rows(45))
    windy, calm = e.lookup(50.0), e.lookup(12.0)
    assert windy["p_late"] > 0.9 and calm["p_late"] < 0.05 and windy["n"] == 15 * 4
