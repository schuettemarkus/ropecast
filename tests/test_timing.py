"""Timing model: stays off until the log is big enough, then learns that storms delay openings."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models.timing import BUCKETS, MIN_DAYS, TimingModel, bucket


def test_buckets():
    assert bucket("09:00") == 0 and bucket("09:15") == 0 and bucket("09:30") == 1
    assert bucket("11:00") == 1 and bucket("12:10") == 2 and bucket("14:45") == 3


def rows(n_days: int, rng: np.random.Generator) -> pd.DataFrame:
    out = []
    for d in range(n_days):
        storm = d % 3 == 0
        for tier in range(4):
            late = storm and tier >= 2
            out.append({"date": f"2027-01-{d + 1:02d}", "tier_code": float(tier), "source": "live",
                        "new_snow_24h": 14.0 if storm else 0.0, "new_snow_12h": 8.0 if storm else 0.0,
                        "om_gust_night": 45.0 if storm else 15.0, "om_snow_night": 2.0 if storm else 0.0,
                        "om_snow_day": 0.5 if storm else 0.0, "open_yday": 1.0, "days_since_6in": 0.0 if storm else 5.0,
                        "avy_danger": 3.0 if storm else 2.0,
                        "first_open": ("12:30" if late else ("10:15" if storm else "09:00"))})
    return pd.DataFrame(out)


def test_inactive_until_enough_days():
    m = TimingModel().fit(rows(MIN_DAYS - 1, np.random.default_rng(0)))
    assert not m.active


def test_learns_storm_delays():
    df = rows(24, np.random.default_rng(0))
    m = TimingModel().fit(df)
    assert m.active
    calm_steep = df[(df.new_snow_24h == 0) & (df.tier_code == 3)].head(1)
    storm_steep = df[(df.new_snow_24h > 0) & (df.tier_code == 3)].head(1)
    pc, ps = m.predict(calm_steep)[0], m.predict(storm_steep)[0]
    assert max(pc, key=pc.get) == BUCKETS[0]
    assert max(ps, key=ps.get) == BUCKETS[2]
    assert abs(sum(ps.values()) - 1) < 1e-6
