"""Fit the chosen model on all history and produce a forecast for one day, with drivers."""
from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from features.build import FEATURES
from features.zones import zones
from models.core import Calibrated, Persistence, Rules, fit_calibrated

# Driver groups: features we swap to a "typical day" together, and how to say it in English.
GROUPS = {
    "storm": ["new_snow_12h", "new_snow_24h", "new_snow_48h", "new_snow_72h", "swe_24h", "swe_72h", "density_24h"],
    "avalanche": ["avy_danger"],
    "yesterday": ["open_yday", "frac_yday"],
    "since_open": ["days_since_open"],
    "since_storm": ["days_since_6in"],
    "pack": ["settlement_72h", "base_depth", "temp_max_24h", "temp_min_24h"],
    "habit": ["zone_open_rate_30d"],
    "season": ["day_of_season"],
    "calendar": ["weekend_or_holiday"],
}


def describe(group: str, r: pd.Series) -> str:
    f = lambda v, d=0: "?" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    if group == "storm":
        return f'{f(r.new_snow_24h)}" new snow in 24h ({f(r.new_snow_72h)}" in 72h)'
    if group == "avalanche":
        names = {1: "Low", 2: "Moderate", 3: "Considerable", 4: "High", 5: "Extreme"}
        return f"Avalanche danger {names.get(int(r.avy_danger), '?')} ({int(r.avy_danger)}/5)" if r.avy_danger == r.avy_danger else "No avalanche rating"
    if group == "yesterday":
        if np.isnan(r.frac_yday):
            return "No status data for yesterday"
        return "Open at close yesterday" if r.open_yday == 1 else f"Closed yesterday ({r.frac_yday:.0%} of runs open)"
    if group == "since_open":
        d = int(r.days_since_open)
        return "Open on recent days" if d <= 1 else ("Not open in 60+ days" if d >= 60 else f"Last open {d} days ago")
    if group == "since_storm":
        d = int(r.days_since_6in)
        return "6\"+ storm in the last day" if d <= 1 else (f"{d} days since a 6\"+ storm" if d < 30 else "No 6\"+ storm in 30 days")
    if group == "pack":
        return f'Snowpack settled {f(r.settlement_72h)}" in 72h, high {f(r.temp_max_24h)}°F'
    if group == "habit":
        return f"Open {f(r.zone_open_rate_30d * 100 if r.zone_open_rate_30d == r.zone_open_rate_30d else None)}% of days in the last 30"
    if group == "season":
        return f"Day {int(r.day_of_season)} of the season"
    if group == "calendar":
        return "Weekend / holiday" if r.weekend_or_holiday else "Weekday"
    return group


def drivers(model: Calibrated, X: pd.DataFrame, typical: Dict[str, float], top: int = 3) -> List[List[dict]]:
    """Occlusion attribution: change in P(open) when a feature group is reset to a typical day."""
    # unclipped, so drivers still show for zones pinned at the 2%/98% display limits
    base = model.unclipped(X)
    deltas = {}
    for g, cols in GROUPS.items():
        Xg = X.copy()
        for c in cols:
            Xg[c] = typical.get(c, np.nan)
        deltas[g] = base - model.unclipped(Xg)
    out = []
    for i in range(len(X)):
        ranked = sorted(GROUPS, key=lambda g: -abs(deltas[g][i]))
        out.append([{"group": g, "text": describe(g, X.iloc[i]), "effect": round(float(deltas[g][i]), 3)}
                    for g in ranked[:top] if abs(deltas[g][i]) >= 0.005])
    return out


def opening_window(p: float, tier: str, r: pd.Series, gust_mph: Optional[float], timing_hist: pd.DataFrame) -> dict:
    """Expected opening window.

    Uses our own observed first-open times once a zone has >= 8 live days of them;
    until then a transparent heuristic (labelled as such in the UI).
    """
    if p < 0.15:
        return {"label": "Unlikely today", "method": "-"}
    ns = 0.0 if np.isnan(r.new_snow_24h) else r.new_snow_24h
    hist = timing_hist[timing_hist.zone == r.zone].first_open.dropna() if not timing_hist.empty else pd.Series(dtype=str)
    if len(hist) >= 8:
        mins = sorted(int(t[:2]) * 60 + int(t[3:]) for t in hist)
        med = mins[len(mins) // 2]
        lab = "At lifts-up (~9am)" if med <= 9 * 60 + 15 else ("Late morning" if med <= 11 * 60 + 30 else "Midday or later")
        return {"label": lab, "method": f"median of {len(hist)} observed days"}
    exposed = tier in ("upper", "steep")
    windy = gust_mph is not None and gust_mph >= 45
    if r.open_yday == 1 and ns < 4 and not windy:
        lab = "At lifts-up (~9am)"
    elif ns >= 12 or (exposed and (ns >= 6 or windy)):
        lab = "Midday or later" if exposed else "Late morning"
    elif ns >= 4 or windy or r.open_yday != 1:
        lab = "Late morning (10:30–noon)" if exposed else "Mid-morning"
    else:
        lab = "At lifts-up (~9am)"
    return {"label": lab, "method": "heuristic (no timing history yet)"}


def forecast(train_df: pd.DataFrame, today_X: pd.DataFrame, kind: str, gust_mph: Optional[float],
             timing_hist: pd.DataFrame) -> List[dict]:
    train_df = train_df.dropna(subset=["open_yday"])
    y = train_df.opened.astype(int).values
    model = fit_calibrated(kind, train_df)
    p = model.predict_proba(today_X)
    p_persist = Persistence().fit(train_df, y).predict_proba(today_X)
    p_rules = Rules().fit(train_df, y).predict_proba(today_X, gust_mph=gust_mph)
    # "typical day" = closed-zone medians would bias; use all-history medians per feature
    typical = train_df[FEATURES].median(numeric_only=True).to_dict()
    # yesterday's state is binary; reset it to the average so both open and closed zones show its pull
    typical["open_yday"], typical["frac_yday"] = float(train_df.open_yday.mean()), float(train_df.frac_yday.mean())
    drv = drivers(model, today_X, typical)
    out = []
    for i, (_, r) in enumerate(today_X.iterrows()):
        z = zones()[r.zone]
        out.append({
            "zone": r.zone, "name": z["name"], "tier": z["tier"], "access_lift": z["access_lift"],
            "open_fraction": z["open_fraction"],
            "p_open": round(float(p[i]), 3), "p_persistence": round(float(p_persist[i]), 3),
            "p_rules": round(float(p_rules[i]), 3), "window": opening_window(float(p[i]), z["tier"], r, gust_mph, timing_hist),
            "drivers": drv[i],
            "inputs": {k: (None if pd.isna(r[k]) else round(float(r[k]), 2)) for k in FEATURES},
        })
    return out
