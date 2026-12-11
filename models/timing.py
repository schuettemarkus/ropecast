"""Will terrain open late? Delay odds learned from when lifts actually started spinning.

Why: whether a zone opens is mostly "same as yesterday"; weather mostly decides WHEN.
ski-run-scraper logged every lift's status every 15-40 min since 2026-01-09, and our poller
logs every 15 min. A zone's access lift starting late is a rope-drop delay we can see.

Label: access lift first seen Open after 9:45am MT, AND seen not-open after 9:45 (polling gaps
otherwise fake late starts: before that guard, ~70% of "late" labels were gaps).

What the cleaned history says (2026-12-10): only 8 genuinely late days in 132. Overnight gusts
>40 mph -> 13% late vs 0.5% on calm nights; new snow showed NO lift delay (lifts spin on time
after storms; it is the terrain that stays roped, which lift data cannot see). With 8 events a
model does not beat the base rate, so:
  * DelayModel switches on only after MIN_LATE_DAYS distinct late days
  * until then, EmpiricalDelay reports the plain historical rate for similar overnight wind
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

LATE_AFTER_MIN = 9 * 60 + 45
MIN_DAYS = 30
MIN_LATE_DAYS = 20
GUST_BINS = [0, 20, 30, 40, 200]
WINDOWS = ["At lifts-up (~9am)", "Possible delay (9:45–11am)", "Likely delayed (late morning or later)"]


def is_late(first_open: str) -> int:
    return int(int(first_open[:2]) * 60 + int(first_open[3:5]) > LATE_AFTER_MIN)


def design(X: pd.DataFrame) -> np.ndarray:
    f = lambda k, v: X[k].fillna(v).values if k in X else np.full(len(X), float(v))
    ns24 = f("new_snow_24h", 0)
    return np.column_stack([
        np.clip(f("om_gust_night", 25) - 25, 0, None) / 10,   # overnight wind loading
        np.minimum(ns24, 30) / 10, (ns24 >= 12).astype(float),  # storm size, big-storm step
        f("om_snow_night", 0), f("om_snow_day", 0),           # still snowing?
        (X["tier_code"].values >= 2).astype(float),            # upper / steep terrain
        np.clip(f("avy_danger", 2) - 2, -1, 3),
    ])


def labels(train: pd.DataFrame) -> pd.DataFrame:
    """Rows where the zone opened and its access lift's first-open time (or our zone time) is known."""
    d = train[train["opened"].astype(bool)].copy()
    t = d["first_open"].where(d.get("source", "") == "live") if "first_open" in d else None
    d["t_open"] = t.fillna(d["lift_first_open"]) if t is not None else d["lift_first_open"]
    d = d[d["t_open"].astype(str).str.match(r"^\d\d:\d\d$")]
    d["late"] = d["t_open"].map(is_late)
    return d


class DelayModel:
    def __init__(self) -> None:
        self.model = None
        self.n_days = 0
        self.base_rate = float("nan")

    def fit(self, train: pd.DataFrame) -> "DelayModel":
        d = labels(train) if "lift_first_open" in train else pd.DataFrame()
        self.n_days = int(d["date"].nunique()) if len(d) else 0
        late_days = int(d[d["late"] == 1]["date"].nunique()) if len(d) else 0
        if self.n_days < MIN_DAYS or late_days < MIN_LATE_DAYS:
            return self
        self.base_rate = float(d["late"].mean())
        # strong regularisation won the backtest (C=0.1 beat 0.3 and 1.0)
        self.model = LogisticRegression(C=0.1, max_iter=3000).fit(design(d), d["late"].values)
        return self

    @property
    def active(self) -> bool:
        return self.model is not None

    def p_late(self, X: pd.DataFrame) -> List[float]:
        return [round(float(p), 3) for p in self.model.predict_proba(design(X))[:, 1]]


def window_for(p_late: float) -> str:
    return WINDOWS[0] if p_late < 0.3 else (WINDOWS[1] if p_late < 0.55 else WINDOWS[2])


class EmpiricalDelay:
    """Plain historical late-start rate for mornings with similar overnight gusts (no model)."""

    def __init__(self) -> None:
        self.table: List[tuple] = []  # (lo, hi, late, n)

    def fit(self, train: pd.DataFrame) -> "EmpiricalDelay":
        d = labels(train) if "lift_first_open" in train else pd.DataFrame()
        if d.empty:
            return self
        g = d["om_gust_night"]
        for lo, hi in zip(GUST_BINS, GUST_BINS[1:]):
            m = (g > lo) & (g <= hi)
            self.table.append((lo, hi, int(d.loc[m, "late"].sum()), int(m.sum())))
        return self

    @property
    def active(self) -> bool:
        return bool(self.table)

    def lookup(self, gust: float) -> dict:
        if gust != gust:  # NaN
            late, n = sum(t[2] for t in self.table), sum(t[3] for t in self.table)
            return {"p_late": round((late + 0.5) / (n + 1), 3), "late": late, "n": n, "bin": "all mornings"}
        for lo, hi, late, n in self.table:
            if lo < gust <= hi:
                label = f"overnight gusts {lo}-{hi} mph" if hi < 200 else f"overnight gusts over {lo} mph"
                return {"p_late": round((late + 0.5) / (n + 1), 3), "late": late, "n": n, "bin": label}
        return {"p_late": 0.0, "late": 0, "n": 0, "bin": "-"}
