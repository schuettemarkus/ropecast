"""When does a zone open? A model over our own logged opening times.

Why this exists: whether a zone opens at all is mostly "same as yesterday". Weather mostly
decides WHEN it opens (storm and wind delays), and end-of-day history cannot see that.
Our 15-minute status log records each zone's first-open time, and this model learns from it.

It switches itself on once the log holds enough opening times (MIN_DAYS distinct days and at
least two different buckets); until then forecasts use the stated heuristic in models/forecast.py.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

BUCKETS = ["At lifts-up (~9am)", "Mid-morning (by 11am)", "Midday (11am–1pm)", "Afternoon (after 1pm)"]
EDGES_MIN = [9 * 60 + 15, 11 * 60, 13 * 60]  # first-open time boundaries, minutes after midnight MT
MIN_DAYS = 15
MIN_ROWS = 40


def bucket(first_open: str) -> int:
    m = int(first_open[:2]) * 60 + int(first_open[3:5])
    return int(np.searchsorted(EDGES_MIN, m, side="left"))  # boundaries inclusive: 11:00 is "by 11am"


def design(X: pd.DataFrame) -> np.ndarray:
    tier = X["tier_code"].values.astype(int)
    f = lambda k, v: X[k].fillna(v).values if k in X else np.full(len(X), v)
    return np.column_stack([
        np.eye(4)[tier],                                   # lower / mid / upper / steep
        np.minimum(f("new_snow_24h", 0), 30) / 10,
        np.minimum(f("new_snow_12h", 0), 20) / 10,
        f("om_gust_night", 25) / 10,
        f("om_snow_night", 0), f("om_snow_day", 0),
        f("open_yday", 0),
        (np.minimum(f("days_since_6in", 10), 10) <= 1).astype(float),
        np.clip(f("avy_danger", 2) - 2, -1, 3),
    ])


class TimingModel:
    def __init__(self) -> None:
        self.model: Optional[LogisticRegression] = None
        self.classes: List[int] = []
        self.n_days = 0
        self.n_rows = 0

    def fit(self, train: pd.DataFrame) -> "TimingModel":
        """train: feature rows with `first_open` (HH:MM) from live labels of days the zone opened."""
        d = train[train["first_open"].notna() & (train["source"] == "live")] if "source" in train else train
        d = d[d["first_open"].astype(str).str.match(r"^\d\d:\d\d$")]
        self.n_days, self.n_rows = int(d["date"].nunique()), len(d)
        if self.n_days < MIN_DAYS or self.n_rows < MIN_ROWS:
            return self
        y = d["first_open"].map(bucket).values
        if len(set(y)) < 2:
            return self
        self.model = LogisticRegression(C=0.5, max_iter=3000).fit(design(d), y)
        self.classes = list(self.model.classes_)
        return self

    @property
    def active(self) -> bool:
        return self.model is not None

    def predict(self, X: pd.DataFrame) -> List[Dict[str, float]]:
        P = self.model.predict_proba(design(X))
        out = []
        for row in P:
            probs = {BUCKETS[c]: float(p) for c, p in zip(self.classes, row)}
            out.append({b: round(probs.get(b, 0.0), 3) for b in BUCKETS})
        return out
