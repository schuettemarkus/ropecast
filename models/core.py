"""Baselines, candidate models, calibration and time-based evaluation.

Rules for honesty:
  * time-based splits only (train on earlier days, test on later days); never random
  * every model is compared with two baselines: persistence and hand-written rules
  * probabilities are isotonic-calibrated on a later slice than the one they were fit on
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from features.build import FEATURES
from features.zones import zones

EPS = 1e-3


# --- baselines --------------------------------------------------------------
class Persistence:
    """P(open today) = empirical rate given whether the zone was open at close yesterday."""
    name = "persistence"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Persistence":
        oy = X.open_yday.fillna(0).values
        self.p1 = (y[oy == 1].sum() + 1) / ((oy == 1).sum() + 2)
        self.p0 = (y[oy == 0].sum() + 1) / ((oy == 0).sum() + 2)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(X.open_yday.fillna(0).values == 1, self.p1, self.p0)


class Rules(Persistence):
    """Persistence, then hand-written adjustments a patroller would nod at."""
    name = "rules"

    def predict_proba(self, X: pd.DataFrame, gust_mph: Optional[float] = None) -> np.ndarray:
        p = super().predict_proba(X).copy()
        exposed = X.tier_code.values >= 2  # upper + steep terrain
        ns24 = X.new_snow_24h.fillna(0).values
        p = np.where(exposed & (ns24 >= 12), p * 0.5, p)
        p = np.where(exposed & (ns24 >= 6) & (ns24 < 12), p * 0.75, p)
        # closed yesterday, but the storm is 2+ days old and the zone opened recently: patrol catches up
        catchup = (X.open_yday.fillna(0).values == 0) & (X.days_since_6in.values >= 2) & (X.days_since_open.values <= 7)
        p = np.where(catchup, np.maximum(p, 0.45), p)
        if gust_mph is not None and gust_mph >= 50:
            p = np.where(exposed, p * 0.5, p)
        return np.clip(p, EPS, 1 - EPS)


# --- candidate models -------------------------------------------------------
def make_gbm() -> HistGradientBoostingClassifier:
    cat = [FEATURES.index("zone_code"), FEATURES.index("tier_code")]
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, min_samples_leaf=25,
                                          l2_regularization=1.0, categorical_features=cat, random_state=0)


ANCHOR_NAMES = ["open_yday", "open_yday x new snow 24h", "open_yday x new snow 24h (exposed)", "open_yday x new snow 72h",
                "closed x days since 6in storm", "closed x log days since open", "closed x new snow 24h",
                "closed x exposed tier", "closed x share open yday", "zone 30-day open rate",
                "open_yday x temp max", "day of season"]
# Avalanche danger (avy_danger) was tried here on 2026-12-10 and made the walk-forward Brier worse
# (0.066 -> 0.075): with one season, danger is confounded with early season. The GBM still sees it.
# Re-test once a second season of ratings exists.


def anchor_features(X: pd.DataFrame) -> np.ndarray:
    """Persistence-anchored design: weather only modifies yesterday's state.

    Splits every effect by whether the zone was open at close yesterday, because
    "what closes an open zone" (new snow, wind) differs from "what opens a closed zone"
    (time since the storm, how long it has been shut).
    """
    oy = X["open_yday"].fillna(0).values
    c = 1 - oy
    ns24 = X["new_snow_24h"].fillna(0).values / 10
    ns72 = X["new_snow_72h"].fillna(0).values / 10
    ex = (X["tier_code"].values >= 2).astype(float)
    d6 = np.minimum(X["days_since_6in"].fillna(10).values, 10) / 5
    dso = np.log1p(np.minimum(X["days_since_open"].fillna(30).values, 30))
    return np.column_stack([
        oy, oy * ns24, oy * ns24 * ex, oy * ns72, c * d6, c * dso, c * ns24, c * ex,
        c * X["frac_yday"].fillna(0).values, X["zone_open_rate_30d"].fillna(0.5).values,
        oy * X["temp_max_24h"].fillna(25).values / 10, X["day_of_season"].values / 100,
    ])


def anchor_zone_features(X: pd.DataFrame) -> np.ndarray:
    """Anchored design plus per-zone habits: each zone gets its own "stays open" and "reopens"
    tendency (Thunder Bowl and Mineral steeps close again far more often than the groomers).
    Regularisation shrinks rarely-seen zones toward the shared effect."""
    oy = X["open_yday"].fillna(0).values
    Z = np.eye(len(zones()))[X["zone_code"].values.astype(int)]
    return np.hstack([anchor_features(X), Z * oy[:, None], Z * (1 - oy)[:, None]])


def make_logit():
    # C=0.3 and per-zone terms won the 2026-12-10 walk-forward comparison (Brier 0.0628 vs 0.0663 before).
    return make_pipeline(FunctionTransformer(anchor_zone_features), LogisticRegression(C=0.3, max_iter=4000))


@dataclass
class Calibrated:
    """A base model plus an isotonic map fit on a later, held-out slice."""
    kind: str
    base: object = None
    iso: Optional[IsotonicRegression] = None
    fill: Dict[str, float] = field(default_factory=dict)  # training medians, also the "typical day" for drivers

    def _X(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[FEATURES].copy()

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        return self.base.predict_proba(self._X(X))[:, 1]

    def unclipped(self, X: pd.DataFrame) -> np.ndarray:
        p = self.raw(X)
        return self.iso.predict(p) if self.iso is not None else p

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        # Never claim certainty about patrol decisions: the 95% cap also scored better than 98% in the backtest.
        return np.clip(self.unclipped(X), 0.05, 0.95)


def fit_calibrated(kind: str, df: pd.DataFrame, cal_frac: float = 0.25) -> Calibrated:
    """Fit on the earlier (1 - cal_frac) of days, calibrate on the latest cal_frac of days."""
    days = sorted(df.date.unique())
    # The logistic link is already Platt scaling, so the logit model fits on all days;
    # the GBM holds out the latest days to fit an isotonic map.
    cut = days[int(len(days) * (1 - cal_frac))] if (len(days) >= 20 and kind == "gbm") else None
    fit_df = df[df.date < cut] if cut else df
    m = Calibrated(kind, make_gbm() if kind == "gbm" else make_logit())
    m.fill = df[FEATURES].median(numeric_only=True).to_dict()
    m.base.fit(m._X(fit_df), fit_df.opened.astype(int).values)
    if cut and kind == "gbm":
        cal = df[df.date >= cut]
        y = cal.opened.astype(int).values
        if 0 < y.sum() < len(y):
            m.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(m.raw(cal), y)
    return m


# --- evaluation -------------------------------------------------------------
def scores(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    p = np.clip(p, EPS, 1 - EPS)
    return {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "accuracy": float(((p >= 0.5) == y).mean()), "n": int(len(y))}


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> List[dict]:
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.sum():
            out.append({"bin": f"{int(lo*100)}-{int(hi*100)}%", "predicted": float(p[m].mean()),
                        "observed": float(y[m].mean()), "n": int(m.sum())})
    return out


MODEL_NAMES = ("persistence", "rules", "gbm", "logit")


def walk_forward(df: pd.DataFrame, min_train_days: int = 40, step_days: int = 14) -> pd.DataFrame:
    """Expanding-window backtest: refit every `step_days`, predict the next block. Time order only."""
    days = sorted(df.date.unique())
    out = []
    for i in range(min_train_days, len(days), step_days):
        train = df[df.date < days[i]]
        test = df[df.date.isin(days[i:i + step_days])]
        ytr = train.opened.astype(int).values
        block = test[["date", "zone", "opened", "open_yday", "new_snow_24h"]].copy()
        block["persistence"] = Persistence().fit(train, ytr).predict_proba(test)
        block["rules"] = Rules().fit(train, ytr).predict_proba(test)
        block["gbm"] = fit_calibrated("gbm", train).predict_proba(test)
        block["logit"] = fit_calibrated("logit", train).predict_proba(test)
        out.append(block)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def evaluate(df: pd.DataFrame) -> dict:
    """Walk-forward backtest over all labeled history. Returns a JSON-able report."""
    df = df.dropna(subset=["open_yday"]).sort_values("date")
    bt = walk_forward(df)
    if bt.empty:
        return {"error": "not enough labeled days to backtest"}
    test = bt
    yte = test.opened.astype(int).values
    preds = {k: test[k].values for k in MODEL_NAMES}
    train = df[df.date < test.date.min()]
    report = {
        "method": "walk-forward: refit every 14 days on all earlier days, predict the next 14",
        "initial_train_days": [train.date.min(), train.date.max(), int(train.date.nunique())],
        "test_days": [test.date.min(), test.date.max(), int(test.date.nunique())],
        "base_rate_test": float(yte.mean()),
        "models": {k: scores(yte, p) for k, p in preds.items()},
        "calibration": {k: calibration_bins(yte, p) for k, p in preds.items()},
        "per_zone": {},
    }
    for zid in zones():
        m = (test.zone == zid).values
        if m.sum():
            report["per_zone"][zid] = {k: float(((p[m] >= 0.5) == yte[m]).mean()) for k, p in preds.items()}
            report["per_zone"][zid]["n"] = int(m.sum())
    # "changed" days are the hard part: zone state differs from yesterday
    ch = (test.open_yday.values != yte)
    report["models_on_change_days"] = {k: scores(yte[ch], p[ch]) for k, p in preds.items()} if ch.sum() else {}
    best = min(("gbm", "logit"), key=lambda k: report["models"][k]["brier"])
    report["chosen"] = best
    return report
