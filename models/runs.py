"""Run-level outlook: which closed runs could open tomorrow?

For each run closed at the last observation:
  zone open now     P(run opens) = this run's history of reopening the next day after a day its zone
                    was open and it was closed, shrunk toward the zone's average
  zone closed now   P(run opens) = P(zone opens tomorrow, from the zone model)
                                   x how often this run is open when its zone counts as open

History = end-of-day run states (2025-26 backfill + this season, our own log winning).
Calibration was checked on the 2025-26 history; see check() and the README.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

from features.labels import OPEN, run_states_by_day, zone_fracs
from features.zones import zone_of, zones

PRIOR_N = 10  # shrinkage strength toward the zone average


def run_stats(hist: Dict[str, Dict[str, tuple]], before: Optional[str] = None) -> Tuple[dict, dict, dict]:
    """reopen[run] = (k, n): closed on day t, zone open on t+1, run open on t+1?
       share[run]  = (k, n): zone open that day, run open?
       zone_reopen[zone] = (k, n) pooled."""
    dates = sorted(d for d in hist if before is None or d < before)
    reopen, share = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    zone_reopen = defaultdict(lambda: [0, 0])
    for prev, cur in zip(dates, dates[1:]):
        if (date.fromisoformat(cur) - date.fromisoformat(prev)).days != 1:
            continue
        a, b = hist[prev], hist[cur]
        fr_a = zone_fracs({k: v[2] for k, v in a.items()}, {k: (v[0], v[1]) for k, v in a.items()})
        fr_b = zone_fracs({k: v[2] for k, v in b.items()}, {k: (v[0], v[1]) for k, v in b.items()})
        for key, (name, sector, st) in b.items():
            z = zone_of(name, sector)
            if not z:
                continue
            run = (name, sector)
            if fr_b[z] >= zones()[z]["open_fraction"]:  # same-day share: how "core" the run is
                share[run][0] += st == OPEN
                share[run][1] += 1
            # Reopen rate conditions only on what is known the evening before: zone open, run closed.
            if fr_a[z] >= zones()[z]["open_fraction"] and key in a and a[key][2] != OPEN:
                reopen[run][0] += st == OPEN
                reopen[run][1] += 1
                zone_reopen[z][0] += st == OPEN
                zone_reopen[z][1] += 1
    return reopen, share, zone_reopen


def outlook(zone_preds: List[dict], today: date) -> List[dict]:
    """Closed runs with their chance to open on the forecast day, highest first."""
    hist = run_states_by_day()
    dates = sorted(d for d in hist if d <= today.isoformat())
    if not dates:
        return []
    reopen, share, zone_reopen = run_stats(hist)
    cal = calibrator()
    now = hist[dates[-1]]
    zp = {z["zone"]: z for z in zone_preds}
    out = []
    for key, (name, sector, st) in now.items():
        z = zone_of(name, sector)
        if not z or st == OPEN or z not in zp:
            continue
        pred = zp[z]
        zk, zn = zone_reopen[z]
        zone_avg = (zk + 1) / (zn + 2)
        if pred.get("inputs", {}).get("open_yday") == 1:
            k, n = reopen[(name, sector)]
            p = cal((k + PRIOR_N * zone_avg) / (n + PRIOR_N))
            why = (f"{z_name(z)} is open; this run reopened on {k} of {n} similar nights" if n >= 5
                   else f"{z_name(z)} is open; its closed runs reopen ~{round(zone_avg * 100)}% of nights")
            p *= min(1.0, pred["p_open"] / 0.95)  # the rate already includes normal closures; scale for unusual days
        else:
            k, n = share[(name, sector)]
            run_share = (k + 1) / (n + 2)
            p = pred["p_open"] * run_share
            why = f"{z_name(z)} {round(pred['p_open'] * 100)}% to open; run open on {round(run_share * 100)}% of open-zone days"
        out.append({"name": name, "sector": sector, "zone": z, "p_open": round(float(p), 3), "why": why,
                    "lift_scheduled": pred.get("access_lift_status") in ("expected", "open")})
    return sorted(out, key=lambda r: -r["p_open"])


def z_name(z: str) -> str:
    return zones()[z]["name"]


def backtest_pairs(min_train_days: int = 40) -> List[tuple]:
    """Walk-forward (raw rate, outcome) pairs for 'zone open, run closed -> run reopens next day'."""
    hist = run_states_by_day()
    dates = sorted(hist)
    pairs = []
    for i, cur in enumerate(dates[min_train_days:], start=min_train_days):
        prev = dates[i - 1]
        if (date.fromisoformat(cur) - date.fromisoformat(prev)).days != 1:
            continue
        reopen, _, zone_reopen = run_stats(hist, before=prev)  # only information up to `prev`
        a, b = hist[prev], hist[cur]
        fr_a = zone_fracs({k: v[2] for k, v in a.items()}, {k: (v[0], v[1]) for k, v in a.items()})
        for key, (name, sector, st) in a.items():
            z = zone_of(name, sector)
            if not z or st == OPEN or key not in b or fr_a[z] < zones()[z]["open_fraction"]:
                continue
            zk, zn = zone_reopen[z]
            k, n = reopen[(name, sector)]
            p = (k + PRIOR_N * (zk + 1) / (zn + 2)) / (n + PRIOR_N)
            pairs.append((p, int(b[key][2] == OPEN)))
    return pairs


def calibrator(pairs: Optional[List[tuple]] = None):
    """Isotonic map raw -> observed, fit on the walk-forward pairs (raw rates overpromise at the top)."""
    from sklearn.isotonic import IsotonicRegression
    pairs = backtest_pairs() if pairs is None else pairs
    if len(pairs) < 100:
        return lambda x: x
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit([p for p, _ in pairs], [y for _, y in pairs])
    return lambda x: float(iso.predict([x])[0])


def check() -> List[dict]:
    """Calibration table of the raw rates, and of the calibrated ones (fit on the first half, tested on the second)."""
    pairs = backtest_pairs()
    half = len(pairs) // 2
    cal = calibrator(pairs[:half])
    bins = []
    for label, ps_all in (("raw", pairs[half:]), ("calibrated", [(cal(p), y) for p, y in pairs[half:]])):
        for lo, hi in ((0, .1), (.1, .25), (.25, .5), (.5, 1.01)):
            sel = [(p, y) for p, y in ps_all if lo <= p < hi]
            if sel:
                bins.append({"kind": label, "bin": f"{int(lo*100)}-{int(min(hi,1)*100)}%",
                             "predicted": round(sum(p for p, _ in sel) / len(sel), 3),
                             "observed": round(sum(y for _, y in sel) / len(sel), 3), "n": len(sel)})
    return bins


if __name__ == "__main__":
    for b in check():
        print(b)
