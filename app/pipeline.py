"""The scheduled entry point. Safe to run any time, as often as you like.

  python -m app.pipeline tick       poll status; forecast/score when due; rebuild the site
  python -m app.pipeline predict    force a forecast now (for today before 2pm MT, else tomorrow)
  python -m app.pipeline score      score every past forecast that has live labels
  python -m app.pipeline site       rebuild site/ only

A forecast is due once per day after 7:15am MT (after the UAC forecast, usually out by ~7am,
and Snowbird's morning report). After 2pm MT a preliminary forecast for tomorrow is issued; the 7:15am
run replaces it. Scoring compares the final morning forecast with what actually opened.
"""
from __future__ import annotations

import csv
import sys
import warnings
from datetime import date, datetime, time, timedelta
from typing import Optional

import pandas as pd

from collectors import snowbird, weather
from common import DATA, MT, load_env, log, now_mt, now_utc, read_json, write_json
from features.build import feature_rows, training_table
from features.labels import all_labels, current_zone_status, live_labels, recent_openings
from features.weather import nws_day_summary
from models.core import evaluate
from models.forecast import forecast

warnings.filterwarnings("ignore", category=UserWarning)
PRED_DIR = DATA / "predictions"
SCORES = DATA / "scores.csv"
SCORE_FIELDS = ["date", "zone", "p_open", "p_persistence", "p_rules", "opened", "first_open", "window", "issued_at"]


def target_day() -> date:
    t = now_mt()
    return t.date() if t.time() < time(14, 0) else t.date() + timedelta(days=1)


def snow_report() -> dict:
    """Snowbird's own morning report numbers (context only, not a model input yet)."""
    try:
        text = snowbird.http_get(f"{snowbird.BASE}/snow-reports").text
    except Exception as e:
        log.error("snow report failed: %s", e)
        return {}
    out = {}
    for line in text.splitlines():
        for key, label in (("24h", "24 Hour Total:"), ("48h", "48 Hour Total:"), ("72h", "72 Hour Total:"),
                           ("7d", "7 Day Total:"), ("season", "Season Total:"), ("base", "Base Depth:"),
                           ("published", "Published Date:")):
            if line.startswith(label):
                out[key] = line.split(":", 1)[1].strip().replace(" inches", "")
    if "**Resort Update:**" in text:
        upd = text.split("**Resort Update:**", 1)[1].split("**", 1)[0].strip()
        out["resort_update"] = " ".join(upd.split())[:400]
    return out


def lift_status() -> dict:
    latest = read_json(DATA / "status" / "latest.json", {})
    return {l["name"]: l["status"] for l in latest.get("lifts", {}).values()}


def uac_summary(day: date) -> Optional[dict]:
    """Latest UAC Salt Lake rating published by now (today's, else yesterday's)."""
    avy = weather.read_avalanche()
    for d in (day, day - timedelta(days=1)):
        r = avy.get(d.isoformat())
        if r and pd.Timestamp(r["published_utc"]) <= pd.Timestamp(now_utc()) and r["danger_text"]:
            return {"overall": r["danger_text"], "rating": r["danger_rating"], "date": d.isoformat(),
                    "bottom_line": r["bottom_line"]}
    return None


MINOR_LIFTS = ("Conveyor", "Tunnel", "Carpet")


def lift_schedule_changes() -> list:
    """Lifts whose evening schedule differs from this morning: e.g. closed at 7am, opened 12:02pm, scheduled tomorrow."""
    from collectors.lifts_backfill import norm, read as read_lifts
    today = now_mt().date()
    t = read_lifts().get(today.isoformat(), {})
    out = []
    for name, st in lift_status().items():
        if any(m in name for m in MINOR_LIFTS):
            continue
        h = t.get(name) or {}
        morning, st = h.get("sched_6am"), norm(st)
        if morning == "closed" and st in ("expected", "open"):
            out.append({"lift": name, "from": "closed", "to": st, "opened_today": h.get("first_open")})
        elif morning in ("expected", "open") and st == "closed":
            out.append({"lift": name, "from": morning, "to": "closed", "opened_today": h.get("first_open")})
    return out


def recent_lift_delays(days: int = 3) -> list:
    """Main lifts that started late or went on hold in the last few days (from the 15-min lift log)."""
    from collectors.lifts_backfill import read as read_lifts
    from models.timing import is_late
    hist = read_lifts()
    today = now_mt().date()
    out = []
    for i in range(days):
        d = (today - timedelta(days=i)).isoformat()
        for name, h in (hist.get(d) or {}).items():
            if any(m in name for m in MINOR_LIFTS) or not h.get("first_open"):
                continue
            if is_late(h["first_open"]) or h.get("on_hold"):
                out.append({"date": d, "lift": name, "first_open": h["first_open"], "on_hold": h.get("on_hold", False)})
    return sorted(out, key=lambda r: (r["date"], r["first_open"]), reverse=True)


def predict(day: Optional[date] = None) -> dict:
    day = day or target_day()
    weather.collect_all()
    try:
        from collectors import backfill, lifts_backfill
        backfill.run()
        lifts_backfill.run()  # ski-run-scraper nightly snapshot: fallback label when our own polls have gaps
    except Exception as e:
        log.error("backfill refresh failed: %s", e)
    nws = read_json(DATA / "weather" / "nws" / f"{now_mt().date().isoformat()}.json") or {}
    wx = nws_day_summary(nws, day) if nws else {}
    labels = all_labels()
    train = training_table(labels[pd.to_datetime(labels.date).dt.date < day])
    report = evaluate(train)
    write_json(DATA / "model_report.json", report)
    kind = report.get("chosen", "logit")
    X = feature_rows(labels, [day], asof=pd.Timestamp(now_utc()))
    zones_out = forecast(train, X, kind, wx.get("gust_max_mph"))
    current = current_zone_status()
    lifts = lift_status()
    recent = recent_openings(now_mt().date())
    for z in zones_out:
        z["recent"] = recent.get(z["zone"], {"runs": [], "zone_opened": None})
        z["open_now_frac"] = round(current.get(z["zone"], 0.0), 2)
        z["access_lift_status"] = lifts.get(z["access_lift"])
    try:
        from models.runs import outlook
        runs_out = outlook(zones_out, now_mt().date())
    except Exception as e:
        log.error("run outlook failed: %s", e)
        runs_out = []
    # yesterday-evening vs now lift schedule: a lift newly scheduled is the clearest public signal
    lift_changes = lift_schedule_changes()
    pred = {
        "target_date": day.isoformat(),
        "runs": runs_out[:40],
        "lift_changes": lift_changes,
        "lift_delays": recent_lift_delays(),
        "issued_at": now_utc().isoformat(timespec="seconds"),
        "preliminary": day > now_mt().date(),
        "model": {"kind": kind, "train_days": int(train.date.nunique()), "train_rows": int(len(train))},
        "context": {"snotel": {k: X.iloc[0][k] for k in ("new_snow_24h", "new_snow_72h", "swe_24h", "base_depth", "temp_max_24h")},
                    "nws": wx, "snow_report": snow_report(), "avalanche": uac_summary(now_mt().date()),
                    "lifts": lifts},
        "zones": sorted(zones_out, key=lambda z: -z["p_open"]),
    }
    write_json(PRED_DIR / f"{day.isoformat()}.json", pred)
    log.info("forecast for %s written (%s, %d training days)", day, kind, pred["model"]["train_days"])
    return pred


def score() -> int:
    """Append outcomes for every forecast day that now has live labels. Idempotent."""
    live = live_labels()
    if live.empty:
        return 0
    done = set()
    if SCORES.exists():
        with SCORES.open() as f:
            done = {(r["date"], r["zone"]) for r in csv.DictReader(f)}
    rows = []
    today = now_mt().date()
    for p in sorted(PRED_DIR.glob("*.json")):
        pred = read_json(p)
        d = pred["target_date"]
        if date.fromisoformat(d) > today or (date.fromisoformat(d) == today and now_mt().time() < time(16, 15)):
            continue
        lab = live[live.date == d].set_index("zone")
        if lab.empty:
            continue
        for z in pred["zones"]:
            if (d, z["zone"]) in done or z["zone"] not in lab.index:
                continue
            rows.append({"date": d, "zone": z["zone"], "p_open": z["p_open"], "p_persistence": z["p_persistence"],
                         "p_rules": z["p_rules"], "opened": int(bool(lab.loc[z["zone"], "opened"])),
                         "first_open": lab.loc[z["zone"], "first_open"] or "", "window": z["window"]["label"],
                         "issued_at": pred["issued_at"]})
    if rows:
        new = not SCORES.exists()
        with SCORES.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=SCORE_FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
    log.info("scored %d zone-days", len(rows))
    return len(rows)


def forecast_due() -> bool:
    t = now_mt()
    day = target_day()
    existing = read_json(PRED_DIR / f"{day.isoformat()}.json")
    if existing is None:
        return t.time() >= time(7, 15)
    issued = datetime.fromisoformat(existing["issued_at"]).astimezone(MT)
    # replace the preliminary (issued the afternoon before) with the 7:15am run
    return day == t.date() and issued.date() < day and t.time() >= time(7, 15)


def tick() -> None:
    load_env()
    try:
        snowbird.poll()
    except Exception as e:
        log.error("status poll failed: %s", e)
    if forecast_due():
        predict()
    if now_mt().time() >= time(16, 15):
        score()
    from app.site import build
    build()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tick"
    {"tick": tick, "predict": predict, "score": score,
     "site": lambda: __import__("app.site", fromlist=["build"]).build()}[cmd]()
