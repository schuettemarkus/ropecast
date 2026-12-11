# RopeCast

Daily odds that each Snowbird terrain zone opens, and roughly when.
Live at **https://schuettemarkus.github.io/ropecast/**

> **Not a safety tool.** RopeCast is a hobby forecast built from public data. It does not know what ski
> patrol knows. Closed terrain is closed for a reason: never duck a rope. Unofficial; not affiliated with
> or endorsed by Snowbird.

## What it does

Every morning around 7:15am MT it publishes, for 13 terrain zones (Mineral Basin, Baldy, Cirque, Road to Provo, and so on):

- the chance the zone opens today (calibrated, so "70%" should mean 70%)
- an expected opening window
- the top 3 drivers in plain English (`14" new snow in 24h`, `Closed yesterday`, ...)
- the same forecast from two baselines: "same as yesterday" and hand-written rules

Each afternoon it grades the forecast against what actually opened. The **Scorecard** page shows live and backtest accuracy.

## How it works

```
collectors/   snowbird.py   Snowbird lift/trail status every 15 min -> change events (the labels)
              weather.py    SNOTEL #766 hourly, NWS grid forecast, avalanche.org danger, Synoptic (optional token)
              backfill.py   2025-26 nightly per-run snapshots from ski-run-scraper
features/     zones.py      run -> zone mapping (config/zones.yaml)
              labels.py     events -> daily zone labels (opened, first-open time)
              weather.py    storm totals, settlement, wind-loading windows, NWS parsing
              build.py      per-(day, zone) feature table, all "as of 6am MT"
models/       core.py       baselines, anchored logistic + gradient boosting, isotonic calibration, walk-forward backtest
              forecast.py   final fit, drivers (occlusion), opening window
app/          pipeline.py   scheduled entry point (tick / predict / score / site)
              site.py       static HTML -> site/
config/zones.yaml           EDIT ME: zone groupings, open thresholds, tiers
data/                       everything collected (committed by the bot)
```

**Data sources (all free):**

| Source | What | Notes |
|---|---|---|
| `api.snowbird.com/api/v1/dor/agent-friendly/{trails,lifts,snow-reports}` | per-run + per-lift status, morning report | Linked from Snowbird's own lift & trail page; robots.txt allows. Polled every 15 min, 6am-5pm MT. |
| NRCS SNOTEL Snowbird #766 | hourly snow depth, SWE, precip, temp | Timestamps are local *standard* time all year (handled). |
| NWS `gridpoints/SLC/107,165` | snow, gusts, wind dir, temp for Hidden Peak | Display + rules baseline; not a model input until we have history. |
| Open-Meteo forecast + historical-forecast APIs | hourly wind, gusts, direction, snowfall, temp at Hidden Peak elevation | No key (non-commercial). The archive of past forecasts lets the model train on the same kind of data it sees live. |
| ski-run-scraper lift log (`data/snowbird/lifts/*.ndjson`) | every lift's status every 15-40 min since 2026-01-09 | `collectors/lifts_backfill.py`: pre-opening schedule, first-open time, on-hold per lift-day. A late start counts only if the lift was SEEN not-open after 9:45 (polling gaps faked ~70% of late starts before that guard). |
| ski-run-scraper (GitHub) | 2025-26 nightly per-run status, 146 days | Backfill labels (end-of-day only, no opening times). |
| avalanche.org public API (`/v2/public/products?avalanche_center_id=UAC`) | UAC Salt Lake overall danger rating, daily since Nov 2025 | No key. Shown on the page; used by the GBM, kept out of the main model after it hurt the backtest (re-test next season). Only the overall rating: UAC's own JSON (danger rose, problem types) needs a token. |
| Synoptic / MesoWest | ridge-top wind (Hidden Peak, Baldy) | **Needs a free token** (`SYNOPTIC_TOKEN`). |

Wayback Machine snapshots were checked: about one per month, not worth backfilling.

## Model and honesty

- A zone is **open** on a day when at least `open_fraction` of its runs is open during lift hours.
- Main model: a **persistence-anchored logistic regression** with per-zone habits. It starts from yesterday's state, and every weather effect is split by whether the zone was open or closed. Each zone also learns how often it stays open or reopens. Probabilities are capped at 5-95% and shown as "≤5%" / "95%+".
  A gradient-boosting model (scikit-learn HistGradientBoosting + isotonic calibration) competes. The better one by walk-forward Brier score is used.
- **Evaluation is time-ordered only**: refit every 14 days on all earlier days, predict the next 14.
- First backtest (Dec 2025 to Dec 2026, 1,092 zone-days): the model ties "same as yesterday" overall (Brier 0.067 vs 0.066) and beats it clearly on the days a zone flips (0.69 vs 0.92).
  That is the honest state with one season of end-of-day snapshots and no wind data.
- Weather experiment (2026-12-10): adding Open-Meteo wind/snow/temperature terms did **not** improve the open-or-not model (walk-forward Brier 0.0646-0.0670 vs 0.0637), and blending in the GBM traded overall accuracy for change-day accuracy. The reason is the label: storms mostly *delay* openings, and end-of-day history can't see delays. ski-run-scraper's intraday counts were checked as a delay label and rejected: they come from a feed updated once at ~5:30am.
- Lift timing findings (2026-12-10): only 8 genuinely late lift-start days in 132. Gusts >40 mph overnight -> 13% late vs 0.5% calm; new snow -> no lift delay (terrain stays roped instead, invisible to lift data). The delay model therefore stays off until 20 late days. Cards show the empirical rate for similar overnight wind.
- Run watch list (`models/runs.py`): per closed run, its next-night reopen rate when its zone is open (shrunk to the zone average, isotonic-calibrated on a walk-forward backtest), or zone odds x run's open-share. Run `python -m models.runs` for the calibration table. Ranking holds, levels drift through a season, so the page shows them as rough odds.
- Replay check: the 2026-12-10 morning forecast gave Mineral Basin 8%. It opened at 12:02pm with no advance signal (its lift stayed "Closed" overnight). That evening its lift switched to "expected" for the next day.
- Opening time (superseded): `models/timing.py` is a multinomial model over 4 windows (lifts-up / by 11 / 11-1 / after 1). It uses tier, new snow, overnight gusts, snow during lift hours and avalanche danger, trained on our own logged first-open times. It switches on automatically at 15+ logged days (40+ zone-days, 2+ windows seen). Until then a stated heuristic uses the same inputs.
- LightGBM was the spec's first choice. scikit-learn's HistGradientBoosting is the same algorithm family and installs without `libomp`.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # optional tokens
python -m collectors.backfill     # one-time: 2025-26 labels
python -m collectors.weather --snotel-backfill
python -m app.pipeline predict    # forecast now
python -m app.site                # writes site/index.html
python -m pytest                  # feature + timezone tests
python -m features.zones --check  # runs missing from zones.yaml
```

Works on Python 3.9+ (CI uses 3.11).

## Schedule (GitHub Actions, free)

`.github/workflows/ropecast.yml` runs every 15 minutes, 5am-5:45pm MT. Each run:

1. polls Snowbird status and appends change events (6am-5pm MT only)
2. after 7:15am (UAC is usually out by ~7am) issues today's forecast. After 2pm it issues a preliminary forecast for tomorrow.
3. after 4:15pm grades past forecasts into `data/scores.csv`
4. commits `data/` and redeploys the site to GitHub Pages

Add `SYNOPTIC_TOKEN` under *Settings → Secrets and variables → Actions* to switch those sources on.
GitHub pauses scheduled workflows after 60 days without repository activity. The bot's data commits count as activity during the season.

## Known gaps / next steps

- Does Snowbird reset run statuses overnight, or carry yesterday's state until patrol updates them? Check the first mornings of `data/events/`. Labels assume the 9am state is real.
- ski-run-scraper's 2026-27 snapshots list ~150 of ~200 runs. Zone-days missing >10% of their runs get no backfill label; our own 15-minute log covers every run.
- `config/zones.yaml` is a first draft from run names: please correct the groupings.
- Wind joins the model once it has a few weeks of history. Re-test avalanche danger in the main model once there are two seasons of ratings.
- The opening-time model activates by itself once the log is big enough. Revisit its features after ~30 logged days.
