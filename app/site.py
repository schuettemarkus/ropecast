"""Render the static site into site/: index.html (forecast) and accuracy.html (scorecard)."""
from __future__ import annotations

import csv
import html
import json
import shutil
from pathlib import Path
from datetime import date, datetime, timedelta
from typing import List, Optional

import numpy as np

from common import DATA, MT, SITE, now_mt, read_json

REPO_URL = "https://github.com/schuettemarkus/ropecast"
SITE_URL = "https://schuettemarkus.github.io/ropecast/"
STATIC = Path(__file__).resolve().parent / "static"
SHOW_CONTEXT = False  # issued-time line + weather tiles, hidden for now (2026-12-10)
DEFAULT_DESC = "Daily odds that each Snowbird terrain zone opens, and roughly when. Unofficial hobby forecast, not a safety tool."
MANIFEST = {
    "name": "RopeCast: Snowbird rope-drop odds", "short_name": "RopeCast",
    "description": DEFAULT_DESC, "start_url": "./", "scope": "./", "display": "standalone",
    "background_color": "#26292b", "theme_color": "#26292b",
    "icons": [{"src": "icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
              {"src": "icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"}],
}
FEEDBACK_URL = REPO_URL + "/issues/new?title=Feedback:%20&labels=feedback"

CSS = """
:root{--cyan:#009bd1;--cyan-d:#00759e;--ink:#3f3f3f;--ink2:#6b6b6b;--line:#e3e3e3;--bg:#f4f5f6;--open:#3fa829;--warn:#c77700;--red:#c0392b}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;font-family:Barlow,"Helvetica Neue",Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);line-height:1.45}
a{color:var(--cyan-d)}
.cond{font-family:"Barlow Condensed","Helvetica Neue Condensed","Arial Narrow",sans-serif;text-transform:uppercase;letter-spacing:.04em}
header{background:#26292b;color:#fff;position:relative;overflow:hidden}
header .wrap{position:relative;z-index:1;padding:28px 20px 70px}
header svg.ridge{position:absolute;left:0;right:0;bottom:-1px;width:100%;height:110px}
.brand{display:flex;align-items:center;gap:12px}
.brand b{font-size:40px;font-weight:800;letter-spacing:.06em}
.brand b span{color:var(--cyan)}
.tag{margin:4px 0 0;color:#cfd6da;font-size:16px}
nav{display:flex;gap:18px;margin-top:14px;font-size:15px}
nav a{color:#fff;text-decoration:none;border-bottom:2px solid transparent;padding-bottom:2px}
nav a.on,nav a:hover{border-color:var(--cyan)}
.wrap{max-width:1080px;margin:0 auto;padding:0 20px}
.warn{background:#fff7e6;border:1px solid #f0d9a8;color:#6b4a00;border-radius:6px;padding:10px 14px;font-size:14px;margin:18px 0}
.day{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:8px;margin:22px 0 6px}
.day h1{margin:0;font-size:34px;font-weight:700}
.muted{color:var(--ink2);font-size:14px}
.ctx{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0 22px}
.tile{background:#fff;border:1px solid var(--line);border-radius:6px;padding:12px 14px}
.tile .k{font-size:13px;color:var(--ink2)}
.tile .v{font-size:26px;font-weight:700;font-variant-numeric:tabular-nums}
.tile .s{font-size:12px;color:var(--ink2)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:16px 16px 14px;border-top:4px solid var(--cyan)}
.card.low{border-top-color:#b9c2c7}.card.mid{border-top-color:#7fc9e6}
.row{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.card h2{margin:0;font-size:21px;font-weight:700;line-height:1.1}
.chip{display:inline-block;font-size:11px;border:1px solid var(--line);border-radius:99px;padding:1px 8px;color:var(--ink2);margin-top:5px}
.pct{font-size:44px;font-weight:800;line-height:.95;font-variant-numeric:tabular-nums;text-align:right}
.pct small{display:block;font-size:12px;font-weight:500;color:var(--ink2);font-family:Barlow,sans-serif;text-transform:none;letter-spacing:0}
.bar{height:8px;background:#e9eef0;border-radius:4px;margin:12px 0 10px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--cyan);border-radius:4px}
.meta{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;margin-bottom:8px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px;vertical-align:1px}
ul.drv{list-style:none;margin:8px 0 0;padding:8px 0 0;border-top:1px solid var(--line);font-size:14px}
ul.drv li{display:flex;gap:8px;padding:2px 0}
ul.drv .ar{width:14px;flex:none;font-weight:700}
.up{color:var(--open)}.dn{color:var(--red)}
.base{font-size:12px;color:var(--ink2);margin-top:8px}
section.box{background:#fff;border:1px solid var(--line);border-radius:8px;padding:18px;margin:18px 0}
section.box h3{margin:0 0 8px;font-size:22px}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th{font-weight:600;color:var(--ink2);font-size:12px}
td.n,th.n{text-align:right}
main{padding-top:4px}
.badges{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 0}
.badge{font-size:12px;font-weight:600;border-radius:4px;padding:2px 8px;border:1px solid}
.b-new{color:#2d7a1d;border-color:#9ed08f;background:#f1faee}
.b-likely{color:var(--cyan-d);border-color:#8fd0ea;background:#eef8fc}
.b-maybe{color:#6b5300;border-color:#e6cf86;background:#fdf8e7}
.b-risk{color:#a3352a;border-color:#e8a79f;background:#fdf0ee}
.recent{font-size:13px;color:var(--ink2);margin-top:6px}
.outlook{background:linear-gradient(135deg,#0b4f6c 0%,#00759e 100%);color:#fff;border-radius:10px;padding:20px 22px 18px;margin:22px 0 18px;box-shadow:0 6px 18px rgba(0,60,90,.18)}
.ol-head{display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;margin-bottom:14px}
.ol-head h1{margin:0;font-size:36px;font-weight:800;line-height:1}
.ol-kicker{font-size:14px;letter-spacing:.12em;color:#bfe9f7;border:1px solid rgba(255,255,255,.35);border-radius:4px;padding:2px 8px}
.ol-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.ol-col{background:rgba(255,255,255,.1);border-radius:8px;padding:12px 14px;border-top:4px solid}
.ol-new{border-color:#7ed957}.ol-exp{border-color:#8fe3ff}.ol-watch{border-color:#ffcc00}
.ol-col h3{margin:0 0 8px;font-size:18px;color:#fff}
.ol-new h3::before{content:"● ";color:#7ed957}.ol-exp h3::before{content:"▲ ";color:#8fe3ff}.ol-watch h3::before{content:"★ ";color:#ffcc00}
.ol-col ul{list-style:none;margin:0;padding:0;font-size:15px}
.ol-col li{padding:5px 0;border-bottom:1px solid rgba(255,255,255,.12)}
.ol-col li:last-child{border-bottom:0}
.ol-col small{display:block;color:#d6eef7;font-size:12.5px;margin-top:1px}
.ol-tag{display:inline-block;font-size:11.5px;font-weight:700;background:rgba(255,255,255,.16);border-radius:3px;padding:0 6px;margin-left:4px;white-space:nowrap}
.ol-sub{font-size:11.5px;text-transform:uppercase;letter-spacing:.08em;color:#bfe9f7;border-bottom:0!important;padding-top:10px!important}
.ol-note{font-size:11.5px;color:#bfe9f7;margin:8px 0 0}
.zf{margin:0;font-size:26px}
@media (max-width:820px){.ol-grid{grid-template-columns:1fr}.ol-head h1{font-size:30px}}
.update{background:#fff;border:1px solid var(--line);border-left:4px solid var(--cyan);border-radius:6px;padding:12px 16px;margin:22px 0 4px}
.update b{font-size:15px;color:var(--cyan-d)}.update p{margin:4px 0 4px}
footer{background:#26292b;color:#c9d0d4;margin-top:48px;font-size:14px}
footer .wrap{padding:36px 20px 28px}
footer a{color:#fff}
.fgrid{display:grid;grid-template-columns:1.4fr 1fr 1fr;gap:32px}
.fgrid h4{margin:0 0 10px;color:#fff;font-size:15px}
.fgrid ul{list-style:none;margin:0;padding:0}.fgrid li{margin:0 0 6px}
.fbrand{display:flex;align-items:center;gap:10px;margin-bottom:10px}
.fbrand b{font-size:24px;color:#fff;letter-spacing:.06em}.fbrand b span{color:var(--cyan)}
.notice{border-left:3px solid #ffcc00;padding:2px 0 2px 12px;margin:12px 0 0;line-height:1.5}
.notice strong{color:#fff}
footer .btn{border-color:var(--cyan);color:#fff;margin-top:4px}footer .btn:hover{background:#00759e}
.fbottom{border-top:1px solid #3a3f42;margin-top:28px;padding-top:16px;display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;font-size:12.5px;color:#9aa5ab}
@media (max-width:760px){.fgrid{grid-template-columns:1fr;gap:24px}}
.btn{display:inline-block;border:1.5px solid var(--cyan);color:var(--cyan-d);border-radius:4px;padding:6px 14px;text-decoration:none;font-weight:600}
.btn:hover{background:#e8f6fb}
.chart{width:100%;max-width:420px}
@media (max-width:520px){.brand b{font-size:32px}.day h1{font-size:27px}.pct{font-size:38px}}
"""

RIDGE = ('<svg class="ridge" viewBox="0 0 1200 110" preserveAspectRatio="none" aria-hidden="true">'
         '<path d="M0 110 L0 70 L90 40 L160 62 L250 18 L330 55 L400 34 L470 60 L560 8 L640 50 L720 30 L800 58 '
         'L880 22 L960 52 L1040 36 L1120 60 L1200 44 L1200 110 Z" fill="#33383b"/>'
         '<path d="M0 110 L0 88 L120 66 L210 84 L300 58 L410 86 L520 62 L610 88 L700 70 L820 90 L930 64 L1040 86 '
         'L1130 72 L1200 82 L1200 110 Z" fill="#f4f5f6"/></svg>')

LOGO = ('<svg width="38" height="38" viewBox="0 0 38 38" aria-hidden="true"><circle cx="19" cy="19" r="18" fill="none" '
        'stroke="#009bd1" stroke-width="2"/><path d="M6 27 L15 13 L20 20 L24 15 L32 27 Z" fill="#fff"/>'
        '<path d="M4 22 Q19 17 34 22" stroke="#ffcc00" stroke-width="2" fill="none" stroke-dasharray="3 2"/></svg>')

DISCLAIMER = ("<strong>Not a safety tool.</strong> A hobby forecast from public data. It does not know what ski patrol knows. "
              "Closed terrain is closed for a reason: never duck a rope. Unofficial; not affiliated with or endorsed by Snowbird.")


def page(title: str, active: str, body: str, updated: str, description: str = DEFAULT_DESC, path: str = "") -> str:
    e = html.escape
    nav = "".join(f'<a class="cond {"on" if k == active else ""}" href="{h}">{t}</a>'
                  for k, h, t in (("f", "./", "Forecast"), ("a", "accuracy.html", "Scorecard"), ("h", "how.html", "How it works")))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>{e(title)}</title>
<meta name="description" content="{e(description)}">
<link rel="canonical" href="{SITE_URL}{path}">
<meta property="og:type" content="website"><meta property="og:site_name" content="RopeCast">
<meta property="og:title" content="{e(title)}"><meta property="og:description" content="{e(description)}">
<meta property="og:url" content="{SITE_URL}{path}">
<meta property="og:image" content="{SITE_URL}og.png"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta property="og:image:alt" content="RopeCast: daily odds that Snowbird terrain opens">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="{e(title)}">
<meta name="twitter:description" content="{e(description)}"><meta name="twitter:image" content="{SITE_URL}og.png">
<link rel="icon" type="image/png" sizes="32x32" href="favicon-32.png">
<link rel="icon" type="image/png" sizes="192x192" href="icon-192.png">
<link rel="apple-touch-icon" href="apple-touch-icon.png">
<link rel="manifest" href="manifest.webmanifest">
<meta name="theme-color" content="#26292b">
<meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="RopeCast"><meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600;700&family=Barlow+Condensed:wght@600;700;800&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header><div class="wrap"><div class="brand">{LOGO}<b class="cond">Rope<span>Cast</span></b></div>
<p class="tag">Daily rope-drop odds for Snowbird terrain · Little Cottonwood Canyon</p>
<nav>{nav}</nav></div>{RIDGE}</header>
<main class="wrap">{body}</main>
<footer><div class="wrap"><div class="fgrid">
<div><div class="fbrand">{LOGO}<b class="cond">Rope<span>Cast</span></b></div>
<p class="notice">{DISCLAIMER}</p></div>
<div><h4 class="cond">Data sources</h4><ul>
<li>Snowbird public lift &amp; trail feed</li><li>NRCS SNOTEL Snowbird #766</li>
<li>National Weather Service</li><li>Open-Meteo</li><li>UAC via avalanche.org</li><li><a href="https://github.com/jacobschulman/ski-run-scraper">ski-run-scraper</a> (2025-26 history)</li></ul></div>
<div><h4 class="cond">Pages</h4><ul><li><a href="./">Forecast</a></li><li><a href="accuracy.html">Scorecard</a></li>
<li><a href="how.html">How it works</a></li><li><a href="{REPO_URL}">Source code</a></li></ul>
<p style="margin:14px 0 0"><a class="btn" href="{FEEDBACK_URL}">Send feedback</a></p></div>
</div>
<div class="fbottom"><span>Updated {e(updated)}</span><span>Hobby project · not a safety tool · not affiliated with Snowbird</span></div>
</div></footer>
</body></html>"""


def fmt_time(iso: str) -> str:
    t = datetime.fromisoformat(iso).astimezone(MT)
    return t.strftime("%a %b %-d, %-I:%M %p MT")


def lift_dot(status: Optional[str]) -> str:
    color = {"open": "var(--open)", "expected": "var(--cyan)", "closed": "#b9c2c7", "hold": "var(--warn)"}.get(status or "", "#b9c2c7")
    return f'<span class="dot" style="background:{color}"></span>'


def rel_day(d: str, today: date) -> str:
    dd = date.fromisoformat(d)
    return "today" if dd == today else ("yesterday" if (today - dd).days == 1 else dd.strftime("%a"))


def pct_text(p: float) -> str:
    # 5% / 95% are the model's caps: say so instead of implying precision
    return "95%+" if p >= 0.95 else ("≤5%" if p <= 0.05 else f"{round(p * 100)}%")


def zone_badges(z: dict, target: date, today: date) -> str:
    """Recent-opening and outlook labels for a zone card."""
    out = []
    rec = z.get("recent") or {}
    day = "tomorrow" if target > today else "today"
    if rec.get("zone_opened"):
        out.append(f'<span class="badge b-new">● Opened {rel_day(rec["zone_opened"], today)}</span>')
    elif rec.get("runs"):
        n = len(rec["runs"])
        out.append(f'<span class="badge b-new">● {n} run{"s" if n > 1 else ""} opened {rel_day(max(r["date"] for r in rec["runs"]), today)}</span>')
    was_open = (z.get("inputs") or {}).get("open_yday") == 1
    p = z["p_open"]
    if not was_open and p >= 0.5:
        out.append(f'<span class="badge b-likely">▲ Likely to open {day}</span>')
    elif not was_open and p >= 0.25:
        out.append(f'<span class="badge b-maybe">Could open {day}</span>')
    elif was_open and p < 0.6:
        out.append(f'<span class="badge b-risk">▼ Could stay closed {day}</span>')
    if z.get("access_lift_status") == "closed":
        out.append(f'<span class="badge b-risk">{html.escape(z["access_lift"])} lift closed</span>')
    return f'<div class="badges">{"".join(out)}</div>' if out else ""


def recent_line(z: dict) -> str:
    runs = [r["name"] for r in (z.get("recent") or {}).get("runs") or []]
    if not runs:
        return ""
    more = f" +{len(runs) - 4} more" if len(runs) > 4 else ""
    return f'<div class="recent">Newly open: {html.escape(", ".join(runs[:4]))}{more}</div>'


def fmt_hhmm(t: Optional[str]) -> str:
    if not t:
        return ""
    h, m = int(t[:2]), int(t[3:5])
    return f"{(h - 1) % 12 + 1}:{m:02d}{'am' if h < 12 else 'pm'}"


def approx(p: float) -> str:
    """Run-level odds are rough (see How it works), so show coarse wording, not 2-digit precision."""
    return "good chance" if p >= 0.5 else ("decent chance" if p >= 0.3 else ("possible" if p >= 0.15 else "long shot"))


def zones_name(z: str) -> str:
    from features.zones import zones
    return zones()[z]["name"]


def outlook_panel(pred: dict, d: date, today: date) -> str:
    """One prominent panel: what just opened, what's expected, which runs to watch."""
    e = html.escape
    day_word = "tomorrow" if d > today else "today"
    # 1. Just opened (zones / runs) + late lift starts
    opened = []
    for z in pred["zones"]:
        rec = z.get("recent") or {}
        if rec.get("runs"):
            n = len(rec["runs"])
            when = rel_day(max(r["date"] for r in rec["runs"]), today)
            what = "whole zone" if rec.get("zone_opened") else f'{n} run{"s" if n > 1 else ""}'
            names = ", ".join(r["name"] for r in rec["runs"][:3]) + (f" +{n - 3}" if n > 3 else "")
            opened.append(f'<li><b>{e(z["name"])}</b> <span class="ol-tag">{what} · {when}</span><small>{e(names)}</small></li>')
    groups: dict = {}
    for dl in pred.get("lift_delays") or []:
        groups.setdefault((dl["date"], dl["first_open"], bool(dl.get("on_hold"))), []).append(dl["lift"])
    late = [f'<li><b>{e(", ".join(sorted(n)))}</b><small>{"on hold until" if hold else "late start,"} {fmt_hhmm(t)} ({rel_day(dd, today)})</small></li>'
            for (dd, t, hold), n in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1]), reverse=True)[:3]]
    col1 = "".join(opened) or "<li>Nothing new in the last 3 days</li>"
    if late:
        col1 += f'<li class="ol-sub">Late lift starts</li>{"".join(late)}'
    # 2. Expected tomorrow: lift schedule changes, zones likely to open, scheduled lifts
    exp = []
    for ch in pred.get("lift_changes") or []:
        if ch["to"] in ("expected", "open"):
            how = (f'closed this morning, opened {fmt_hhmm(ch["opened_today"])}, scheduled {day_word}'
                   if ch.get("opened_today") else f"closed this morning, scheduled {day_word}")
        else:
            how = f"ran this morning, not scheduled {day_word}"
        exp.append(f'<li><b>{e(ch["lift"])} lift</b><small>{e(how)}</small></li>')
    exp += [f'<li><b>{e(z["name"])}</b> <span class="ol-tag">{pct_text(z["p_open"])}</span><small>closed now, could open {day_word}</small></li>'
            for z in pred["zones"] if (z.get("inputs") or {}).get("open_yday") != 1 and z["p_open"] >= 0.25]
    if not any("could open" in x for x in exp):
        exp.append(f"<li>No closed zone looks likely to open {day_word}</li>")
    lifts = [n for n, st in (pred["context"].get("lifts") or {}).items() if st == "expected" and not any(m in n for m in ("Conveyor", "Tunnel"))]
    if lifts:
        exp.append(f'<li class="ol-sub">Lifts scheduled</li><li><small>{e(", ".join(lifts))}</small></li>')
    # 3. Runs to watch
    runs = [r for r in pred.get("runs") or [] if r["p_open"] >= 0.12][:6]
    col3 = "".join(f'<li><b>{e(r["name"])}</b> <span class="ol-tag">~{round(r["p_open"] * 100)}% · {approx(r["p_open"])}</span>'
                   f'<small>{e(r["why"])}</small></li>' for r in runs) or \
        "<li>No closed run stands out. On quiet days closed runs mostly stay closed.</li>"
    return f"""<section class="outlook" aria-label="Outlook">
<div class="ol-head"><span class="cond ol-kicker">Outlook</span><h1 class="cond">{d.strftime('%A, %B %-d')}</h1></div>
<div class="ol-grid">
<div class="ol-col ol-new"><h3 class="cond">Just opened</h3><ul>{col1}</ul></div>
<div class="ol-col ol-exp"><h3 class="cond">Expected {day_word}</h3><ul>{"".join(exp)}</ul></div>
<div class="ol-col ol-watch"><h3 class="cond">Runs to watch</h3><ul>{col3}</ul>
<p class="ol-note">Run odds are rough: the ranking held up last season, exact numbers less so.</p></div>
</div></section>"""


def zone_card(z: dict, target: Optional[date] = None, today: Optional[date] = None) -> str:
    e = html.escape
    p = z["p_open"]
    target, today = target or now_mt().date(), today or now_mt().date()
    cls = "low" if p < 0.35 else ("mid" if p < 0.7 else "")
    drivers = "".join(
        f'<li><span class="ar {"up" if d["effect"] > 0 else "dn"}" aria-label="{"raises" if d["effect"] > 0 else "lowers"} odds">'
        f'{"▲" if d["effect"] > 0 else "▼"}</span><span>{e(d["text"])}</span></li>' for d in z["drivers"])
    lift = z.get("access_lift_status") or "unknown"
    return f"""<article class="card {cls}">
<div class="row"><div><h2 class="cond">{e(z['name'])}</h2><span class="chip">{e(z['tier'])} terrain</span></div>
<div class="pct cond">{pct_text(p)}<small>chance {round(z.get('open_fraction', 0.5) * 100)}%+ of runs open</small></div></div>
{zone_badges(z, target, today)}{recent_line(z)}
<div class="bar" role="img" aria-label="{round(p * 100)} percent"><i style="width:{max(2, round(p * 100))}%"></i></div>
<div class="meta"><span><b>Window:</b> {e(z['window']['label'])}{f" ({round(z['window']['p_late'] * 100)}% chance of a late start)" if z['window'].get('p_late') is not None else ""}</span>
<span>{lift_dot(lift)}{e(z['access_lift'])}: {e(lift)}</span><span>Open now: {round(z.get('open_now_frac', 0) * 100)}% of runs</span></div>
<ul class="drv">{drivers or '<li><span class="ar"></span><span>No strong signals: typical day for this zone</span></li>'}</ul>
<div class="base">Baselines: yesterday-carries-over {round(z['p_persistence'] * 100)}% · rules {round(z['p_rules'] * 100)}%</div>
</article>"""


def tile(k: str, v: str, s: str = "") -> str:
    return f'<div class="tile"><div class="k cond">{html.escape(k)}</div><div class="v">{html.escape(v)}</div><div class="s">{html.escape(s)}</div></div>'


def num(x, unit="", d=0) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{float(x):.{d}f}{unit}"


def index_page(pred: Optional[dict], report: dict) -> str:
    if not pred:
        return "<p>No forecast yet. The first one is issued at 7:15am MT.</p>"
    d = date.fromisoformat(pred["target_date"])
    c = pred["context"]
    sr, nws, sn = c.get("snow_report", {}), c.get("nws", {}), c.get("snotel", {})
    av = c.get("avalanche") or {}
    tiles = "".join([
        tile("Snowbird 24h", f'{sr.get("24h", "–")}"', f'7-day {sr.get("7d", "–")}" · base {sr.get("base", "–")}"'),
        tile("SNOTEL 72h", num(sn.get("new_snow_72h"), '"'), f'24h {num(sn.get("new_snow_24h"), chr(34))} · SWE {num(sn.get("swe_24h"), chr(34), 2)}'),
        tile("NWS snow, lift hours", num(nws.get("snow_day_in"), '"', 1), f'overnight {num(nws.get("snow_overnight_in"), chr(34), 1)} · high {num(nws.get("temp_high_f"), "°F")}'),
        tile("Max gust (forecast)", num(nws.get("gust_max_mph"), " mph"), f'from the {nws.get("wind_dir", "–")} · Hidden Peak grid'),
        tile("Avalanche danger", (av.get("overall") or "n/a").title() if av else "n/a",
             (f'UAC Salt Lake · {av["rating"]}/5 · {date.fromisoformat(av["date"]).strftime("%b %-d")}' if av else "no rating published")),
    ])
    status = ("Preliminary: issued the afternoon before. Refreshed at 7:15am MT." if pred.get("preliminary")
              else "Morning forecast.")
    m = report.get("models", {})
    chosen = report.get("chosen", "logit")
    honest = ""
    if m:
        honest = (f'<p class="muted" style="margin-top:22px">Model trained on {pred["model"]["train_days"]} days of history. In a walk-forward backtest its Brier score was '
                  f'{m[chosen]["brier"]:.3f} vs {m["persistence"]["brier"]:.3f} for "same as yesterday" (lower is better). '
                  f'It mostly earns its keep on the days terrain <em>changes</em>. <a href="accuracy.html">See the scorecard</a>.</p>')
    upd = (f'<div class="update"><b class="cond">Snowbird says</b><p>{html.escape(sr["resort_update"])}</p>'
           f'<span class="muted">Mountain report {html.escape(sr.get("published", ""))}</span></div>') if sr.get("resort_update") else ""
    today = now_mt().date()
    cards = "".join(zone_card(z, d, today) for z in pred["zones"])
    context = (f'<div class="day"><span class="muted">{status} Issued {fmt_time(pred["issued_at"])}</span></div>'
               f'<div class="ctx">{tiles}</div>') if SHOW_CONTEXT else ""
    return f"""{outlook_panel(pred, d, today)}{upd}{context}
<div class="day"><h2 class="cond zf">Zone forecast</h2></div><div class="grid">{cards}</div>{honest}"""


def calib_svg(bins: List[dict]) -> str:
    """Single-series reliability diagram: dots = observed rate per predicted bin; dashed line = perfect."""
    W, H, P = 330, 260, 48
    x = lambda v: P + v * (W - P - 10)
    y = lambda v: H - P - v * (H - P - 10)
    grid = "".join(f'<line x1="{x(0)}" x2="{x(1)}" y1="{y(t)}" y2="{y(t)}" stroke="#eee"/>'
                   f'<text x="{P - 6}" y="{y(t) + 4}" font-size="11" text-anchor="end" fill="#6b6b6b">{int(t * 100)}%</text>'
                   f'<text x="{x(t)}" y="{H - P + 16}" font-size="11" text-anchor="middle" fill="#6b6b6b">{int(t * 100)}%</text>'
                   for t in (0, .25, .5, .75, 1))
    dots = "".join(f'<circle cx="{x(b["predicted"]):.1f}" cy="{y(b["observed"]):.1f}" r="{4 + min(6, b["n"] / 60):.1f}" '
                   f'fill="#009bd1" stroke="#fff" stroke-width="2"><title>Forecast {b["predicted"]:.0%} → opened {b["observed"]:.0%} '
                   f'({b["n"]} zone-days)</title></circle>' for b in bins)
    return (f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Calibration: forecast probability vs observed open rate">{grid}'
            f'<line x1="{x(0)}" y1="{y(0)}" x2="{x(1)}" y2="{y(1)}" stroke="#9aa5ab" stroke-dasharray="4 4"/>{dots}'
            f'<text x="{(x(0) + x(1)) / 2}" y="{H - 4}" font-size="12" text-anchor="middle" fill="#3f3f3f">Forecast chance</text>'
            f'<text transform="translate(11 {(y(0) + y(1)) / 2}) rotate(-90)" font-size="12" text-anchor="middle" fill="#3f3f3f">Actually opened</text></svg>')


LABELS = {"persistence": "Same as yesterday", "rules": "Hand-written rules", "gbm": "Gradient boosting", "logit": "RopeCast model (anchored logistic)"}


def accuracy_page(report: dict) -> str:
    e = html.escape
    parts = []
    # live season scorecard
    rows = []
    if (DATA / "scores.csv").exists():
        with (DATA / "scores.csv").open() as f:
            rows = list(csv.DictReader(f))
    if rows:
        y = np.array([int(r["opened"]) for r in rows])
        def br(k): return float(np.mean((np.array([float(r[k]) for r in rows]) - y) ** 2))
        def acc(k): return float(np.mean((np.array([float(r[k]) for r in rows]) >= .5) == y))
        body = "".join(f'<tr><td>{n}</td><td class="n">{br(k):.3f}</td><td class="n">{acc(k):.0%}</td></tr>'
                       for k, n in (("p_open", "RopeCast"), ("p_persistence", "Same as yesterday"), ("p_rules", "Hand-written rules")))
        parts.append(f'<section class="box"><h3 class="cond">This season, live</h3><p class="muted">{len({r["date"] for r in rows})} days scored '
                     f'automatically against what actually opened (our own 15-minute status log).</p>'
                     f'<table><tr><th>Forecast</th><th class="n">Brier (lower = better)</th><th class="n">Hit rate</th></tr>{body}</table></section>')
    else:
        parts.append('<section class="box"><h3 class="cond">This season, live</h3><p>No days scored yet. Each forecast is graded automatically '
                     'at 4:15pm MT against the terrain status we log every 15 minutes, starting with the first full day of logging.</p></section>')
    if report.get("models"):
        m = report["models"]
        ch = report.get("models_on_change_days", {})
        body = "".join(f'<tr><td>{LABELS.get(k, k)}{" ✓" if k == report.get("chosen") else ""}</td><td class="n">{v["brier"]:.3f}</td>'
                       f'<td class="n">{v["log_loss"]:.3f}</td><td class="n">{v["accuracy"]:.0%}</td>'
                       f'<td class="n">{ch.get(k, {}).get("brier", float("nan")):.3f}</td></tr>' for k, v in m.items())
        td = report["test_days"]
        n_change = next(iter(ch.values()))["n"] if ch else 0
        parts.append(f"""<section class="box"><h3 class="cond">Backtest on history</h3>
<p class="muted">{e(report['method'])}. Tested on {td[2]} days ({td[0]} to {td[1]}), {m['persistence']['n']} zone-days. Base rate: zones opened on {report['base_rate_test']:.0%} of them.</p>
<table><tr><th>Model</th><th class="n">Brier</th><th class="n">Log loss</th><th class="n">Hit rate</th><th class="n">Brier on change days ({n_change})</th></tr>{body}</table>
<p class="muted"><b>Honest read:</b> terrain is open today if it was open yesterday most of the time, so "same as yesterday" is very hard to beat overall.
The model is about even with it overall and clearly better on the days a zone flips (storms closing terrain, patrol re-opening it), which is the forecast worth having.
History is one season of end-of-day snapshots. Adding hourly wind, snow and temperature (Open-Meteo) did <em>not</em> improve this open-or-not forecast:
storms mostly <em>delay</em> openings rather than cancel them, and end-of-day history can't see a delay. That weather instead feeds the opening-time model,
which switches on once our 15-minute log holds 15+ days of opening times.</p></section>""")
        cal = report.get("calibration", {}).get(report.get("chosen"), [])
        if cal:
            trs = "".join(f'<tr><td>{b["bin"]}</td><td class="n">{b["predicted"]:.0%}</td><td class="n">{b["observed"]:.0%}</td><td class="n">{b["n"]}</td></tr>' for b in cal)
            parts.append(f"""<section class="box"><h3 class="cond">Does 70% mean 70%?</h3>
<div style="display:flex;flex-wrap:wrap;gap:24px;align-items:flex-start">{calib_svg(cal)}
<table style="max-width:420px"><tr><th>Forecast bin</th><th class="n">Avg forecast</th><th class="n">Actually opened</th><th class="n">Zone-days</th></tr>{trs}</table></div>
<p class="muted">Dots on the dashed line = perfectly calibrated. Hover a dot for numbers.</p></section>""")
        pz = report.get("per_zone", {})
        if pz:
            preds = read_json(DATA / "zone_names.json", {})
            trs = "".join(f'<tr><td>{e(preds.get(z, z))}</td><td class="n">{v[report["chosen"]]:.0%}</td><td class="n">{v["persistence"]:.0%}</td>'
                          f'<td class="n">{v["rules"]:.0%}</td><td class="n">{v["n"]}</td></tr>' for z, v in pz.items())
            parts.append(f'<section class="box"><h3 class="cond">Per zone hit rate (backtest)</h3><table><tr><th>Zone</th><th class="n">RopeCast</th>'
                         f'<th class="n">Same as yesterday</th><th class="n">Rules</th><th class="n">Days</th></tr>{trs}</table></section>')
    return '<div class="day"><h1 class="cond">Scorecard</h1></div>' + "".join(parts)


HOW = """<div class="day"><h1 class="cond">How it works</h1></div>
<section class="box"><h3 class="cond">The idea</h3><p>Ski patrol "drops the rope" on closed terrain after avalanche control, depending on new snow,
wind, temperature and the snowpack. RopeCast estimates, each morning, the chance that each of 13 terrain zones opens that day and roughly when.</p></section>
<section class="box"><h3 class="cond">Data</h3><ul>
<li><b>Labels:</b> Snowbird's public lift &amp; trail status, logged every 15 minutes from 6am to 5pm MT. Every change is stored, so each zone's opening time is known.
Last season comes from nightly snapshots kept by the open-source <a href="https://github.com/jacobschulman/ski-run-scraper">ski-run-scraper</a> project.</li>
<li><b>Snow:</b> NRCS SNOTEL Snowbird (#766), hourly: new snow over 12 to 72 hours, water content, settlement, temperatures.</li>
<li><b>Forecast:</b> National Weather Service grid forecast for Hidden Peak (shown on the page), and Open-Meteo hourly wind, gusts, snowfall and temperature.
Open-Meteo also archives its past forecasts, so the models learn from the same kind of data they see each morning.</li>
<li><b>Avalanche:</b> Utah Avalanche Center's Salt Lake danger rating (1-5), via the National Avalanche Center's public avalanche.org API, daily since Nov 2025.</li>
<li><b>Coming soon:</b> ridge-top wind stations (needs a free API key).</li></ul></section>
<section class="box"><h3 class="cond">Model</h3><p>About 200 runs are grouped into 13 zones that patrol tends to open together. A zone counts as open when enough of its runs are open.
The model starts from "what was the zone doing yesterday" and learns how new snow, time since the last storm and time since the zone last opened change that.
It is compared every day with two baselines: "same as yesterday" and a set of hand-written rules. "Drivers" on each card show which inputs moved the odds most,
measured by resetting each input to a typical day and checking how much the forecast changes.</p>
<p><b>Opening window.</b> Lift status has been logged every 15 minutes since January 2026, so we know when lifts actually started.
After removing polling gaps (which faked most "late starts"), only 8 days in 132 had a genuinely late lift start.
Overnight gusts over 40 mph meant a late start 13% of the time vs 0.5% on calm nights. New snow showed no lift delay:
lifts spin on time after storms, and it is the <em>terrain</em> that stays roped, which lift data can't see.
For now the window shows the plain historical rate for similar overnight wind. A delay model switches on after 20 genuinely late days,
and our own 15-minute terrain log will add real rope-drop times.</p>
<p><b>Runs to watch.</b> For each closed run: if its zone is open, how often that run reopened the next night in past seasons
(pulled toward the zone average, then calibrated). If its zone is closed: the zone's odds times how often the run is open when its zone is.
The ranking held up on last season. The percentages drift through a season, so they are shown as rough odds.</p>
<p><b>Lift schedule.</b> Every evening Snowbird marks the next day's lifts "expected". A lift that was closed this morning and is now scheduled is shown at the top.
It did not improve the zone odds in testing (too few such days so far), so it is shown as information, not built into the odds.</p></section>
<section class="box"><h3 class="cond">Feedback wanted</h3><p>Are the zones grouped the way patrol actually opens terrain? Do the odds match your gut? <a class="btn" href="FEEDBACK">Tell me</a></p></section>"""


def build() -> None:
    preds = {p.stem: p for p in sorted((DATA / "predictions").glob("*.json"))}
    t = now_mt()
    # Before 4pm show today's forecast; after close show tomorrow's preliminary one if it exists.
    want = [(t.date() + timedelta(days=1)).isoformat(), t.date().isoformat()] if t.hour >= 16 else [t.date().isoformat()]
    pick = next((preds[d] for d in want if d in preds), None) or (preds[max(preds)] if preds else None)
    pred = read_json(pick) if pick else None
    report = read_json(DATA / "model_report.json", {})
    from features.zones import zones
    from common import write_json
    write_json(DATA / "zone_names.json", {k: v["name"] for k, v in zones().items()})
    updated = now_mt().strftime("%a %b %-d, %-I:%M %p MT")
    SITE.mkdir(exist_ok=True)
    title = f"RopeCast · {date.fromisoformat(pred['target_date']).strftime('%a %b %-d')}" if pred else "RopeCast"
    desc = DEFAULT_DESC
    if pred:
        top = ", ".join(f'{z["name"]} {round(z["p_open"] * 100)}%' for z in pred["zones"]
                        if z["zone"] in ("mineral_basin", "cirque", "baldy", "road_to_provo"))
        desc = f'{date.fromisoformat(pred["target_date"]).strftime("%a %b %-d")}: {top}. Odds for 13 Snowbird zones. Unofficial, not a safety tool.'
    (SITE / "index.html").write_text(page(title, "f", index_page(pred, report), updated, desc, ""))
    (SITE / "accuracy.html").write_text(page("RopeCast · Scorecard", "a", accuracy_page(report), updated,
        "How accurate RopeCast's Snowbird rope-drop odds have been, graded daily against what actually opened.", "accuracy.html"))
    (SITE / "how.html").write_text(page("RopeCast · How it works", "h", HOW.replace("FEEDBACK", FEEDBACK_URL), updated,
        "How RopeCast turns snow, wind, avalanche ratings and Snowbird's terrain log into daily opening odds.", "how.html"))
    for f in STATIC.iterdir():
        shutil.copy(f, SITE / f.name)
    (SITE / "manifest.webmanifest").write_text(json.dumps(MANIFEST, indent=1))
    (SITE / "data").mkdir(exist_ok=True)
    if pick:
        shutil.copy(pick, SITE / "data" / "latest.json")
    (SITE / ".nojekyll").write_text("")


if __name__ == "__main__":
    build()
