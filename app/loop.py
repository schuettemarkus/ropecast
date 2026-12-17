"""Daytime polling loop for GitHub Actions.

GitHub's cron ran the */15 schedule about once a day, hours late (Dec 2026), so a single run
can't rely on being called again in 15 minutes. Instead, once a run starts inside the poll
window, it keeps polling every 15 minutes itself, commits data after each poll, and exits:
  * when a forecast or score was just produced (so the site deploys promptly),
  * after --max-minutes (so the site redeploys every couple of hours), or
  * when the 6am-5pm MT window ends.
It then writes next=true|false to $GITHUB_OUTPUT; the workflow dispatches its own successor
when next=true. Cron only has to land once a day to start the chain.

  python -m app.loop --max-minutes 120
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time as _time

from app import pipeline
from collectors import snowbird
from common import DATA, ROOT, load_env, log, now_mt, read_json

POLL_EVERY_S = 15 * 60


def in_window() -> bool:
    return 6 <= now_mt().hour < 17


def git_commit_push() -> None:
    """Commit data/ if it changed; pull --rebase and push with a few retries. Never raises."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return  # local runs never push
    git("add", "data")
    if git("diff", "--cached", "--quiet").returncode == 0:
        return
    git("commit", "-q", "-m", f"data: {now_mt().strftime('%Y-%m-%d %H:%M')} MT")
    for _ in range(3):
        if git("pull", "-q", "--rebase").returncode == 0 and git("push", "-q").returncode == 0:
            return
        _time.sleep(5)
    log.error("git push failed; data stays committed locally for the workflow's final commit step")


def markers() -> tuple:
    """Things whose change means 'deploy now': newest forecast's issue time and score count."""
    preds = sorted((DATA / "predictions").glob("*.json"))
    issued = read_json(preds[-1]).get("issued_at") if preds else None
    scores = (DATA / "scores.csv").read_text().count("\n") if (DATA / "scores.csv").exists() else 0
    return issued, scores


def run(max_minutes: int) -> bool:
    """Returns True if the chain should continue (still inside the poll window)."""
    load_env()
    start = _time.monotonic()
    while in_window():
        before = markers()
        pipeline.tick()
        git_commit_push()
        if markers() != before:
            log.info("forecast or score produced; ending loop so the site deploys")
            break
        if _time.monotonic() - start + POLL_EVERY_S > max_minutes * 60:
            break
        _time.sleep(POLL_EVERY_S)
    if not in_window():
        pipeline.tick()  # one last pass: catches the closing state, builds the site
        git_commit_push()
    return in_window()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=int, default=120)
    args = ap.parse_args()
    cont = run(args.max_minutes)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(f"next={'true' if cont else 'false'}\n")
    log.info("loop done; continue chain: %s", cont)
