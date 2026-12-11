"""Load config/zones.yaml and map runs to zones."""
from __future__ import annotations

import sys
from functools import lru_cache
from typing import Dict, Optional

import yaml

from common import CONFIG, DATA, read_json

TIER_CODE = {"lower": 0, "mid": 1, "upper": 2, "steep": 3}


@lru_cache(maxsize=1)
def load_zones() -> dict:
    return yaml.safe_load((CONFIG / "zones.yaml").read_text())


def zones() -> Dict[str, dict]:
    return load_zones()["zones"]


def zone_of(name: str, sector: str) -> Optional[str]:
    cfg = load_zones()
    if sector in cfg.get("ignore_sectors", []):
        return None
    return _run_index().get(name)


@lru_cache(maxsize=1)
def _run_index() -> Dict[str, str]:
    idx = {}
    for zid, z in zones().items():
        for r in z["runs"]:
            if r in idx:
                raise ValueError(f"run {r!r} is in both {idx[r]} and {zid}")
            idx[r] = zid
    return idx


def check() -> int:
    """Report runs in the live feed that no zone covers, and zone runs missing from the feed."""
    latest = read_json(DATA / "status" / "latest.json", {})
    feed = {(t["name"], t["sector"]) for t in latest.get("trails", {}).values()}
    ignore = set(load_zones().get("ignore_sectors", []))
    names = {n for n, s in feed if s not in ignore}
    idx = _run_index()
    unassigned = sorted(names - set(idx))
    missing = sorted(set(idx) - names)
    print("unassigned runs:", unassigned or "none")
    print("zone runs not in feed:", missing or "none")
    return len(unassigned) + len(missing)


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(1 if check() else 0)
