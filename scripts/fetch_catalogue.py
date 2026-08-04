#!/usr/bin/env python
"""Fetch the public General Perturbations catalogue (dataset D2).

Celestrak republishes the Space-Track GP element sets for the tracked object
population under a public licence. This is what makes the KAVACH demonstration
*live* rather than a replay of 2019.

    python scripts/fetch_catalogue.py --group active

Groups worth knowing: ``active`` (~11k operational payloads), ``stations``,
``last-30-days``, ``cosmos-2251-debris`` and ``iridium-33-debris`` (the two
big fragmentation clouds), or ``full`` for the whole public catalogue.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.astro.propagation import parse_tle_catalogue

CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php"

GROUPS = {
    "active": {"GROUP": "active", "FORMAT": "tle"},
    "stations": {"GROUP": "stations", "FORMAT": "tle"},
    "starlink": {"GROUP": "starlink", "FORMAT": "tle"},
    "last-30-days": {"GROUP": "last-30-days", "FORMAT": "tle"},
    "cosmos-2251-debris": {"GROUP": "cosmos-2251-debris", "FORMAT": "tle"},
    "iridium-33-debris": {"GROUP": "iridium-33-debris", "FORMAT": "tle"},
    "full": {"SPECIAL": "gpz-plus", "FORMAT": "tle"},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", default="active", choices=sorted(GROUPS))
    parser.add_argument("--out-dir", default=str(ROOT / "data" / "catalogue"))
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching '{args.group}' from Celestrak ...")
    response = httpx.get(
        CELESTRAK, params=GROUPS[args.group], timeout=args.timeout, follow_redirects=True
    )
    response.raise_for_status()
    text = response.text

    if "Invalid query" in text or len(text) < 200:
        print(f"Celestrak returned an unusable response:\n{text[:400]}", file=sys.stderr)
        return 1

    elements = parse_tle_catalogue(text)
    if not elements:
        print("No usable element sets parsed from the response.", file=sys.stderr)
        return 1

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = out_dir / f"{args.group}_{stamp}.tle"
    raw_path.write_text(text)

    # A stable name the rest of the system can point at without knowing dates.
    latest = out_dir / f"{args.group}_latest.tle"
    latest.write_text(text)

    altitudes = []
    for element in elements:
        try:
            altitudes.append(element.perigee_km)
        except (ValueError, ZeroDivisionError):
            continue

    print(f"  parsed          {len(elements):,} element sets")
    if altitudes:
        leo = sum(1 for a in altitudes if a < 2000)
        print(f"  perigee < 2000 km  {leo:,} objects (LEO)")
        print(f"  perigee range      {min(altitudes):.0f} to {max(altitudes):.0f} km")
    print(f"  wrote           {raw_path}")
    print(f"  wrote           {latest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
