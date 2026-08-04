#!/usr/bin/env python
"""Validate the screening cascade (Layer A, dataset D3).

The cascade exists to make an all-pairs problem tractable, and it is only
allowed to do that by discarding pairs that *provably cannot* conjoin. A filter
that is merely fast is worthless; a filter that is quietly over-aggressive
produces a demonstration that confidently reports nothing. So the question this
script answers is not "is it fast" but "did it drop anything real".

Two checks, in order of strength.

**Brute-force reference (offline, primary).** The same catalogue is screened
twice: once through the full cascade, and once with stages 1 and 2 disabled so
every candidate is propagated and examined. Anything the brute force finds that
the cascade missed is a filter bug. This needs no network and is exact --
identical inputs, identical propagator, the only difference being the filters
under test.

**SOCRATES cross-reference (network, secondary).** CelesTrak publishes
precomputed close-approach reports. Agreement is reassuring but weaker
evidence: the two pipelines consume element sets published at different
epochs, so times of closest approach differ by seconds and miss distances by
hundreds of metres for reasons unrelated to whether either is right. It is a
sanity check, not a proof, and it is reported as such.

    python scripts/validate_screening.py --norad-id 25544
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.astro.crossvalidate import cross_validate, parse_socrates, summarise
from kavach.astro.propagation import (
    parse_tle_catalogue,
    propagate,
    propagate_many,
    time_grid,
)
from kavach.astro.screening import (
    ScreeningConfig,
    _deduplicate,
    _local_minima,
    _refine_tca,
    apogee_perigee_filter,
    orbit_path_filter,
    screen,
)

SOCRATES_CANDIDATES = (
    "https://celestrak.org/SOCRATES/",
    "https://celestrak.org/SOCRATES/search.php",
)


def brute_force_screen(primary, candidates, start, config):
    """Screen with the geometric filters disabled.

    Propagates every candidate and examines every local minimum, so the only
    thing separating this from :func:`screen` is stages 1 and 2. Slow by
    design: it is the reference, not the product.
    """
    grid = time_grid(start, config.span_days * 24.0, config.coarse_step_s)
    primary_ephemeris = propagate(primary, grid)
    secondaries = propagate_many(candidates, grid)
    by_id = {tle.norad_id: tle for tle in candidates}

    found = []
    for norad_id, ephemeris in secondaries.items():
        separation = np.linalg.norm(
            ephemeris.positions - primary_ephemeris.positions, axis=1
        )
        for index in _local_minima(separation, config.threshold_km + config.pad_km):
            lo = grid[max(index - 1, 0)]
            hi = grid[min(index + 1, len(grid) - 1)]
            tca, miss = _refine_tca(primary, by_id[norad_id], lo, hi)
            if miss > config.threshold_km:
                continue
            at_tca = np.array([tca])
            rp, rs = propagate(primary, at_tca), propagate(by_id[norad_id], at_tca)
            speed = float(np.linalg.norm(rs.velocities[0] - rp.velocities[0]))
            if speed < config.min_relative_speed_km_s:
                continue
            found.append((norad_id, tca, miss))
    return found


def fetch_socrates(timeout: float = 25.0):
    """Fetch the SOCRATES report, or return None with the reason."""
    for url in SOCRATES_CANDIDATES:
        try:
            response = httpx.get(
                url, timeout=timeout, follow_redirects=True,
                headers={"User-Agent": "kavach-research/0.1"},
            )
            if response.status_code == 200 and len(response.text) > 500:
                return response.text, url
        except (httpx.HTTPError, OSError) as exc:
            last = f"{type(exc).__name__}: {exc}"
            continue
        last = f"HTTP {response.status_code}, {len(response.text)} bytes"
    return None, last


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--norad-id", type=int, default=25544)
    # Deliberately looser than the operational threshold. At 25 km over two
    # days a LEO primary typically has no close approaches at all, and a
    # brute-force comparison that finds nothing on both sides "passes" while
    # proving nothing. A wide net puts hundreds of real approaches on both
    # sides of the comparison, which is what makes the filter recall claim
    # mean something.
    parser.add_argument("--threshold-km", type=float, default=150.0)
    parser.add_argument("--span-days", type=float, default=3.0)
    parser.add_argument("--max-secondaries", type=int, default=3000)
    parser.add_argument(
        "--catalogue", default=str(ROOT / "data" / "catalogue" / "active_latest.tle")
    )
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "screening_validation.json"))
    parser.add_argument("--skip-socrates", action="store_true")
    parser.add_argument(
        "--epoch",
        default=None,
        help=(
            "ISO screening epoch. Defaults to the primary's own TLE epoch, "
            "which makes the run reproducible for a given catalogue snapshot; "
            "'now' screens from the current time instead."
        ),
    )
    args = parser.parse_args()

    catalogue_path = Path(args.catalogue)
    if not catalogue_path.exists():
        print(f"{catalogue_path} not found. Run scripts/fetch_catalogue.py first.",
              file=sys.stderr)
        return 1

    elements = parse_tle_catalogue(catalogue_path.read_text())
    by_id = {e.norad_id: e for e in elements}
    primary = by_id.get(args.norad_id)
    if primary is None:
        print(f"NORAD {args.norad_id} is not in the catalogue.", file=sys.stderr)
        return 1

    secondaries = [e for e in elements if e.norad_id != args.norad_id][: args.max_secondaries]
    config = ScreeningConfig(threshold_km=args.threshold_km, span_days=args.span_days)

    # Screening from "now" makes the close-approach count drift between runs,
    # which is fine operationally and useless as a regression check. Anchoring
    # to the primary's own element-set epoch makes a given catalogue snapshot
    # reproduce exactly, and keeps propagation close to where the elements are
    # valid.
    if args.epoch is None:
        record = primary.satrec()
        start = datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(
            days=record.jdsatepoch + record.jdsatepochF - 2451544.5
        )
    elif args.epoch == "now":
        start = datetime.now(timezone.utc)
    else:
        start = datetime.fromisoformat(args.epoch).replace(tzinfo=timezone.utc)
    print(f"  screening epoch {start.isoformat(timespec='seconds')}")

    print(f"Screening {primary.name} (NORAD {primary.norad_id})")
    print(f"  against {len(secondaries):,} objects over {args.span_days:.1f} days\n")

    # ---- Check 1: brute force ----------------------------------------
    print("=" * 78)
    print("CHECK 1 — BRUTE-FORCE REFERENCE (the filters must drop nothing real)")
    print("=" * 78)

    cascade = screen(primary, secondaries, start, config)
    stage1 = apogee_perigee_filter(primary, secondaries, config.threshold_km + config.pad_km)
    stage2 = orbit_path_filter(primary, stage1, config.threshold_km + config.pad_km)
    print(f"  cascade: {len(secondaries):,} -> {len(stage1):,} after apogee-perigee "
          f"-> {len(stage2):,} after orbit-path")
    print(f"  cascade found {len(cascade)} close approach(es)")

    reference = _deduplicate(
        [
            type(
                "CA", (), {
                    "secondary_id": n, "tca": t, "miss_distance_km": m,
                    "relative_speed_km_s": 0.0,
                },
            )()
            for n, t, m in brute_force_screen(primary, secondaries, start, config)
        ]
    )
    print(f"  brute force found {len(reference)} close approach(es)")

    missed = [
        r for r in reference
        if not any(
            r.secondary_id == a.secondary_id
            and abs((r.tca - a.tca).total_seconds()) < 120
            for a in cascade
        )
    ]

    vacuous = len(reference) == 0
    if missed:
        print(f"\n  FAIL: the cascade dropped {len(missed)} real close approach(es):")
        for r in missed[:10]:
            print(f"    NORAD {r.secondary_id} at {r.tca.isoformat(timespec='seconds')}, "
                  f"{r.miss_distance_km:.3f} km")
    elif vacuous:
        # Guard against a test that passes by finding nothing on either side.
        print("\n  INCONCLUSIVE: neither method found any close approach, so the")
        print("  comparison is vacuous. Widen --threshold-km, --span-days or")
        print("  --max-secondaries until the reference finds something to miss.")
    else:
        print(f"\n  PASS: all {len(reference)} close approaches the brute force found")
        print("        survived the cascade. Filter recall is 100%.")
        if len(secondaries):
            saved = 100.0 * (1 - len(stage2) / len(secondaries))
            print(f"        The filters removed {saved:.1f}% of candidates and cost nothing.")

    # ---- Check 2: physical plausibility ------------------------------
    print()
    print("=" * 78)
    print("CHECK 2 — PHYSICAL PLAUSIBILITY")
    print("=" * 78)
    problems = []
    for approach in cascade:
        if approach.miss_distance_km < 0:
            problems.append(f"negative miss distance for {approach.secondary_id}")
        if not (config.min_relative_speed_km_s <= approach.relative_speed_km_s < 20.0):
            problems.append(
                f"implausible relative speed {approach.relative_speed_km_s:.3f} km/s "
                f"for {approach.secondary_id}"
            )
        if not (start - timedelta(minutes=1) <= approach.tca
                <= start + timedelta(days=args.span_days + 0.01)):
            problems.append(f"TCA outside the screening window for {approach.secondary_id}")
    print("  all reported approaches are physically plausible" if not problems
          else "\n".join(f"  FAIL  {p}" for p in problems[:10]))

    if cascade:
        print(f"\n  closest: NORAD {cascade[0].secondary_id} at "
              f"{cascade[0].miss_distance_km:.3f} km, "
              f"{cascade[0].relative_speed_km_s:.3f} km/s")

    # ---- Check 3: SOCRATES -------------------------------------------
    print()
    print("=" * 78)
    print("CHECK 3 — SOCRATES CROSS-REFERENCE (dataset D3)")
    print("=" * 78)
    socrates_status: dict = {"attempted": not args.skip_socrates}

    if args.skip_socrates:
        print("  skipped by request")
    else:
        text, detail = fetch_socrates()
        if text is None:
            print(f"  UNAVAILABLE — {detail}")
            print("  CelesTrak was not reachable from this host, so the cross-reference")
            print("  did not run. It is the secondary check; Check 1 is binding and does")
            print("  not depend on it. Re-run with network access to complete D3.")
            socrates_status.update({"reachable": False, "ran": False, "detail": detail})
        else:
            print(f"  fetched {len(text):,} bytes from {detail}")
            try:
                records = parse_socrates(text)
            except ValueError as exc:
                # A layout change must be loud. Reporting "0 disagreements"
                # after understanding none of the response would be a lie.
                print(f"  PARSE FAILED — {exc}")
                socrates_status.update(
                    {"reachable": True, "ran": False, "parse_error": str(exc)}
                )
                records = []

            if records:
                print(f"  parsed {len(records)} close-approach record(s)")
                results = cross_validate(records[:200], by_id)
                summary = summarise(results)

                print(f"  recomputed {summary['n_recovered']}/{summary['n_records']} "
                      f"with our own propagator "
                      f"({100 * summary['recovery_rate']:.0f}% recovery)")
                if summary["tca_difference_s"]:
                    t = summary["tca_difference_s"]
                    r = summary["range_difference_km"]
                    print(f"    |TCA difference|    median {t['median']:.1f} s, "
                          f"p90 {t['p90']:.1f} s, max {t['max']:.1f} s")
                    print(f"    |range difference|  median {r['median']:.3f} km, "
                          f"p90 {r['p90']:.3f} km, max {r['max']:.3f} km")
                print("  Differences of seconds and hundreds of metres are expected and")
                print("  are not a defect: SOCRATES consumes element sets published at a")
                print("  different epoch. What would matter is a pair we cannot recover")
                print("  at all, or a TCA out by minutes.")
                socrates_status.update(
                    {"reachable": True, "ran": True, "url": detail, **summary}
                )

    payload = {
        "primary": {"norad_id": primary.norad_id, "name": primary.name},
        "screened_against": len(secondaries),
        "threshold_km": args.threshold_km,
        "span_days": args.span_days,
        "cascade_survivors": {"stage1": len(stage1), "stage2": len(stage2)},
        "n_cascade": len(cascade),
        "n_brute_force": len(reference),
        "n_missed_by_cascade": len(missed),
        "cascade_recall_ok": bool(not missed and not vacuous),
        "comparison_vacuous": bool(vacuous),
        "sanity_problems": problems,
        "socrates": socrates_status,
        "close_approaches": [
            {
                "secondary_id": a.secondary_id,
                "secondary_name": a.secondary_name,
                "tca": a.tca.isoformat(),
                "miss_distance_km": a.miss_distance_km,
                "relative_speed_km_s": a.relative_speed_km_s,
            }
            for a in cascade[:50]
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nWrote {out}")

    return 1 if (missed or problems or vacuous) else 0


if __name__ == "__main__":
    raise SystemExit(main())
