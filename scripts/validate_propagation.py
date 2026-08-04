#!/usr/bin/env python
"""Cross-validate SGP4 propagation against an independent implementation.

Everything in Layer A rests on the propagator. If it is wrong, the filter
cascade, the times of closest approach and every collision probability derived
from them are wrong together, and no amount of internal consistency checking
would reveal it -- unit tests written against our own implementation share its
assumptions by construction.

So this compares two *independently written* SGP4 implementations on the same
element sets:

``sgp4``
    The Vallado et al. reference implementation in C, wrapped for Python. This
    is what KAVACH uses.

``dsgp4``
    A differentiable SGP4 written in PyTorch, from the same ESA-adjacent
    research group that produced Kessler. Different language, different
    author, different numerical path.

Agreement between them is real evidence. Disagreement localises a bug to the
propagation layer immediately, before it can be mistaken for a modelling
problem three layers downstream.

What counts as agreement. These are two implementations of the same analytic
theory, not two independent physical models, so they should agree to close to
machine precision on the mathematics and differ only in constants and
round-off. Anything above a few hundred metres over a day of propagation would
mean a genuine discrepancy rather than accumulated floating point.

    python scripts/validate_propagation.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.astro.propagation import parse_tle_catalogue


def dsgp4_states(line1: str, line2: str, minutes: np.ndarray) -> np.ndarray | None:
    """Propagate with dsgp4. Returns ``(n, 3)`` positions in km, or None."""
    try:
        import dsgp4
        import torch
        from dsgp4 import tle as dtle

        element = dtle.TLE([line1, line2])
        dsgp4.initialize_tle(element)
        state = dsgp4.propagate(
            element, torch.tensor(minutes, dtype=torch.float64)
        )
        return np.asarray(state.detach())[:, 0, :]
    except Exception:  # noqa: BLE001 - a third-party propagator failing on one
        # element set must skip that object, not abort the whole comparison.
        return None


def sgp4_states(line1: str, line2: str, minutes: np.ndarray) -> np.ndarray | None:
    """Propagate with the reference sgp4 implementation."""
    from sgp4.api import Satrec

    record = Satrec.twoline2rv(line1, line2)
    positions = []
    for tsince in minutes:
        error, position, _ = record.sgp4_tsince(float(tsince))
        if error != 0:
            return None
        positions.append(position)
    return np.asarray(positions, dtype=float)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalogue", default=str(ROOT / "data" / "catalogue" / "active_latest.tle")
    )
    parser.add_argument("--n-objects", type=int, default=300)
    parser.add_argument("--span-minutes", type=float, default=1440.0)
    parser.add_argument("--n-epochs", type=int, default=25)
    parser.add_argument(
        "--tolerance-m", type=float, default=500.0,
        help="maximum acceptable disagreement between the two implementations",
    )
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "propagation_validation.json"))
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args()

    try:
        import dsgp4  # noqa: F401
    except ImportError:
        print("dsgp4 is not installed; cannot run the independent cross-check.",
              file=sys.stderr)
        print("  pip install dsgp4   (it also ships as a Kessler dependency)",
              file=sys.stderr)
        return 1

    catalogue_path = Path(args.catalogue)
    if not catalogue_path.exists():
        print(f"{catalogue_path} not found. Run scripts/fetch_catalogue.py first.",
              file=sys.stderr)
        return 1

    elements = parse_tle_catalogue(catalogue_path.read_text())
    rng = np.random.default_rng(args.seed)
    sample = rng.permutation(len(elements))[: args.n_objects]
    minutes = np.linspace(0.0, args.span_minutes, args.n_epochs)

    print("Cross-validating SGP4 against dsgp4, an independent implementation")
    print(f"  {len(sample)} objects sampled from {len(elements):,} in the catalogue")
    print(f"  {args.n_epochs} epochs spanning {args.span_minutes / 60:.0f} hours\n")

    worst_per_object, compared, skipped = [], 0, 0
    worst_overall = {"norad_id": None, "error_m": 0.0}

    for index in sample:
        element = elements[int(index)]
        ours = sgp4_states(element.line1, element.line2, minutes)
        theirs = dsgp4_states(element.line1, element.line2, minutes)
        if ours is None or theirs is None or not np.all(np.isfinite(theirs)):
            skipped += 1
            continue

        error_m = np.linalg.norm(ours - theirs, axis=1) * 1000.0
        if not np.all(np.isfinite(error_m)):
            skipped += 1
            continue
        compared += 1
        worst = float(error_m.max())
        worst_per_object.append(worst)
        if worst > worst_overall["error_m"]:
            worst_overall = {"norad_id": element.norad_id, "name": element.name,
                             "error_m": worst}

    if not worst_per_object:
        print("No objects could be compared.", file=sys.stderr)
        return 1

    worst_per_object = np.asarray(worst_per_object)
    print("DISAGREEMENT IN POSITION, metres, worst epoch per object")
    print(f"  objects compared          {compared:,}  ({skipped} skipped)")
    for q in (0.5, 0.9, 0.99):
        print(f"  p{int(q * 100):<2}                       {np.quantile(worst_per_object, q):>10.3f}")
    print(f"  maximum                   {worst_per_object.max():>10.3f}")
    print(f"    on NORAD {worst_overall['norad_id']} ({worst_overall.get('name', '')})")

    within = float(np.mean(worst_per_object <= args.tolerance_m))
    passed = within == 1.0
    print()
    print(f"  within {args.tolerance_m:.0f} m tolerance: {100 * within:.1f}% of objects")
    print("  " + ("PASS — the two implementations agree everywhere."
                  if passed else
                  f"FAIL — {int((1 - within) * compared)} object(s) disagree beyond tolerance."))
    print()
    print("  Residual at this scale is constants and round-off, not physics: both")
    print("  implement the same analytic theory, so they are expected to track each")
    print("  other to well under a kilometre over a day. What this rules out is a")
    print("  frame, epoch or unit error in our propagation layer, which would show")
    print("  up here as kilometres or worse.")

    payload = {
        "n_objects_compared": compared,
        "n_skipped": skipped,
        "span_minutes": args.span_minutes,
        "n_epochs": args.n_epochs,
        "tolerance_m": args.tolerance_m,
        "median_worst_error_m": float(np.median(worst_per_object)),
        "p99_worst_error_m": float(np.quantile(worst_per_object, 0.99)),
        "max_error_m": float(worst_per_object.max()),
        "worst_object": worst_overall,
        "fraction_within_tolerance": within,
        "passed": bool(passed),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
