#!/usr/bin/env python
"""Validate Layer A's probability of collision against ESA's own values.

This is the strongest independent check available for the physics, and it does
not need a network connection.

Every CDM in the Kelvins corpus carries both the encounter geometry -- relative
position, relative velocity, per-object covariances -- and the collision
probability ESA's Space Debris Office computed from it operationally. So the
geometry can be fed to our own Foster 2D integral and the answer compared
against the number a different implementation, at a different institution,
produced from the same inputs.

Why this beats a SOCRATES cross-reference. Comparing screening output against
CelesTrak's SOCRATES close-approach reports is confounded: the two pipelines
consume element sets published at different epochs, so times of closest
approach differ by seconds and miss distances by hundreds of metres for
reasons that have nothing to do with whether either is correct. Here the
inputs are *identical* by construction, so any disagreement is ours.

What is being compared, precisely. We reconstruct the combined covariance as a
diagonal in RTN from the published per-axis sigmas. The corpus also ships
off-diagonal terms, which ESA's own computation uses and this reconstruction
discards, so exact agreement is not expected -- the residual is a measure of
how much the off-diagonal structure matters, on top of any error of ours.

    python scripts/validate_pc.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.astro.pc import collision_probability
from kavach.data.kelvins import build_events, load_raw

REQUIRED = [
    "relative_position_r", "relative_position_t", "relative_position_n",
    "relative_velocity_r", "relative_velocity_t", "relative_velocity_n",
    "t_sigma_r", "t_sigma_t", "t_sigma_n",
    "c_sigma_r", "c_sigma_t", "c_sigma_n",
    "t_span", "c_span",
]


def residuals_for(rows, hbr_m, monte_carlo_samples=0):
    """log10 Pc computed by us minus the value ESA reported, per row."""
    reported, computed, agreed = [], [], []
    hbr_m = np.asarray(hbr_m, dtype=float)

    for (_, row), hbr in zip(rows.iterrows(), hbr_m, strict=True):
        v_rel = np.array([row.relative_velocity_r, row.relative_velocity_t,
                          row.relative_velocity_n]) / 1000.0
        if np.linalg.norm(v_rel) <= 0:
            continue
        r_rel = np.array([row.relative_position_r, row.relative_position_t,
                          row.relative_position_n]) / 1000.0
        covariance = np.diag([
            (row.t_sigma_r**2 + row.c_sigma_r**2) / 1e6,
            (row.t_sigma_t**2 + row.c_sigma_t**2) / 1e6,
            (row.t_sigma_n**2 + row.c_sigma_n**2) / 1e6,
        ])
        result = collision_probability(
            r_rel, v_rel, covariance, hbr / 1000.0,
            monte_carlo_samples=monte_carlo_samples,
        )
        reported.append(float(row.risk))
        computed.append(float(np.log10(max(result.value, 1e-30))))
        if monte_carlo_samples:
            agreed.append(result.agrees_with_monte_carlo())

    return np.asarray(reported), np.asarray(computed), agreed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--n-samples", type=int, default=3000)
    parser.add_argument("--monte-carlo-samples", type=int, default=0)
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "pc_validation.json"))
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args()

    raw = load_raw(args.data_dir, "train")
    frame, _ = build_events(raw)

    usable = frame.dropna(subset=REQUIRED)
    # Rows at the -30 floor carry no information: ESA reports "negligible"
    # rather than a computed value, so there is nothing to agree with.
    usable = usable[usable["risk"] > -29.0]
    if len(usable) > args.n_samples:
        usable = usable.sample(args.n_samples, random_state=args.seed)

    # The hard-body radius is not published directly, but the object *spans*
    # are, for every row. Using them per row is far better than assuming one
    # global radius. What remains ambiguous is only the convention: whether a
    # published span is a diameter or a radius, and whether the combined
    # hard-body radius is their sum or their mean. That is a single scalar, so
    # we fit it rather than guess, and report the residual spread at the fit.
    span_sum = (usable["t_span"] + usable["c_span"]).to_numpy(dtype=float)

    print(f"Comparing {len(usable):,} real CDMs against ESA's computed risk")
    print(f"  object spans published for every row: combined span median "
          f"{np.median(span_sum):.1f} m")
    print("  fitting the one ambiguous scalar (span convention) ...\n")

    fit_rows = usable.head(min(600, len(usable)))
    fit_span = (fit_rows["t_span"] + fit_rows["c_span"]).to_numpy(dtype=float)

    best_scale, best_bias = 1.0, np.inf
    trace = []
    for scale in (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
        rep, comp, _ = residuals_for(fit_rows, fit_span * scale)
        live = (rep > -29.0) & (comp > -29.0)
        bias = float(np.median(comp[live] - rep[live])) if live.any() else np.inf
        trace.append({"scale": scale, "median_residual": bias})
        print(f"    span x {scale:<5} -> median residual {bias:+.3f} decades")
        if abs(bias) < abs(best_bias):
            best_scale, best_bias = scale, bias
    print(f"\n  best scale {best_scale} (combined HBR = {best_scale} x (t_span + c_span))\n")

    hbr = span_sum * best_scale
    reported, computed, agreed_mc = residuals_for(
        usable, hbr, monte_carlo_samples=args.monte_carlo_samples
    )
    residual = computed - reported
    live = (reported > -29.0) & (computed > -29.0)
    live_residual = residual[live]

    print("AGREEMENT IN log10 COLLISION PROBABILITY")
    print(f"  rows compared                {len(reported):,}")
    print(f"  neither side at the floor    {int(live.sum()):,}")
    print(f"  median residual              {np.median(live_residual):+.3f}")
    print(f"  mean absolute residual       {np.mean(np.abs(live_residual)):.3f}")
    print(f"  correlation                  {np.corrcoef(reported[live], computed[live])[0, 1]:.4f}")
    within = {
        f"within_{t}_decade": float(np.mean(np.abs(live_residual) <= t))
        for t in (0.25, 0.5, 1.0, 2.0)
    }
    print()
    for k, v in within.items():
        print(f"  {k.replace('_', ' ').replace('decade', 'decade:'):<24} {100 * v:>5.1f}%")

    if agreed_mc:
        print(f"\n  Monte Carlo cross-check agreed on {100 * np.mean(agreed_mc):.1f}% of rows")

    print()
    print("  What the residual still contains, and why none of it is free to remove:")
    print("  ESA computed these with the full covariance including off-diagonal")
    print("  terms; we reconstruct a diagonal from the published per-axis sigmas,")
    print("  because that is what a CDM consumer generally has. The remaining")
    print("  spread is therefore an upper bound on our error, not a measurement of")
    print("  it -- part of it is the off-diagonal structure we discarded.")

    payload = {
        "n_rows": len(reported),
        "n_live": int(live.sum()),
        "fitted_span_scale": best_scale,
        "span_scale_trace": trace,
        "median_hbr_m": float(np.median(hbr)),
        "median_residual": float(np.median(live_residual)),
        "mean_absolute_residual": float(np.mean(np.abs(live_residual))),
        "correlation": float(np.corrcoef(reported[live], computed[live])[0, 1]),
        **within,
        "monte_carlo_agreement": float(np.mean(agreed_mc)) if agreed_mc else None,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
