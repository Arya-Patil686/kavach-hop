#!/usr/bin/env python
"""Does an operating point exist where KAVACH beats the fixed-threshold policy
on burn count *and* total delta-v, without giving up safety?

Why this script exists
----------------------
The headline replay shows KAVACH recommending fewer burns but spending more
propellant. The burn-timing diagnostic explains it: the threshold rule fires on
the *first* message that crosses the line, a median 6.3 days before closest
approach, while KAVACH waits for information and commits a median 2.0 days out.
Delta-v for a fixed displacement scales as ``1 / lead_time``, so every burn
KAVACH does make costs roughly three times as much.

That sets a hard arithmetic condition. If KAVACH's burns cost ``k`` times the
threshold rule's, it must avoid a fraction ``1 - 1/k`` of them merely to break
even on propellant. At ``k = 2.1`` that is 52% of all burns.

The question this script answers is whether any operating point reaches that.
Two knobs are swept:

``threshold``
    The operator's declared acceptable risk. Moves *both* policies: it is the
    fixed rule's trigger and, through :meth:`CostModel.from_profile`, KAVACH's
    break-even.

``disruption multiplier``
    Scales the fixed cost of executing a burn away from the value implied by
    the threshold. Moves *only* KAVACH, making it more or less reluctant. This
    is the knob that could in principle buy the 52%.

Safety is treated as a constraint, not a metric: a cell only counts as a win if
KAVACH misses no more high-risk events than the threshold rule does. Without
that constraint the sweep would happily report that never burning is optimal --
which is exactly the degenerate answer the propellant metric alone rewards.

Read the results against ``scripts/information_ceiling.py``, which measures how
many wasted burns are visible at all before the two-day blackout. On this
corpus that ceiling is 75.9% of burns, comfortably above the break-even the
cost ratio demands, so a poor result here is a statement about our policy
rather than about the data.

    python scripts/sweep_operating_point.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.data.features import FeatureSpec, add_derived_features
from kavach.data.kelvins import build_events, load_raw, split_events
from kavach.decision import budget
from kavach.decision.costs import CostModel, SpacecraftProfile
from kavach.decision.mdp import TransitionModel, solve
from kavach.ml.ensemble import ForecasterEnsemble
from kavach.ml.forecaster import ForecasterConfig
from run_replay import precompute_forecasts, replay_fixed_threshold, replay_kavach


def build_profile(threshold_log10: float) -> SpacecraftProfile:
    return SpacecraftProfile(
        norad_id=99999,
        name="Representative 3U cubesat",
        hard_body_radius_m=1.5,
        delta_v_budget_m_s=15.0,
        propulsion_type="chemical",
        risk_threshold=10.0**threshold_log10,
        mission_months_remaining=24.0,
        expected_events_per_year=2.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--model", default=str(ROOT / "data" / "models" / "forecaster.pt"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "operating_point_sweep.json"))
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--displacement-km", type=float, default=1.0)
    parser.add_argument(
        "--split",
        default="all",
        choices=["all", "train", "val", "test"],
        help="which events to sweep over; tune on 'val', report on 'test'",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[-7.0, -6.5, -6.0, -5.5, -5.0, -4.5, -4.0],
    )
    parser.add_argument(
        "--disruption-multipliers",
        type=float,
        nargs="+",
        default=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0],
    )
    parser.add_argument(
        "--chance-taus",
        type=float,
        nargs="+",
        default=[-1.0],
        help=(
            "chance-constraint levels to sweep; -1 means the pure expected-cost "
            "criterion with no chance constraint"
        ),
    )
    args = parser.parse_args()

    started = time.time()
    print("Loading corpus and model ...")
    raw = load_raw(args.data_dir, "train")
    frame, labels = build_events(raw)
    frame = add_derived_features(frame)
    splits = split_events(frame, labels, seed=args.seed)

    checkpoint = torch.load(args.model, weights_only=False)
    config = ForecasterConfig(**checkpoint["config"])
    ensemble = ForecasterEnsemble.from_state_dicts(checkpoint["states"], config)
    spec_data = checkpoint["feature_spec"]
    spec = FeatureSpec(
        columns=spec_data["columns"],
        medians=np.asarray(spec_data["medians"]),
        means=np.asarray(spec_data["means"]),
        stds=np.asarray(spec_data["stds"]),
        missing_indicator_columns=spec_data["missing_indicator_columns"],
    )
    transition = TransitionModel.fit(splits["train"].frame)

    if args.split == "all":
        sweep_frame, sweep_labels = frame, labels
    else:
        sweep_frame = splits[args.split].frame
        sweep_labels = splits[args.split].labels

    print(
        f"Forecasting every message prefix across {len(sweep_labels):,} "
        f"events ({args.split} split) ..."
    )
    forecasts = precompute_forecasts(
        ensemble, spec, sweep_frame, sweep_labels, risk_grid=transition.grid.centres
    )
    print(f"  done in {time.time() - started:.0f}s\n")

    # The threshold rule ignores the cost model entirely, so its result depends
    # only on the threshold and is computed once per column rather than per cell.
    fixed_cache: dict[float, object] = {}

    rows = []
    wins = []
    print(f"{'thresh':>7} {'disr x':>7} {'tau':>4} | {'fixed burns':>11} {'kav burns':>9} "
          f"{'burn cut':>8} | {'fixed dv':>9} {'kav dv':>9} {'dv cut':>8} | "
          f"{'miss f/k':>9} {'esc%':>6} {'win?':>5}")
    print("-" * 96)

    for threshold in args.thresholds:
        profile_for_fixed = build_profile(threshold)
        if threshold not in fixed_cache:
            fixed_cache[threshold] = replay_fixed_threshold(
                forecasts, sweep_labels, profile_for_fixed, threshold,
                args.displacement_km, threshold,
            )
        fixed = fixed_cache[threshold]

        for multiplier in args.disruption_multipliers:
          for tau in args.chance_taus:
              profile = build_profile(threshold)
              base = CostModel.from_profile(profile)
              scaled = CostModel(
                  collision_loss=base.collision_loss,
                  disruption_cost=base.disruption_cost * multiplier,
                  analyst_cost=base.analyst_cost * multiplier,
                  delta_v_shadow_price_per_m_s=base.delta_v_shadow_price_per_m_s,
                  debris_externality=base.debris_externality,
              )
              state = budget.build_state(profile)
              cost_model = scaled.with_shadow_price(budget.shadow_price(state, scaled))
              solution = solve(transition, profile, cost_model)

              kavach = replay_kavach(
                  forecasts, sweep_labels, profile, cost_model, transition, solution,
                  args.displacement_km, threshold,
                  None if tau < 0 else tau,
              )

              burn_cut = (
                  100.0 * (fixed.n_manoeuvres - kavach.n_manoeuvres) / fixed.n_manoeuvres
                  if fixed.n_manoeuvres
                  else 0.0
              )
              dv_cut = (
                  100.0 * (fixed.total_delta_v_m_s - kavach.total_delta_v_m_s)
                  / fixed.total_delta_v_m_s
                  if fixed.total_delta_v_m_s
                  else 0.0
              )
              safe = kavach.n_missed <= fixed.n_missed
              win = safe and burn_cut > 0 and dv_cut > 0

              row = {
                  "threshold_log10": threshold,
                  "disruption_multiplier": multiplier,
                  "chance_tau": None if tau < 0 else tau,
                  "fixed": fixed.summary(),
                  "kavach": kavach.summary(),
                  "burn_reduction_pct": burn_cut,
                  "delta_v_reduction_pct": dv_cut,
                  "escalation_rate_pct": (
                    100.0 * kavach.n_escalations / max(kavach.n_events, 1)
                ),
                "zero_missed": bool(kavach.n_missed == 0),
                "safety_held": bool(safe),
                  "win": bool(win),
                  "cost_ratio_per_burn": (
                      kavach.mean_delta_v / fixed.mean_delta_v if fixed.mean_delta_v else None
                  ),
              }
              rows.append(row)
              if win:
                  wins.append(row)

              print(
                  f"{threshold:>7.1f} {multiplier:>7.2f} "
                  f"{'  --' if tau < 0 else f'{tau:>4.2f}'} | {fixed.n_manoeuvres:>11,} "
                  f"{kavach.n_manoeuvres:>9,} {burn_cut:>7.1f}% | "
                  f"{fixed.total_delta_v_m_s:>9.3f} {kavach.total_delta_v_m_s:>9.3f} "
                  f"{dv_cut:>7.1f}% | {fixed.n_missed:>4}/{kavach.n_missed:<4} "
                  f"{'YES' if win else ('--' if safe else 'UNSAFE'):>5}"
              )

    print()
    print("=" * 96)
    if wins:
        best = min(wins, key=lambda r: r["kavach"]["total_delta_v_m_s"])
        print(f"FOUND {len(wins)} operating point(s) where KAVACH wins on both, safely.")
        print(
            f"  Best: threshold 1e{best['threshold_log10']:.1f}, "
            f"disruption x{best['disruption_multiplier']:.2f}"
        )
        print(
            f"        {best['burn_reduction_pct']:.1f}% fewer burns, "
            f"{best['delta_v_reduction_pct']:.1f}% less delta-v, "
            f"{best['kavach']['n_missed_high_risk']} missed vs "
            f"{best['fixed']['n_missed_high_risk']}"
        )
    else:
        print("NO operating point beats the threshold rule on both, at any safe setting.")
        print()
        print("  Every safe setting either burns too often to win on propellant, or")
        print("  buys the propellant saving by missing high-risk events the threshold")
        print("  rule catches. Compare against scripts/information_ceiling.py to see")
        print("  whether the headroom exists at all before concluding this is the data.")

    payload = {
        "n_events": len(sweep_labels),
        "split": args.split,
        "n_true_high_risk_at_1e-6": int((sweep_labels >= -6.0).sum()),
        "thresholds": args.thresholds,
        "disruption_multipliers": args.disruption_multipliers,
        "cells": rows,
        "n_wins": len(wins),
        "wins": wins,
        "elapsed_seconds": time.time() - started,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {out_path}  ({time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
