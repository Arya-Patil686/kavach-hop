#!/usr/bin/env python
"""Derive the demonstration's narrative facts from the trained model.

The interface tells a judge exactly what to try: scrub to a particular message
and watch the recommendation flip, drag the propellant budget to a particular
value and watch it flip back. Those are claims about model behaviour, and
writing them into prose freezes them at the moment they were observed. Retrain
the forecaster, change the cost calibration, or move the chance-constraint
level and the on-screen instructions quietly become wrong -- pointing a judge
at message 7 and having nothing happen is worse than saying nothing at all.

So they are measured rather than asserted. This walks the demonstration event
message by message under the shipped profile, finds where the recommendation
actually changes, then sweeps the propellant budget to find where the
cost-driven flip actually sits, and writes both to an artefact the interface
renders from and ``make verify`` checks.

    python scripts/derive_demo_narrative.py

Writes ``artifacts/demo_narrative.json`` and the copy the frontend imports at
build time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.api.state import AppState
from kavach.data.kelvins import FORECAST_HORIZON_DAYS
from kavach.decision.costs import SpacecraftProfile
from kavach.engine import DEFAULT_CHANCE_CONSTRAINT_TAU

# Must match frontend/src/lib/api.js DEFAULT_PROFILE. Verified by make verify.
DEMO_EVENT = 8583
QUIET_EVENT = 2427
DEMO_HBR_M = 3.55
DEMO_BUDGET_M_S = 60.0
DEMO_THRESHOLD = 1e-6


def build_profile(budget_m_s: float) -> SpacecraftProfile:
    return SpacecraftProfile(
        norad_id=25544,
        name="Demonstration spacecraft",
        hard_body_radius_m=DEMO_HBR_M,
        delta_v_budget_m_s=budget_m_s,
        propulsion_type="chemical",
        risk_threshold=DEMO_THRESHOLD,
        mission_months_remaining=24.0,
        expected_events_per_year=2.0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", type=int, default=DEMO_EVENT)
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "demo_narrative.json"))
    parser.add_argument(
        "--frontend-out",
        default=str(ROOT / "frontend" / "src" / "generated" / "demoNarrative.json"),
    )
    args = parser.parse_args()

    state = AppState()
    state.load()
    engine = state.engine
    engine.chance_constraint_tau = DEFAULT_CHANCE_CONSTRAINT_TAU

    history = state.event_history(args.event)
    if history is None:
        print(f"event {args.event} not found", file=sys.stderr)
        return 1
    admissible = history[history["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    admissible = admissible.sort_values("time_to_tca", ascending=False)
    n_messages = len(admissible)

    print(f"Deriving the demonstration narrative from event {args.event}")
    print(f"  {n_messages} admissible messages, profile {DEMO_BUDGET_M_S:.0f} m/s "
          f"at a {DEMO_THRESHOLD:.0e} threshold, tau {DEFAULT_CHANCE_CONSTRAINT_TAU}\n")

    # ---- 1. Walk the sequence and find where the recommendation changes.
    profile = build_profile(DEMO_BUDGET_M_S)
    walk = []
    for k in range(1, n_messages + 1):
        assessment = engine.assess(
            event_id=str(args.event), profile=profile, cdm_history=admissible.head(k)
        )
        row = admissible.iloc[k - 1]
        walk.append(
            {
                "message": k,
                "time_to_tca": float(row["time_to_tca"]),
                "reported_risk": float(row["risk"]),
                "collision_probability": assessment.collision_probability,
                "recommendation": assessment.decision.recommendation,
                "delta_v_m_s": (
                    assessment.manoeuvre.delta_v_m_s
                    if assessment.manoeuvre and assessment.manoeuvre.feasible
                    else None
                ),
            }
        )
        print(f"  message {k:>2}  T-{row['time_to_tca']:.2f}d  "
              f"reported 1e{row['risk']:.2f}  {assessment.decision.recommendation}")

    # The flip is the first message whose recommendation differs from the first.
    opening = walk[0]["recommendation"]
    flip = next((w for w in walk if w["recommendation"] != opening), None)
    if flip is None:
        print("\nNo change of recommendation across the sequence.", file=sys.stderr)
        print("The demonstration event no longer has an arc; pick another.", file=sys.stderr)
        return 1

    before = walk[flip["message"] - 2]
    risk_jump = flip["reported_risk"] - before["reported_risk"]

    print(f"\n  FLIP at message {flip['message']} (T-{flip['time_to_tca']:.2f}d): "
          f"{opening} -> {flip['recommendation']}")
    print(f"    reported risk 1e{before['reported_risk']:.2f} -> "
          f"1e{flip['reported_risk']:.2f}  ({risk_jump:+.1f} orders)")

    # ---- 2. Sweep the propellant budget at the final message.
    print("\n  Sweeping the propellant budget at the final message ...")
    budget_walk = []
    for budget in (5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150):
        assessment = engine.assess(
            event_id=str(args.event), profile=build_profile(float(budget)),
            cdm_history=admissible,
        )
        budget_walk.append(
            {"budget_m_s": budget, "recommendation": assessment.decision.recommendation}
        )

    manoeuvring = [b for b in budget_walk if b["recommendation"] == "manoeuvre"]
    not_manoeuvring = [b for b in budget_walk if b["recommendation"] != "manoeuvre"]
    if not manoeuvring or not not_manoeuvring:
        print("\nThe budget no longer changes the recommendation on this event.",
              file=sys.stderr)
        print("The N3 demonstration claim is not currently true; fix or restate it.",
              file=sys.stderr)
        return 1

    lowest_manoeuvre = min(b["budget_m_s"] for b in manoeuvring)
    highest_other = max(
        b["budget_m_s"] for b in not_manoeuvring if b["budget_m_s"] < lowest_manoeuvre
    )
    contrast = next(
        b for b in budget_walk if b["budget_m_s"] == highest_other
    )

    print(f"    budgets that manoeuvre : >= {lowest_manoeuvre} m/s")
    print(f"    contrast (escalates)   : {highest_other} m/s "
          f"-> {contrast['recommendation']}")

    # ---- 3. The chance-constraint frontier the panel offers as helper text.
    # Also read rather than transcribed: the same drift argument applies, and
    # this one had already been copied by hand once.
    sweep_path = ROOT / "artifacts" / "zero_miss_sweep.json"
    frontier = []
    if sweep_path.exists():
        sweep = json.loads(sweep_path.read_text())
        for cell in sweep["cells"]:
            frontier.append(
                {
                    "tau": cell["chance_tau"],
                    "missed": cell["kavach"]["n_missed_high_risk"],
                    "burns": round(cell["burn_reduction_pct"], 1),
                    "deltaV": round(cell["delta_v_reduction_pct"], 1),
                    "escalation": round(cell["escalation_rate_pct"], 1),
                }
            )
        frontier.sort(key=lambda c: c["tau"])
        print(f"\n  Frontier: {len(frontier)} chance-constraint levels from {sweep_path.name}")
    else:
        print(f"\n  {sweep_path.name} missing; frontier left empty", file=sys.stderr)

    narrative = {
        "demo_event_id": args.event,
        "quiet_event_id": QUIET_EVENT,
        "n_messages": n_messages,
        "profile": {
            "hard_body_radius_m": DEMO_HBR_M,
            "delta_v_budget_m_s": DEMO_BUDGET_M_S,
            "risk_threshold": DEMO_THRESHOLD,
            "chance_constraint_tau": DEFAULT_CHANCE_CONSTRAINT_TAU,
        },
        "flip": {
            "before_message": flip["message"] - 1,
            "message": flip["message"],
            "from": opening,
            "to": flip["recommendation"],
            "time_to_tca_before": before["time_to_tca"],
            "time_to_tca": flip["time_to_tca"],
            "reported_risk_before": before["reported_risk"],
            "reported_risk_after": flip["reported_risk"],
            "risk_jump_orders": risk_jump,
            "delta_v_m_s": flip["delta_v_m_s"],
        },
        "budget_contrast": {
            "manoeuvres_at_or_above_m_s": lowest_manoeuvre,
            "contrast_budget_m_s": highest_other,
            "contrast_recommendation": contrast["recommendation"],
            "sweep": budget_walk,
        },
        "tau_frontier": frontier,
        "walk": walk,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(narrative, indent=2, default=float))
    print(f"\nWrote {out}")

    frontend_out = Path(args.frontend_out)
    frontend_out.parent.mkdir(parents=True, exist_ok=True)
    frontend_out.write_text(json.dumps(narrative, indent=2, default=float))
    print(f"Wrote {frontend_out}")
    print("\nThe interface renders its guidance from this file, so a retrain that")
    print("moves the flip moves the on-screen text with it -- and make verify fails")
    print("if the two ever disagree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
