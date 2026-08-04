#!/usr/bin/env python
"""Objective O5 — historical replay across the ESA corpus.

This produces the number the whole project is built to state:

    "Over historical replay of the ESA corpus, KAVACH matched the safety of a
     fixed-threshold policy while recommending materially fewer manoeuvres,
     equivalent to N additional months of mission life."

How the replay works
--------------------
Each event is walked message by message, exactly as an operator would
experience it. At every admissible CDM the policy under test sees only the
messages that had arrived by then and must choose: wait, manoeuvre, or
escalate. A manoeuvre ends the event and books its delta-v, priced at the lead
time remaining when the burn was committed -- so a policy that dithers pays
more for the same protection.

The two policies compared
-------------------------
``fixed-threshold``
    The status quo for an operator without flight dynamics support: burn as
    soon as a message reports risk above the threshold. Simple, safe, and
    expensive.

``kavach``
    The value-of-waiting engine: burn only when the expected cost of acting now
    is lower than the expected cost of deciding after the next message, and
    never past the decision deadline.

Safety is a hard constraint, not a metric to trade against. An event whose
final risk lands at or above the danger threshold and which the policy never
acted on is a *missed event*, and the target is zero.

    python scripts/run_replay.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.data.features import FeatureSpec, add_derived_features
from kavach.data.kelvins import (
    FORECAST_HORIZON_DAYS,
    build_events,
    load_raw,
    split_events,
)
from kavach.decision import budget
from kavach.decision.costs import CostModel, SpacecraftProfile
from kavach.decision.mdp import (
    TransitionModel,
    required_delta_v_m_s,
    solve,
)
from kavach.decision.value_of_waiting import analyse
from kavach.ml.ensemble import ForecasterEnsemble
from kavach.ml.forecaster import ForecasterConfig

DEFAULT_DANGER_THRESHOLD = -6.0
"""Final log-risk at or above which an event should have been acted on.

This is both the safety definition and the operator's declared action
threshold, and the two must be the same number for the comparison to mean
anything. The cost model is calibrated from it via
:meth:`CostModel.from_profile`, so the policy's break-even sits exactly where
the operator said it should.

Defaulting to 1e-6 models a conservative operator and matches ESA's own
high-risk definition, which is also the only threshold at which this corpus
carries enough events to say anything statistically.
"""


@dataclass
class PolicyResult:
    """What one policy did across the whole corpus."""

    name: str
    n_events: int = 0
    n_manoeuvres: int = 0
    n_escalations: int = 0
    total_delta_v_m_s: float = 0.0
    missed_events: list[int] = field(default_factory=list)
    manoeuvre_delta_vs: list[float] = field(default_factory=list)
    burn_lead_days: list[float] = field(default_factory=list)
    """Lead time remaining when each burn was committed. This is what decides
    the price of a burn, so it is the diagnostic for *why* one policy spends
    more propellant than another."""
    unnecessary_manoeuvres: int = 0
    """Burns on events whose final risk turned out to be harmless."""

    per_event: dict[int, dict] = field(default_factory=dict)
    """What this policy did on each event, keyed by event id.

    Populated only under ``--trace``. The aggregate figures above are what the
    submission quotes; this is the same run recorded event by event so the
    interface can show the decisions accumulating into those totals rather than
    asserting them. Totals recomputed from here must agree with the aggregates
    exactly, and ``make verify`` checks that they do.
    """

    def record(
        self,
        event_id: int,
        *,
        action: str,
        delta_v: float,
        final_risk: float,
        danger_threshold: float,
        missed: bool,
        time_to_tca: float | None,
    ) -> None:
        self.per_event[int(event_id)] = {
            "action": action,
            "delta_v_m_s": delta_v,
            "high_risk": bool(final_risk >= danger_threshold),
            "missed": bool(missed),
            "decided_at_days": time_to_tca,
        }

    @property
    def n_missed(self) -> int:
        return len(self.missed_events)

    @property
    def mean_delta_v(self) -> float:
        return float(np.mean(self.manoeuvre_delta_vs)) if self.manoeuvre_delta_vs else 0.0

    @property
    def mean_burn_lead_days(self) -> float:
        return float(np.mean(self.burn_lead_days)) if self.burn_lead_days else 0.0

    @property
    def median_burn_lead_days(self) -> float:
        return float(np.median(self.burn_lead_days)) if self.burn_lead_days else 0.0

    def summary(self) -> dict:
        return {
            "policy": self.name,
            "n_events": self.n_events,
            "n_manoeuvres": self.n_manoeuvres,
            "n_escalations": self.n_escalations,
            "n_missed_high_risk": self.n_missed,
            "missed_event_ids": self.missed_events[:50],
            "total_delta_v_m_s": self.total_delta_v_m_s,
            "mean_delta_v_m_s": self.mean_delta_v,
            "mean_burn_lead_days": self.mean_burn_lead_days,
            "median_burn_lead_days": self.median_burn_lead_days,
            "unnecessary_manoeuvres": self.unnecessary_manoeuvres,
        }


def precompute_forecasts(ensemble, spec, frame, labels, max_length=23, risk_grid=None):
    """Forecast every (event, message-prefix) pair, batched by prefix length.

    Replaying naively would call the model once per message per event -- about
    a hundred thousand forward passes. Grouping by prefix length turns that
    into twenty-three batched calls.
    """
    frame = frame.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    admissible = frame[frame["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    features_all = spec.transform(admissible)

    ids = admissible["event_id"].to_numpy()
    ttc = admissible["time_to_tca"].to_numpy(dtype=float)
    risk = admissible["risk"].to_numpy(dtype=float)

    unique_ids, first_index, counts = np.unique(ids, return_index=True, return_counts=True)
    keep = np.isin(unique_ids, labels.index.to_numpy())
    unique_ids, first_index, counts = unique_ids[keep], first_index[keep], counts[keep]

    n_features = features_all.shape[1]
    forecasts: dict[int, list[dict]] = {int(e): [] for e in unique_ids}

    max_prefix = int(counts.max())
    for prefix in range(1, max_prefix + 1):
        eligible = np.where(counts >= prefix)[0]
        if not len(eligible):
            continue

        sequences = np.zeros((len(eligible), max_length, n_features), dtype=np.float32)
        mask = np.zeros((len(eligible), max_length), dtype=np.float32)
        anchors = np.zeros(len(eligible), dtype=np.float32)
        meta = []

        for row, event_index in enumerate(eligible):
            start = int(first_index[event_index])
            rows = features_all[start : start + prefix][-max_length:]
            n = len(rows)
            sequences[row, max_length - n :] = rows
            mask[row, max_length - n :] = 1.0
            anchors[row] = risk[start + prefix - 1]
            meta.append(
                {
                    "event_id": int(unique_ids[event_index]),
                    "time_to_tca": float(ttc[start + prefix - 1]),
                    "risk": float(risk[start + prefix - 1]),
                }
            )

        prediction = ensemble.predict(
            sequences, mask, anchor=anchors, mc_dropout_samples=0, risk_grid=risk_grid
        )

        for row, entry in enumerate(meta):
            forecasts[entry["event_id"]].append(
                {
                    **entry,
                    "mean": float(prediction.mean[row]),
                    "std": float(prediction.std[row]),
                    "epistemic": float(prediction.epistemic_std[row]),
                    "belief": (
                        prediction.grid_belief[row]
                        if prediction.grid_belief is not None
                        else None
                    ),
                    "arrival_days": (
                        float(prediction.arrival_days[row])
                        if prediction.arrival_days is not None
                        else None
                    ),
                }
            )

    for steps in forecasts.values():
        steps.sort(key=lambda f: -f["time_to_tca"])
    return forecasts


def belief_from(step: dict, centres: np.ndarray) -> np.ndarray:
    """The forecaster's belief over the MDP risk grid.

    Uses the mixture projected onto the grid when available. The Gaussian
    fallback below is only for forecasts produced without a grid; it is kept
    deliberately narrow-eyed about its own inadequacy, because rebuilding a
    Gaussian from the pooled mean and standard deviation of a bimodal mixture
    inflates the expected collision probability by orders of magnitude.
    """
    belief = step.get("belief")
    if belief is not None:
        belief = np.asarray(belief, dtype=float)
        total = belief.sum()
        if total > 0:
            return belief / total

    mean, std = float(step["mean"]), max(float(step["std"]), 0.2)
    weights = np.exp(-0.5 * ((centres - mean) / std) ** 2)
    total = weights.sum()
    if total <= 0:
        fallback = np.zeros_like(centres)
        fallback[np.abs(centres - mean).argmin()] = 1.0
        return fallback
    return weights / total


def replay_fixed_threshold(
    forecasts, labels, profile, threshold_log_risk, nominal_displacement_km,
    danger_threshold, trace: bool = False,
) -> PolicyResult:
    """Burn as soon as a message reports risk above the threshold."""
    result = PolicyResult(name=f"fixed-threshold ({threshold_log_risk:.0f})")
    lead_time_days = profile.minimum_lead_time_hours / 24.0

    for event_id, steps in forecasts.items():
        result.n_events += 1
        final_risk = float(labels.loc[event_id])
        acted = False
        action, spent, decided_at = "none", 0.0, None

        for step in steps:
            if step["risk"] >= threshold_log_risk:
                burn_lead = max(step["time_to_tca"] - lead_time_days, 0.0)
                if burn_lead <= 0:
                    action = "infeasible"
                    decided_at = float(step["time_to_tca"])
                    break
                delta_v = required_delta_v_m_s(nominal_displacement_km, burn_lead)
                if delta_v > profile.remaining:
                    action = "infeasible"
                    decided_at = float(step["time_to_tca"])
                    break
                result.n_manoeuvres += 1
                result.total_delta_v_m_s += delta_v
                result.manoeuvre_delta_vs.append(delta_v)
                result.burn_lead_days.append(burn_lead)
                if final_risk < danger_threshold:
                    result.unnecessary_manoeuvres += 1
                acted = True
                action, spent, decided_at = "manoeuvre", delta_v, float(step["time_to_tca"])
                break

        missed = not acted and final_risk >= danger_threshold
        if missed:
            result.missed_events.append(int(event_id))
        if trace:
            result.record(
                event_id, action=action, delta_v=spent, final_risk=final_risk,
                danger_threshold=danger_threshold, missed=missed, time_to_tca=decided_at,
            )

    return result


def replay_kavach(
    forecasts, labels, profile, cost_model, transition, solution, nominal_displacement_km,
    danger_threshold, chance_tau=None, trace: bool = False,
) -> PolicyResult:
    """Burn only when waiting has stopped being worth it."""
    result = PolicyResult(name="kavach")
    centres = transition.grid.centres
    lead_time_days = profile.minimum_lead_time_hours / 24.0

    for event_id, steps in forecasts.items():
        result.n_events += 1
        final_risk = float(labels.loc[event_id])
        acted = False
        action, spent, decided_at = "none", 0.0, None

        for index, step in enumerate(steps):
            belief = belief_from(step, centres)

            # The two-day horizon is itself an information deadline. ESA
            # publishes no CDM inside two days of closest approach, so the last
            # admissible message is the last thing the operator will ever learn
            # about this event. Letting the policy answer "wait" there would be
            # deferring into a void: no further message is coming, and the
            # decision would simply never get made.
            #
            # Signalling that by declaring the next arrival infinitely far away
            # forces the engine down its commit branch, which is the correct
            # operational reading of the horizon rather than a special case
            # bolted onto the policy.
            is_final_message = index == len(steps) - 1
            arrival = float("inf") if is_final_message else step["arrival_days"]

            decision = analyse(
                belief,
                time_to_tca_days=step["time_to_tca"],
                solution=solution,
                transition=transition,
                profile=profile,
                cost_model=cost_model,
                next_cdm_days=arrival,
                nominal_displacement_km=nominal_displacement_km,
                chance_constraint_tau=chance_tau,
            )

            if decision.recommendation == "manoeuvre":
                burn_lead = max(step["time_to_tca"] - lead_time_days, 0.0)
                if burn_lead <= 0:
                    action = "infeasible"
                    decided_at = float(step["time_to_tca"])
                    break
                delta_v = required_delta_v_m_s(nominal_displacement_km, burn_lead)
                if delta_v > profile.remaining:
                    action = "infeasible"
                    decided_at = float(step["time_to_tca"])
                    break
                result.n_manoeuvres += 1
                result.total_delta_v_m_s += delta_v
                result.manoeuvre_delta_vs.append(delta_v)
                result.burn_lead_days.append(burn_lead)
                if final_risk < danger_threshold:
                    result.unnecessary_manoeuvres += 1
                acted = True
                action, spent, decided_at = "manoeuvre", delta_v, float(step["time_to_tca"])
                break

            if decision.recommendation == "escalate":
                # An escalated event reaches a human, so it is not missed.
                result.n_escalations += 1
                acted = True
                action, decided_at = "escalate", float(step["time_to_tca"])
                break

        missed = not acted and final_risk >= danger_threshold
        if missed:
            result.missed_events.append(int(event_id))
        if trace:
            result.record(
                event_id, action=action, delta_v=spent, final_risk=final_risk,
                danger_threshold=danger_threshold, missed=missed, time_to_tca=decided_at,
            )

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--model", default=str(ROOT / "data" / "models" / "forecaster.pt"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "replay.json"))
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument("--displacement-km", type=float, default=1.0)
    parser.add_argument(
        "--chance-tau",
        type=float,
        default=None,
        help=(
            "treat the risk threshold as a chance constraint: refuse to accept "
            "the risk when P(final risk >= threshold) exceeds this"
        ),
    )
    parser.add_argument(
        "--danger-threshold",
        type=float,
        default=DEFAULT_DANGER_THRESHOLD,
        help="log10 collision probability treated as the operator's action threshold",
    )
    parser.add_argument("--station-keeping-m-s-per-year", type=float, default=4.0)
    parser.add_argument(
        "--trace",
        default=None,
        help=(
            "also write a per-event trace here (e.g. artifacts/replay_trace.json). "
            "Inference only -- the same replay, recorded event by event so the "
            "interface can show the totals accumulating instead of asserting them."
        ),
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=["test", "val", "all"],
        help="which events to replay; 'test' is the held-out split",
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
        replay_frame, replay_labels = frame, labels
    else:
        replay_frame = splits[args.split].frame
        replay_labels = splits[args.split].labels

    print(f"Forecasting every message prefix across {len(replay_labels):,} events ...")
    forecasts = precompute_forecasts(
        ensemble, spec, replay_frame, replay_labels, risk_grid=transition.grid.centres
    )

    profile = SpacecraftProfile(
        norad_id=99999,
        name="Representative 3U cubesat",
        hard_body_radius_m=1.5,
        delta_v_budget_m_s=15.0,
        propulsion_type="chemical",
        risk_threshold=10.0**args.danger_threshold,
        mission_months_remaining=24.0,
        expected_events_per_year=2.0,
    )
    # Calibrated from the operator's declared threshold so the policy's
    # break-even and the safety definition are the same number.
    base_cost_model = CostModel.from_profile(profile)
    budget_state = budget.build_state(profile)
    cost_model = base_cost_model.with_shadow_price(
        budget.shadow_price(budget_state, base_cost_model)
    )
    solution = solve(transition, profile, cost_model)

    print("Replaying policies ...")
    fixed = replay_fixed_threshold(
        forecasts,
        replay_labels,
        profile,
        args.danger_threshold,
        args.displacement_km,
        args.danger_threshold,
        trace=bool(args.trace),
    )
    kavach = replay_kavach(
        forecasts,
        replay_labels,
        profile,
        cost_model,
        transition,
        solution,
        args.displacement_km,
        args.danger_threshold,
        args.chance_tau,
        trace=bool(args.trace),
    )

    n_true_high_risk = int((replay_labels >= args.danger_threshold).sum())

    print()
    print("=" * 78)
    print(f"HISTORICAL REPLAY — {len(replay_labels):,} events, {n_true_high_risk} genuinely high risk")
    print("=" * 78)
    for result in (fixed, kavach):
        print(f"\n  {result.name}")
        print(f"    manoeuvres recommended    {result.n_manoeuvres:>6,}")
        print(f"    of which unnecessary      {result.unnecessary_manoeuvres:>6,}")
        print(f"    escalations to a human    {result.n_escalations:>6,}")
        print(f"    total delta-v             {result.total_delta_v_m_s:>9.3f} m/s")
        print(f"    mean delta-v per burn     {result.mean_delta_v:>9.4f} m/s")
        print(
            f"    burn lead time            {result.mean_burn_lead_days:>9.2f} d mean, "
            f"{result.median_burn_lead_days:.2f} d median"
        )
        print(f"    MISSED high-risk events   {result.n_missed:>6,}   <-- hard constraint: 0")

    delta_v_saved = fixed.total_delta_v_m_s - kavach.total_delta_v_m_s
    manoeuvres_avoided = fixed.n_manoeuvres - kavach.n_manoeuvres
    months = budget.months_of_life_from_delta_v(
        delta_v_saved, profile, args.station_keeping_m_s_per_year
    )

    safety_held = kavach.n_missed <= fixed.n_missed

    print()
    print("=" * 78)
    print("THE HEADLINE, REPORTED AS MEASURED")
    print("=" * 78)
    print(f"  Over historical replay of {len(replay_labels):,} real ESA conjunction events:")
    print()

    # Safety first, because it is a constraint rather than a metric.
    if kavach.n_missed < fixed.n_missed:
        print(
            f"  SAFETY    KAVACH missed {kavach.n_missed} high-risk events against the "
            f"fixed-threshold policy's {fixed.n_missed}."
        )
        print(
            "            It catches events whose risk only climbs after the last message a"
        )
        print(
            "            threshold rule would have reacted to, because it acts on the"
        )
        print("            forecast rather than on the latest reported value.")
    elif kavach.n_missed == fixed.n_missed:
        print(f"  SAFETY    Matched: both policies missed {kavach.n_missed} high-risk events.")
    else:
        print(
            f"  SAFETY    WORSE: KAVACH missed {kavach.n_missed} against "
            f"{fixed.n_missed}. Not deployable as configured."
        )

    print()
    if manoeuvres_avoided > 0:
        pct = 100.0 * manoeuvres_avoided / max(fixed.n_manoeuvres, 1)
        print(
            f"  BURNS     {manoeuvres_avoided:,} fewer manoeuvres recommended "
            f"({pct:.1f}% reduction), and"
        )
        print(
            f"            {fixed.unnecessary_manoeuvres - kavach.unnecessary_manoeuvres:,} "
            "fewer of them spent on events that resolved harmlessly."
        )
    else:
        print(
            f"  BURNS     No reduction: {kavach.n_manoeuvres:,} against "
            f"{fixed.n_manoeuvres:,}."
        )

    print()
    if delta_v_saved > 0:
        print(
            f"  PROPELLANT {delta_v_saved:.3f} m/s saved, equivalent to {months:.1f} "
            "additional months of"
        )
        print(
            f"            mission life at {args.station_keeping_m_s_per_year:.0f} m/s "
            "per year of station-keeping."
        )
    else:
        print(
            f"  PROPELLANT KAVACH spent MORE delta-v, not less: "
            f"{kavach.total_delta_v_m_s:.3f} m/s against"
        )
        print(
            f"            {fixed.total_delta_v_m_s:.3f} m/s, a regression of "
            f"{abs(delta_v_saved):.3f} m/s."
        )
        print()
        print("            Waiting is priced in propellant: the same displacement costs")
        print("            more delta-v the later the burn happens, so KAVACH's burns average")
        print(
            f"            {kavach.mean_delta_v:.4f} m/s against the threshold rule's "
            f"{fixed.mean_delta_v:.4f} m/s"
        )
        print(
            f"            (committed at {kavach.median_burn_lead_days:.2f} d median lead "
            f"against {fixed.median_burn_lead_days:.2f} d)."
        )
        print()
        print("            At that cost ratio, breaking even on propellant requires avoiding")
        ratio = (
            kavach.mean_delta_v / fixed.mean_delta_v if fixed.mean_delta_v else float("inf")
        )
        if np.isfinite(ratio) and ratio > 0:
            print(
                f"            {100 * (1 - 1 / ratio):.0f}% of all burns; this run avoided "
                f"{max(manoeuvres_avoided, 0) / max(fixed.n_manoeuvres, 1) * 100:.0f}%."
            )
        print()
        print("            Whether that gap is fixable is a question about the data, not")
        print("            about tuning. Run scripts/information_ceiling.py: it measures how")
        print("            many wasted burns are even visible before the two-day blackout.")
    print("=" * 78)

    payload = {
        "split": args.split,
        "n_events": len(replay_labels),
        "n_true_high_risk": n_true_high_risk,
        "displacement_km": args.displacement_km,
        "danger_threshold_log10": args.danger_threshold,
        "chance_tau": args.chance_tau,
        "disruption_cost": base_cost_model.disruption_cost,
        "station_keeping_m_s_per_year": args.station_keeping_m_s_per_year,
        "policies": {"fixed_threshold": fixed.summary(), "kavach": kavach.summary()},
        "headline": {
            "safety_held": bool(safety_held),
            "manoeuvres_avoided": int(manoeuvres_avoided),
            "manoeuvre_reduction_pct": (
                100.0 * manoeuvres_avoided / fixed.n_manoeuvres
                if fixed.n_manoeuvres
                else 0.0
            ),
            "delta_v_saved_m_s": float(delta_v_saved),
            "additional_months_of_mission_life": float(months),
        },
        "elapsed_seconds": time.time() - started,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {out_path}  ({time.time() - started:.0f}s)")

    if args.trace:
        # One row per event, ordered by when the event's decision was taken so
        # the interface can stream them past on a timeline in the order they
        # were actually decided.
        rows = []
        for event_id in sorted(kavach.per_event):
            k = kavach.per_event[event_id]
            f = fixed.per_event.get(event_id, {})
            rows.append(
                {
                    "event_id": int(event_id),
                    "high_risk": k["high_risk"],
                    "kavach": {
                        "action": k["action"],
                        "delta_v_m_s": k["delta_v_m_s"],
                        "missed": k["missed"],
                        "decided_at_days": k["decided_at_days"],
                    },
                    "fixed": {
                        "action": f.get("action", "none"),
                        "delta_v_m_s": f.get("delta_v_m_s", 0.0),
                        "missed": f.get("missed", False),
                        "decided_at_days": f.get("decided_at_days"),
                    },
                }
            )

        # Recompute the headline totals from the rows themselves. If these ever
        # disagree with the aggregates above, the trace is not a record of the
        # run that produced them and the visualisation would be illustrating a
        # different experiment. Better to fail here than to ship two versions
        # of the same number.
        def totals(side: str) -> dict:
            return {
                "n_manoeuvres": sum(1 for r in rows if r[side]["action"] == "manoeuvre"),
                "total_delta_v_m_s": sum(r[side]["delta_v_m_s"] for r in rows),
                "n_missed_high_risk": sum(1 for r in rows if r[side]["missed"]),
            }

        recomputed = {"kavach": totals("kavach"), "fixed": totals("fixed")}
        for side, aggregate in (("kavach", kavach), ("fixed", fixed)):
            got = recomputed[side]
            if (
                got["n_manoeuvres"] != aggregate.n_manoeuvres
                or got["n_missed_high_risk"] != aggregate.n_missed
                or abs(got["total_delta_v_m_s"] - aggregate.total_delta_v_m_s) > 1e-9
            ):
                print(
                    f"\nFAIL: the {side} trace does not reproduce its own aggregates:\n"
                    f"  trace     {got}\n"
                    f"  aggregate n_manoeuvres={aggregate.n_manoeuvres} "
                    f"n_missed={aggregate.n_missed} "
                    f"delta_v={aggregate.total_delta_v_m_s}",
                    file=sys.stderr,
                )
                return 1

        trace_payload = {
            "split": args.split,
            "n_events": len(rows),
            "danger_threshold_log10": args.danger_threshold,
            "chance_tau": args.chance_tau,
            "source_replay": out_path.name,
            "totals": recomputed,
            "events": rows,
        }
        trace_path = Path(args.trace)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(json.dumps(trace_payload, default=float))
        size_mb = trace_path.stat().st_size / 1e6
        print(f"Wrote {trace_path}  ({len(rows):,} events, {size_mb:.1f} MB)")
        print("  trace totals reproduce the aggregates exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
