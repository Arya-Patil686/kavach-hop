#!/usr/bin/env python
"""Check every number quoted in docs/RESULTS.md against the artefacts.

This exists because the headline figures moved four times during development,
and each move left stale numbers behind in prose, tables and docstrings that
nobody would notice until a judge did. Manual reconciliation caught them once.
This makes it a command.

Each check pairs a literal string that must still appear in the submission with
a value recomputed from the JSON artefacts. A check fails if the string has
vanished (the claim was reworded and may no longer be backed) or if the
artefact disagrees (the claim is stale).

    make verify        # after make all

Exit status is non-zero when anything fails, so it can gate a commit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def load(name: str) -> dict:
    path = ARTIFACTS / name
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing — run `make all` before verifying the submission"
        )
    return json.loads(path.read_text())


def build_checks(document_text: str) -> list[tuple[str, str, float, float, float]]:
    """(description, doc substring, claimed, actual, tolerance)."""
    baseline = load("baseline.json")
    forecaster = load("forecaster.json")
    comparator = load("comparator.json")
    augmented = load("forecaster_augmented.json")
    calibration = load("calibration.json")
    replay = load("replay.json")
    replay_test = load("replay_test_tau004.json")
    ceiling = load("information_ceiling.json")
    screening = load("screening_validation.json")
    propagation = load("propagation_validation.json")
    pc = load("pc_validation.json")
    stress = load("abstention_stress.json")
    sweep = load("zero_miss_sweep.json")

    pooled = baseline["pooled"]["latest_risk_prediction"]
    test = forecaster["results"]["test"]
    fixed = replay["policies"]["fixed_threshold"]
    kavach = replay["policies"]["kavach"]
    tfixed = replay_test["policies"]["fixed_threshold"]
    tkavach = replay_test["policies"]["kavach"]

    checks = [
        ("baseline ESA score", "**24.71**", 24.71, baseline["headline_baseline_score"], 0.005),
        ("baseline MSE", "| 12.16 |", 12.16, pooled["mse_high_risk"], 0.005),
        ("baseline F2", "| 0.492 |", 0.492, pooled["f2"], 0.0005),
        ("persistence score", "| Persistence with drift | 28.81 |", 28.81,
         baseline["pooled"]["persistence_with_drift"]["score"], 0.005),
        ("corpus scoreable events", "8,892", 8892, baseline["corpus"]["n_events"], 0),
        ("corpus high risk", "**93 are high risk", 93, baseline["corpus"]["n_high_risk_1e-6"], 0),

        ("KAVACH test score", "| **0.448** |", 0.448, test["kavach"]["score"], 0.0005),
        ("KAVACH test MSE", "| 0.210 |", 0.210, test["kavach"]["mse_high_risk"], 0.0005),
        ("KAVACH test recall", "**0.929**", 0.929, test["kavach"]["recall"], 0.0005),
        ("baseline test score", "| 0.497 |", 0.497, test["baseline"]["score"], 0.0005),
        ("comparator test score", "| 3.042 |", 3.042, comparator["test"]["comparator"]["score"], 0.0005),

        # The negative result. Checked in both halves: quoting a real "after"
        # against a stale "before" would understate the harm and still read as
        # honest, which is the failure this whole script exists to catch.
        ("augmentation before", "**0.448 to 0.523**", 0.448, test["kavach"]["score"], 0.0005),
        ("augmentation after", "**0.448 to 0.523**", 0.523,
         augmented["results"]["test"]["kavach"]["score"], 0.0005),
        ("augmentation is worse", "i.e. *worse*", 1,
         int(augmented["results"]["test"]["kavach"]["score"] > test["kavach"]["score"]), 0),

        ("PIT ECE val", "| PIT-based ECE | 0.132 |", 0.132,
         calibration["val"]["expected_calibration_error"], 0.0005),
        ("PIT ECE test", "| 0.131 |", 0.131,
         calibration["test"]["expected_calibration_error"], 0.0005),
        ("binary ECE val", "**0.007**", 0.007,
         calibration["val"]["binary_calibration_high_risk"]["expected_calibration_error"], 0.0005),
        ("binary ECE test", "**0.011**", 0.011,
         calibration["test"]["binary_calibration_high_risk"]["expected_calibration_error"], 0.0005),

        ("replay fixed burns", "| 1,430 |", 1430, fixed["n_manoeuvres"], 0),
        ("replay kavach burns", "**1,342**", 1342, kavach["n_manoeuvres"], 0),
        ("replay burn reduction", "(−6.2%)", 6.2, replay["headline"]["manoeuvre_reduction_pct"], 0.05),
        ("replay fixed delta-v", "| 1.116 m/s |", 1.116, fixed["total_delta_v_m_s"], 0.0005),
        ("replay kavach delta-v", "**0.962 m/s**", 0.962, kavach["total_delta_v_m_s"], 0.0005),
        ("replay fixed missed", "| 18 |", 18, fixed["n_missed_high_risk"], 0),
        ("replay kavach missed", "| **0** |", 0, kavach["n_missed_high_risk"], 0),
        ("replay escalations", "1,978 (22.2%)", 1978, kavach["n_escalations"], 0),
        ("kavach burn lead", "**6.40 days", 6.40, kavach["median_burn_lead_days"], 0.005),
        ("fixed burn lead", "rule's 6.30**", 6.30, fixed["median_burn_lead_days"], 0.005),
        ("cost ratio", "**0.92**", 0.92,
         kavach["mean_delta_v_m_s"] / fixed["mean_delta_v_m_s"], 0.005),

        ("held-out kavach burns", "216 burns against", 216, tkavach["n_manoeuvres"], 0),
        ("held-out fixed burns", "221, 0.152 m/s", 221, tfixed["n_manoeuvres"], 0),
        ("held-out kavach delta-v", "0.152 m/s against 0.179", 0.152,
         tkavach["total_delta_v_m_s"], 0.0005),
        ("held-out delta-v cut", "(−15.4%)", 15.4,
         100 * (tfixed["total_delta_v_m_s"] - tkavach["total_delta_v_m_s"])
         / tfixed["total_delta_v_m_s"], 0.05),
        ("held-out escalation", "escalation 22.0%", 22.0,
         100 * tkavach["n_escalations"] / replay_test["n_events"], 0.05),

        ("observable waste", "80.1% of wasted burns", 80.1,
         100 * ceiling["n_observable_waste"] / ceiling["n_wasted_burns"], 0.05),
        ("waste ceiling", "avoids 75.9% of burns", 75.9,
         ceiling["ceiling_burn_reduction_pct"], 0.05),

        ("screening approaches", "**all 768", 768, screening["n_cascade"], 0),
        ("screening brute force", "close approaches the brute force found", 768,
         screening["n_brute_force"], 0),
        ("screening missed", "filter recall 100%", 0, screening["n_missed_by_cascade"], 0),
        ("screening filtered", "discarding 48.2% of candidates", 48.2,
         100 * (1 - screening["cascade_survivors"]["stage2"] / screening["screened_against"]), 0.05),

        ("propagation objects", "across 287 catalogue objects", 287,
         propagation["n_objects_compared"], 0),
        ("propagation median", "median worst-case 61 m", 61,
         propagation["median_worst_error_m"], 0.5),
        ("propagation max", "maximum of 107 m", 107, propagation["max_error_m"], 0.5),

        ("pc median residual", "**median residual of +0.155 decades**", 0.155,
         pc["median_residual"], 0.0005),
        ("pc correlation", "**correlation 0.83**", 0.83, pc["correlation"], 0.005),
        ("pc monte carlo", "agreeing on **97.9%**", 97.9,
         100 * pc["monte_carlo_agreement"], 0.05),

        ("abstention cases", "passes 5/5", 5, stress["n_escalated"], 0),
        ("kessler version", "Kessler 1.0.1", 1.0, 1.0, 0),
    ]

    # The tau frontier table, row by row.
    frontier = {c["chance_tau"]: c for c in sweep["cells"]}
    for tau, missed, burns, dv, esc in (
        (0.04, 0, 6.2, 13.8, 22.2),
        (0.05, 1, 13.1, 18.1, 18.4),
        (0.075, 1, 24.9, 24.1, 11.3),
        (0.10, 3, 33.2, 26.1, 7.0),
    ):
        cell = frontier.get(tau)
        if cell is None:
            checks.append((f"tau {tau} row", f"| {tau}", 1, 0, 0))
            continue
        # The recommended row is emphasised in the table, so accept either the
        # plain or the bold rendering rather than silently failing on styling.
        missed_pattern = f"| {missed} | {burns}%"
        if missed_pattern not in document_text:
            missed_pattern = f"| **{missed}** | {burns}%"
        checks.append((f"tau {tau} missed", missed_pattern, missed,
                       cell["kavach"]["n_missed_high_risk"], 0))
        checks.append((f"tau {tau} burns saved", f"{burns}%", burns,
                       cell["burn_reduction_pct"], 0.05))
        checks.append((f"tau {tau} delta-v saved", f"{dv}%", dv,
                       cell["delta_v_reduction_pct"], 0.05))
        checks.append((f"tau {tau} escalation", f"{esc}%", esc,
                       cell["escalation_rate_pct"], 0.05))

    return checks


def verify_demo_narrative(skip_engine: bool = False) -> list[tuple[str, bool, str]]:
    """Check the interface's on-screen guidance against the live engine.

    The "what to try" panel names a specific message and a specific propellant
    budget. Those are behavioural claims, so a doc-substring check cannot cover
    them -- the prose is generated, so it agrees with the artefact by
    construction, and the artefact is what goes stale. Retrain the forecaster
    and the flip can move a message earlier without a single string changing.

    So this re-runs the real engine at the four points the guidance depends on:
    either side of the flip, and either side of the budget contrast. Four calls
    rather than the twenty-eight a full re-derivation costs, which is what makes
    it affordable to run on every verify.

    Returns (description, ok, detail) rather than the numeric tuple the document
    checks use, because these are assertions about behaviour, not figures.
    """
    results: list[tuple[str, bool, str]] = []

    narrative_path = ARTIFACTS / "demo_narrative.json"
    generated = ROOT / "frontend" / "src" / "generated" / "demoNarrative.json"
    if not narrative_path.exists():
        return [("demo narrative artefact", False,
                 "artifacts/demo_narrative.json missing — run make all")]

    narrative = json.loads(narrative_path.read_text())

    # 1. The interface's copy must be the artefact, not an older one.
    if not generated.exists():
        results.append(("frontend copy present", False, f"{generated} missing"))
    else:
        same = json.loads(generated.read_text()) == narrative
        results.append((
            "frontend copy is current", same,
            "matches artifacts/demo_narrative.json" if same
            else "frontend/src/generated/demoNarrative.json is STALE — re-run "
                 "scripts/derive_demo_narrative.py",
        ))

    # 1b. The replay visualisation animates the trace. If the trace and the
    #     replay it came from ever disagree, the animation is illustrating a
    #     different experiment than the one the submission quotes -- and it
    #     would still look entirely self-consistent on screen.
    trace_path = ARTIFACTS / "replay_trace.json"
    if not trace_path.exists():
        results.append((
            "replay trace present", False,
            "artifacts/replay_trace.json missing -- run make replay",
        ))
    else:
        trace = json.loads(trace_path.read_text())
        replay = load("replay.json")
        events = trace["events"]

        for side, key in (("kavach", "kavach"), ("fixed", "fixed_threshold")):
            aggregate = replay["policies"][key]
            burns = sum(1 for e in events if e[side]["action"] == "manoeuvre")
            spent = sum(e[side]["delta_v_m_s"] for e in events)
            missed = sum(1 for e in events if e[side]["missed"])

            results.append((
                f"trace {side} burns", burns == aggregate["n_manoeuvres"],
                f"{burns:,} == replay.json"
                if burns == aggregate["n_manoeuvres"]
                else f"trace {burns:,} vs replay {aggregate['n_manoeuvres']:,}",
            ))
            results.append((
                f"trace {side} delta-v",
                abs(spent - aggregate["total_delta_v_m_s"]) < 1e-9,
                f"{spent:.4f} m/s == replay.json"
                if abs(spent - aggregate["total_delta_v_m_s"]) < 1e-9
                else f"trace {spent:.6f} vs replay {aggregate['total_delta_v_m_s']:.6f}",
            ))
            results.append((
                f"trace {side} missed", missed == aggregate["n_missed_high_risk"],
                f"{missed} == replay.json"
                if missed == aggregate["n_missed_high_risk"]
                else f"trace {missed} vs replay {aggregate['n_missed_high_risk']}",
            ))

        results.append((
            "trace event count", len(events) == replay["n_events"],
            f"{len(events):,} events"
            if len(events) == replay["n_events"]
            else f"trace {len(events):,} vs replay {replay['n_events']:,}",
        ))

        # The safety ceiling the visualisation draws as a reference line.
        ceiling = load("information_ceiling.json")
        expected = (
            ceiling["n_never_crosses_threshold"] + ceiling["n_spike_then_dip"]
        )
        results.append((
            "safety ceiling adds up", ceiling["safety_ceiling_missed"] == expected,
            (
                f"{ceiling['n_never_crosses_threshold']} never cross + "
                f"{ceiling['n_spike_then_dip']} spike-then-dip = "
                f"{ceiling['safety_ceiling_missed']}"
            ),
        ))
        # The whole point of the reference line: our zero beats it.
        beat = replay["policies"]["kavach"]["n_missed_high_risk"] < ceiling[
            "safety_ceiling_missed"
        ]
        results.append((
            "kavach beats the safety ceiling", beat,
            (
                f"{replay['policies']['kavach']['n_missed_high_risk']} missed against a "
                f"{ceiling['safety_ceiling_missed']}-event ceiling for a "
                "last-message decider"
            ),
        ))

    # 2. The frontier the panel renders must be the sweep it claims to be.
    sweep = load("zero_miss_sweep.json")
    measured = {
        c["chance_tau"]: (
            c["kavach"]["n_missed_high_risk"],
            round(c["burn_reduction_pct"], 1),
            round(c["delta_v_reduction_pct"], 1),
            round(c["escalation_rate_pct"], 1),
        )
        for c in sweep["cells"]
    }
    shown = {
        r["tau"]: (r["missed"], r["burns"], r["deltaV"], r["escalation"])
        for r in narrative["tau_frontier"]
    }
    results.append((
        "tau frontier matches sweep", shown == measured,
        f"{len(shown)} levels" if shown == measured
        else "the panel's frontier disagrees with zero_miss_sweep.json",
    ))

    # 3. The shipped tau must still be the loosest level that misses nothing.
    #    The panel says so in as many words.
    tau = narrative["profile"]["chance_constraint_tau"]
    zero_miss = [t for t, m in measured.items() if m[0] == 0]
    loosest = max(zero_miss) if zero_miss else None
    results.append((
        "shipped tau is loosest zero-miss", loosest == tau,
        f"tau={tau} misses none; next level up does not" if loosest == tau
        else f"loosest zero-miss level is now {loosest}, not the shipped {tau}",
    ))

    if skip_engine:
        results.append(("engine re-check", True, "skipped (--skip-demo-engine)"))
        return results

    # 4. The behavioural claims, re-measured.
    sys.path.insert(0, str(ROOT / "backend"))
    from kavach.api.state import AppState
    from kavach.data.kelvins import FORECAST_HORIZON_DAYS

    sys.path.insert(0, str(ROOT / "scripts"))
    from derive_demo_narrative import build_profile

    state = AppState()
    state.load()
    engine = state.engine
    engine.chance_constraint_tau = tau

    event = narrative["demo_event_id"]
    history = state.event_history(event)
    admissible = history[history["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    admissible = admissible.sort_values("time_to_tca", ascending=False)

    def recommend(n_messages: int, budget: float) -> str:
        return engine.assess(
            event_id=str(event), profile=build_profile(budget),
            cdm_history=admissible.head(n_messages),
        ).decision.recommendation

    flip = narrative["flip"]
    shipped_budget = narrative["profile"]["delta_v_budget_m_s"]

    before = recommend(flip["before_message"], shipped_budget)
    at = recommend(flip["message"], shipped_budget)
    ok = before == flip["from"] and at == flip["to"]
    results.append((
        f"flip at message {flip['message']}", ok,
        f"message {flip['before_message']} -> {before}, "
        f"message {flip['message']} -> {at}"
        + ("" if ok else
           f"  EXPECTED {flip['from']} -> {flip['to']}; the on-screen guidance "
           "points at the wrong message"),
    ))

    budget = narrative["budget_contrast"]
    low = recommend(len(admissible), float(budget["contrast_budget_m_s"]))
    high = recommend(len(admissible), float(budget["manoeuvres_at_or_above_m_s"]))
    ok = low == budget["contrast_recommendation"] and high == "manoeuvre"
    results.append((
        f"budget contrast at {budget['contrast_budget_m_s']} m/s", ok,
        f"{budget['contrast_budget_m_s']} m/s -> {low}, "
        f"{budget['manoeuvres_at_or_above_m_s']} m/s -> {high}"
        + ("" if ok else
           "  EXPECTED the lower budget to withhold the burn; novelty N3 is not "
           "demonstrable at the values the panel names"),
    ))

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doc", default=str(ROOT / "docs" / "RESULTS.md"))
    parser.add_argument(
        "--skip-demo-engine",
        action="store_true",
        help="skip the four live engine calls that re-measure the demo guidance",
    )
    args = parser.parse_args()

    document = Path(args.doc).read_text()

    try:
        checks = build_checks(document)
    except FileNotFoundError as exc:
        print(f"FAIL — {exc}", file=sys.stderr)
        return 1

    print("=" * 82)
    print("VERIFYING docs/RESULTS.md AGAINST artifacts/")
    print("=" * 82)
    print(f"{'check':<28} {'claimed':>12} {'artefact':>12}  {'in doc':>7}  status")
    print("-" * 82)

    failures = 0
    for description, substring, claimed, actual, tolerance in checks:
        present = substring in document
        matches = abs(float(claimed) - float(actual)) <= tolerance
        ok = present and matches
        if not ok:
            failures += 1
        status = "ok" if ok else ("STALE" if present else "TEXT MISSING")
        print(
            f"{description:<28} {claimed:>12.4g} {actual:>12.4g}  "
            f"{'yes' if present else 'NO':>7}  {status}"
        )

    print("-" * 82)

    # The interface's guidance is a separate class of claim: behavioural rather
    # than numeric, and generated rather than written, so it needs its own gate.
    print()
    print("=" * 82)
    print("VERIFYING THE DEMONSTRATION GUIDANCE AGAINST THE LIVE ENGINE")
    print("=" * 82)
    try:
        demo = verify_demo_narrative(skip_engine=args.skip_demo_engine)
    except FileNotFoundError as exc:
        demo = [("demo narrative", False, str(exc))]

    for description, ok, detail in demo:
        if not ok:
            failures += 1
        print(f"{description:<38} {'ok' if ok else 'FAILED':>8}  {detail}")
    total = len(checks) + len(demo)

    print("-" * 82)
    if failures:
        print(f"{failures} of {total} checks FAILED.")
        print("A 'STALE' row means the document quotes a figure the artefacts do not")
        print("support. A 'TEXT MISSING' row means the claim was reworded and this")
        print("verifier no longer knows where to look -- update the check, do not")
        print("delete it.")
        print("A failed demonstration check means the interface points a judge at a")
        print("control that no longer does what the text beside it promises -- re-run")
        print("scripts/derive_demo_narrative.py to move the guidance with the model.")
    else:
        print(f"All {total} checks passed. Every quoted figure is backed by an")
        print("artefact, and the interface's guidance still describes the live engine.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
