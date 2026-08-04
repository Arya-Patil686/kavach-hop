#!/usr/bin/env python
"""Objective O1 — reproduce the ESA Latest-Risk-Prediction baseline.

Per the plan of action, nothing else starts until this number exists. Running
this script performs the Day 1 deliverable end to end: exploratory analysis of
event structure and class imbalance, then the baseline score on a held-out
event-level split.

    python scripts/train_baseline.py

Writes ``artifacts/baseline.json`` and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.data.kelvins import (
    FORECAST_HORIZON_DAYS,
    HIGH_RISK_THRESHOLD,
    RISK_FLOOR,
    build_events,
    load_raw,
    split_events,
)
from kavach.ml.baseline import (
    constant_prediction,
    latest_risk_prediction,
    persistence_with_drift,
)
from kavach.ml.metrics import bootstrap_score_interval, esa_score


def describe_corpus(frame: pd.DataFrame, labels: pd.Series) -> dict:
    """The honesty slide, computed rather than asserted."""
    per_event = frame.groupby("event_id").size()
    admissible = frame[frame["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    admissible_per_event = admissible.groupby("event_id").size()

    stats = {
        "n_events": len(labels),
        "n_cdms": len(frame),
        "cdms_per_event_mean": float(per_event.mean()),
        "cdms_per_event_min": int(per_event.min()),
        "cdms_per_event_max": int(per_event.max()),
        "admissible_cdms_per_event_mean": float(admissible_per_event.mean()),
        "n_high_risk_1e-6": int((labels >= -6).sum()),
        "n_high_risk_1e-5": int((labels >= -5).sum()),
        "n_high_risk_1e-4": int((labels >= -4).sum()),
        "n_at_risk_floor": int((labels <= RISK_FLOOR + 1e-9).sum()),
        "high_risk_fraction": float((labels >= HIGH_RISK_THRESHOLD).mean()),
    }
    return stats


def repeated_split_scores(
    frame: pd.DataFrame,
    labels: pd.Series,
    methods: dict,
    n_repeats: int,
    base_seed: int,
) -> dict[str, dict[str, float]]:
    """Score every baseline over many independent event-level splits.

    Only about one event in a hundred is high risk, so a single held-out fold
    contains barely a dozen of them and its ESA score swings by a factor of
    four depending on which dozen it got. Quoting one split as *the* baseline
    would be quoting noise.

    This repeats the split under different seeds and reports the distribution,
    so the comparison KAVACH is measured against carries an honest error bar.
    """
    per_method: dict[str, list[float]] = {name: [] for name in methods}
    per_method_f2: dict[str, list[float]] = {name: [] for name in methods}

    for repeat in range(n_repeats):
        splits = split_events(frame, labels, seed=base_seed + repeat)
        held_out = splits["test"]
        for method_name, method in methods.items():
            predictions = method(held_out.frame).reindex(held_out.labels.index)
            breakdown = esa_score(held_out.labels.to_numpy(), predictions.to_numpy())
            if np.isfinite(breakdown.score):
                per_method[method_name].append(breakdown.score)
            per_method_f2[method_name].append(breakdown.f2)

    summary: dict[str, dict[str, float]] = {}
    for method_name, scores in per_method.items():
        arr = np.asarray(scores, dtype=float)
        f2_arr = np.asarray(per_method_f2[method_name], dtype=float)
        summary[method_name] = {
            "n_finite": int(arr.size),
            "n_repeats": n_repeats,
            "score_mean": float(arr.mean()) if arr.size else float("inf"),
            "score_std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "score_min": float(arr.min()) if arr.size else float("inf"),
            "score_max": float(arr.max()) if arr.size else float("inf"),
            "score_median": float(np.median(arr)) if arr.size else float("inf"),
            "f2_mean": float(f2_arr.mean()),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "baseline.json"))
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="number of independent event-level splits used to put an error bar on the baseline",
    )
    args = parser.parse_args()

    print("Loading the Kelvins corpus ...")
    raw = load_raw(args.data_dir, "train")
    frame, labels = build_events(raw)

    print()
    print("=" * 78)
    print("CORPUS STRUCTURE AND CLASS IMBALANCE")
    print("=" * 78)
    stats = describe_corpus(frame, labels)
    dropped = raw["event_id"].nunique() - stats["n_events"]
    print(f"  events with a usable label      {stats['n_events']:,}")
    print(f"  events dropped (no CDM inside {FORECAST_HORIZON_DAYS:.0f}d, or none outside)  {dropped:,}")
    print(f"  CDMs                            {stats['n_cdms']:,}")
    print(
        f"  CDMs per event                  mean {stats['cdms_per_event_mean']:.2f}, "
        f"min {stats['cdms_per_event_min']}, max {stats['cdms_per_event_max']}"
    )
    print(f"  admissible CDMs per event       mean {stats['admissible_cdms_per_event_mean']:.2f}")
    print()
    print("  THE IMBALANCE, STATED PLAINLY:")
    print(f"    final risk >= 1e-6   {stats['n_high_risk_1e-6']:>6,}  "
          f"({100 * stats['high_risk_fraction']:.2f}% of events)")
    print(f"    final risk >= 1e-5   {stats['n_high_risk_1e-5']:>6,}")
    print(f"    final risk >= 1e-4   {stats['n_high_risk_1e-4']:>6,}")
    print(f"    at the -30 floor     {stats['n_at_risk_floor']:>6,}")

    splits = split_events(frame, labels, seed=args.seed)
    print()
    print("=" * 78)
    print("EVENT-LEVEL SPLITS")
    print("=" * 78)
    for split in splits.values():
        print(f"  {split.describe()}")

    print()
    print("=" * 78)
    print("BASELINES")
    print("=" * 78)

    results: dict[str, dict] = {}
    methods = {
        "latest_risk_prediction": latest_risk_prediction,
        "persistence_with_drift": persistence_with_drift,
        "constant_floor": constant_prediction,
    }

    for split_name in ("val", "test"):
        split = splits[split_name]
        for method_name, method in methods.items():
            predictions = method(split.frame)
            aligned = predictions.reindex(split.labels.index)
            if aligned.isna().any():
                missing = int(aligned.isna().sum())
                raise RuntimeError(f"{method_name} produced no prediction for {missing} events")

            breakdown = esa_score(split.labels.to_numpy(), aligned.to_numpy())
            key = f"{split_name}/{method_name}"
            results[key] = {
                "score": breakdown.score,
                "mse_high_risk": breakdown.mse_high_risk,
                "f2": breakdown.f2,
                "precision": breakdown.precision,
                "recall": breakdown.recall,
                "n_true_high_risk": breakdown.n_true_high_risk,
                "n_predicted_high_risk": breakdown.n_predicted_high_risk,
                "n_true_positive": breakdown.n_true_positive,
                "n_events": breakdown.n_events,
            }
            print(f"  [{split_name:>4}] {method_name:<24} {breakdown}")
        print()

    print("=" * 78)
    print(f"WHY A SINGLE SPLIT CANNOT BE THE BENCHMARK ({args.repeats} random splits)")
    print("=" * 78)
    repeated = repeated_split_scores(frame, labels, methods, args.repeats, args.seed)
    for method_name, stats_r in repeated.items():
        if not np.isfinite(stats_r["score_mean"]):
            print(f"  {method_name:<24} score infinite on every split (never flags high risk)")
            continue
        print(
            f"  {method_name:<24} {stats_r['score_mean']:.4f} +/- {stats_r['score_std']:.4f}  "
            f"(median {stats_r['score_median']:.4f}, range "
            f"{stats_r['score_min']:.4f}-{stats_r['score_max']:.4f})"
        )
    print()
    print("  ESA's score is MSE over true high-risk events divided by F2. A single event")
    print("  whose risk leaps from the -30 floor to 1e-6 inside the final two days carries")
    print("  a squared error of ~590, which alone outweighs the rest of the tail. Whether")
    print("  that event lands in your fold moves the score by two orders of magnitude.")

    # Pooled evaluation over every labelled event. The baselines require no
    # fitting, so there is no leakage in scoring them on the whole corpus, and
    # pooling puts all 93 high-risk events into one estimate instead of 14.
    print()
    print("=" * 78)
    print("POOLED EVALUATION OVER ALL LABELLED EVENTS (the protocol we report)")
    print("=" * 78)
    pooled: dict[str, dict] = {}
    for method_name, method in methods.items():
        predictions = method(frame).reindex(labels.index)
        breakdown = esa_score(labels.to_numpy(), predictions.to_numpy())
        interval = bootstrap_score_interval(
            labels.to_numpy(), predictions.to_numpy(), seed=args.seed
        )
        pooled[method_name] = {
            "score": breakdown.score,
            "mse_high_risk": breakdown.mse_high_risk,
            "f2": breakdown.f2,
            "precision": breakdown.precision,
            "recall": breakdown.recall,
            "n_true_high_risk": breakdown.n_true_high_risk,
            "n_events": breakdown.n_events,
            "bootstrap": interval,
        }
        if np.isfinite(breakdown.score):
            print(f"  {method_name:<24} {breakdown}")
            print(
                f"  {'':<24} 95% CI [{interval['lo']:.3f}, {interval['hi']:.3f}] "
                f"(bootstrap median {interval['median']:.3f})"
            )
        else:
            print(f"  {method_name:<24} score infinite (never flags a high-risk event)")

    headline = pooled["latest_risk_prediction"]["score"]
    ci = pooled["latest_risk_prediction"]["bootstrap"]
    print()
    print("=" * 78)
    print(f"O1 COMPLETE. Latest-Risk-Prediction, pooled over all {len(labels):,} labelled")
    print(f"             events ({pooled['latest_risk_prediction']['n_true_high_risk']} of them high risk):")
    print(f"                 ESA score {headline:.4f}   95% CI [{ci['lo']:.3f}, {ci['hi']:.3f}]")
    print()
    print("  KAVACH is evaluated under exactly this protocol, and the comparison is")
    print("  reported whether it flatters us or not.")
    print("=" * 78)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus": stats,
        "splits": {
            name: {"n_events": len(s), "n_high_risk": s.n_high_risk} for name, s in splits.items()
        },
        "seed": args.seed,
        "results": results,
        "repeated_splits": repeated,
        "pooled": pooled,
        "headline_baseline_score": headline,
        "headline_baseline_ci": ci,
        "note": (
            "Scored on an event-level split of the labelled training corpus. "
            "ESA's official test_data.csv is truncated at two days to closest "
            "approach and carries no final-CDM risk, so it cannot be scored offline."
        ),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
