#!/usr/bin/env python
"""Train the interpretable comparator: LightGBM with SHAP attribution.

This exists to answer a question an informed judge will ask: *did you check
that the neural model was necessary?* Gradient boosting is the method that
ought to win on 8,892 events of tabular data, and if it does, that is a finding
we report rather than bury.

It also supplies the feature attributions that Layer E's rationale cards are
built from, because exact TreeSHAP over a tree ensemble is cheap and honest in
a way that post-hoc explanations of a recurrent network are not.

    python scripts/train_comparator.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.data.features import add_derived_features
from kavach.data.kelvins import build_events, load_raw, split_events
from kavach.ml.baseline import latest_risk_prediction
from kavach.ml.comparator import ComparatorModel, flatten_events
from kavach.ml.metrics import bootstrap_score_interval, esa_score

HIGH_RISK = -6.0


def apply_submission_rule(raw: np.ndarray, offset: float) -> np.ndarray:
    """Map raw comparator output to an ESA submission value.

    The same mapping the neural model gets, for the same reason. ESA scores
    the MSE term over events whose *true* risk is high, flagged or not, so a
    true high-risk event submitted at the ``-30`` floor contributes a squared
    error of several hundred and swamps the metric. Since that term is only
    ever evaluated at truths at or above the threshold, the error-minimising
    value for an unflagged event is the threshold itself.

    Without this the comparison would not be measuring architectures, it would
    be measuring which model happened to receive the correct decision rule.
    """
    shifted = raw + offset
    return np.where(shifted >= HIGH_RISK, shifted, HIGH_RISK - 1e-6)


def tune_direct_threshold(truth: np.ndarray, predictions: np.ndarray) -> tuple[float, float]:
    """Pick the offset at which the comparator declares an event high risk.

    The tree model emits a point estimate rather than a density, so it has no
    ``P(risk >= threshold)`` to threshold. The equivalent free parameter is the
    value at which we call it high risk, tuned on validation exactly as the
    neural model's ``tau`` is.
    """
    best_offset, best_score = 0.0, np.inf
    for offset in np.linspace(-8.0, 8.0, 321):
        breakdown = esa_score(truth, apply_submission_rule(predictions, offset))
        if np.isfinite(breakdown.score) and breakdown.score < best_score:
            best_score, best_offset = breakdown.score, float(offset)
    return best_offset, best_score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "comparator.json"))
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args()

    print("Loading and flattening the corpus ...")
    raw = load_raw(args.data_dir, "train")
    frame, labels = build_events(raw)
    frame = add_derived_features(frame)
    splits = split_events(frame, labels, seed=args.seed)

    features = {name: flatten_events(split.frame) for name, split in splits.items()}
    targets = {
        name: splits[name].labels.reindex(features[name].index).to_numpy(dtype=float)
        for name in splits
    }
    # The baseline's own prediction, per event: the most recent admissible risk.
    anchors = {
        name: features[name]["risk_last"].to_numpy(dtype=float) for name in splits
    }
    print(f"  {features['train'].shape[1]} flattened features per event")

    # Train on the *residual* from the baseline, exactly as the neural model is
    # anchored. Comparing an anchored network against an unanchored tree would
    # not be measuring the architectures, it would be measuring which one was
    # handed the baseline for free.
    residuals = {name: targets[name] - anchors[name] for name in splits}

    print("Training LightGBM on the residual from the baseline ...")
    model = ComparatorModel.train(
        features["train"],
        residuals["train"],
        features["val"],
        residuals["val"],
        seed=args.seed,
        train_weight_labels=targets["train"],
        val_weight_labels=targets["val"],
    )
    print(f"  {model.booster.num_trees()} trees")

    offset, val_score = tune_direct_threshold(
        targets["val"], model.predict(features["val"]) + anchors["val"]
    )
    print(f"  high-risk offset tuned on validation: {offset:+.2f} (val score {val_score:.4f})")

    report = {}
    print()
    print("=" * 78)
    print("COMPARATOR vs BASELINE")
    print("=" * 78)
    for name in ("val", "test"):
        truth = targets[name]
        predictions = apply_submission_rule(
            model.predict(features[name]) + anchors[name], offset
        )
        breakdown = esa_score(truth, predictions)
        interval = bootstrap_score_interval(truth, predictions, seed=args.seed)

        baseline = (
            latest_risk_prediction(splits[name].frame)
            .reindex(features[name].index)
            .to_numpy(dtype=float)
        )
        baseline_breakdown = esa_score(truth, baseline)

        print(f"\n  [{name}]")
        print(f"    comparator {breakdown}")
        print(f"               95% CI [{interval['lo']:.3f}, {interval['hi']:.3f}]")
        print(f"    baseline   {baseline_breakdown}")

        report[name] = {
            "comparator": {
                "score": breakdown.score,
                "mse_high_risk": breakdown.mse_high_risk,
                "f2": breakdown.f2,
                "precision": breakdown.precision,
                "recall": breakdown.recall,
                "bootstrap": interval,
            },
            "baseline": {
                "score": baseline_breakdown.score,
                "mse_high_risk": baseline_breakdown.mse_high_risk,
                "f2": baseline_breakdown.f2,
            },
        }

    print()
    print("=" * 78)
    print("WHAT THE MODEL IS ACTUALLY USING (mean |SHAP|)")
    print("=" * 78)
    importance = model.global_importance(features["test"], k=15)
    for rank, (feature, value) in enumerate(importance, start=1):
        print(f"  {rank:>2}. {feature:<36} {value:.4f}")
    report["global_importance"] = [
        {"feature": f, "mean_abs_shap": v} for f, v in importance
    ]
    report["high_risk_offset"] = offset

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
