#!/usr/bin/env python
"""Objective O2 — train the distributional risk forecaster (novelty N1).

Trains a deep ensemble of GRU mixture-density networks on the Kelvins corpus
and evaluates it against the Latest-Risk-Prediction baseline established by
``scripts/train_baseline.py``, under exactly the same protocol.

    python scripts/train_forecaster.py --members 5 --epochs 40

Writes the trained ensemble to ``data/models/`` and a metrics report to
``artifacts/forecaster.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.data.features import (
    FeatureSpec,
    add_derived_features,
    build_sequences,
)
from kavach.data.kelvins import (
    HIGH_RISK_THRESHOLD,
    build_events,
    load_raw,
    split_events,
)
from kavach.ml.baseline import latest_risk_prediction
from kavach.ml.ensemble import ForecasterEnsemble
from kavach.ml.forecaster import (
    ForecasterConfig,
    RiskForecaster,
    arrival_nll,
    mixture_nll,
)
from kavach.ml.metrics import (
    bootstrap_score_interval,
    esa_score,
    expected_calibration_error,
    reliability_curve,
)
from kavach.ml.submission import (
    pooled_point_estimates,
    tune_threshold,
)


def importance_weights(targets: np.ndarray, high_risk_multiplier: float) -> np.ndarray:
    """Weight high-risk events an order of magnitude more heavily.

    A missed collision is catastrophic; an unnecessary manoeuvre is merely
    expensive. The loss is told so explicitly rather than being left to infer
    it from a corpus in which 99% of events are harmless.
    """
    weights = np.ones_like(targets, dtype=np.float32)
    weights[targets >= HIGH_RISK_THRESHOLD] = high_risk_multiplier
    return weights


def train_member(
    seed: int,
    config: ForecasterConfig,
    train_data,
    val_data,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    high_risk_multiplier: float,
    arrival_weight: float,
    verbose: bool = True,
) -> RiskForecaster:
    """Train one ensemble member."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = RiskForecaster(config)
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    sequences = torch.as_tensor(train_data.sequences)
    mask = torch.as_tensor(train_data.mask)
    targets = torch.as_tensor(train_data.targets)
    weights = torch.as_tensor(importance_weights(train_data.targets, high_risk_multiplier))
    anchors = torch.as_tensor(train_data.last_risk)
    arrival_target = torch.as_tensor(np.nan_to_num(train_data.time_to_next, nan=0.0))
    arrival_valid = torch.as_tensor(np.isfinite(train_data.time_to_next))

    val_sequences = torch.as_tensor(val_data.sequences)
    val_mask = torch.as_tensor(val_data.mask)
    val_targets = torch.as_tensor(val_data.targets)
    val_anchors = torch.as_tensor(val_data.last_risk)
    val_weights = torch.as_tensor(
        importance_weights(val_data.targets, high_risk_multiplier)
    )

    n = len(train_data)
    best_val = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    patience, bad_epochs = 8, 0

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n)
        total = 0.0

        for start in range(0, n, batch_size):
            index = order[start : start + batch_size]
            optimiser.zero_grad()

            distribution, arrival = model(sequences[index], mask[index], anchors[index])
            loss = mixture_nll(distribution, targets[index], weights[index])
            loss = loss + arrival_weight * arrival_nll(
                arrival, arrival_target[index], arrival_valid[index]
            )

            loss.backward()
            # The mixture likelihood can produce very large gradients when a
            # component briefly collapses; clipping keeps a single bad batch
            # from destroying an otherwise healthy run.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total += float(loss.detach()) * len(index)

        scheduler.step()

        model.eval()
        with torch.no_grad():
            distribution, _ = model(val_sequences, val_mask, val_anchors)
            val_loss = float(mixture_nll(distribution, val_targets, val_weights))

        if val_loss < best_val - 1e-4:
            best_val, bad_epochs = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1

        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(
                f"    epoch {epoch:>3}  train {total / n:>8.4f}  val {val_loss:>8.4f}"
                f"{'  *' if bad_epochs == 0 else ''}"
            )

        if bad_epochs >= patience:
            if verbose:
                print(f"    early stop at epoch {epoch} (val has not improved in {patience})")
            break

    model.load_state_dict(best_state)
    model.eval()
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--model-dir", default=str(ROOT / "data" / "models"))
    parser.add_argument("--out", default=str(ROOT / "artifacts" / "forecaster.json"))
    parser.add_argument("--members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--n-mixture", type=int, default=5)
    parser.add_argument("--high-risk-multiplier", type=float, default=10.0)
    parser.add_argument("--arrival-weight", type=float, default=0.2)
    parser.add_argument("--mc-dropout-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument(
        "--augment",
        default=None,
        help=(
            "path to a synthetic high-risk corpus (dataset D4) to add to the "
            "TRAINING split only; see scripts/generate_synthetic.py"
        ),
    )
    args = parser.parse_args()

    started = time.time()
    print("Loading and featurising the Kelvins corpus ...")
    raw = load_raw(args.data_dir, "train")
    frame, labels = build_events(raw)
    frame = add_derived_features(frame)

    splits = split_events(frame, labels, seed=args.seed)
    for split in splits.values():
        print(f"  {split.describe()}")

    # Fit the transformation on training events only. Fitting on the whole
    # corpus would leak validation-set statistics into the scaler.
    train_admissible = splits["train"].frame
    spec = FeatureSpec.fit(train_admissible)
    print(f"  {spec.n_features} features "
          f"({len(spec.columns)} numeric + {len(spec.missing_indicator_columns)} missingness flags)")

    train_frame, train_labels = splits["train"].frame, splits["train"].labels

    if args.augment:
        # An augmented run trains a model we have measured to be WORSE and
        # publish as a negative result. Letting it write to the default model
        # directory replaces the shipped ensemble with it, and every consumer
        # -- the replay, the demonstration guidance, the running API -- starts
        # serving the bad model with nothing to announce the swap. That has
        # happened once. Refuse rather than rely on the caller remembering.
        if Path(args.model_dir) == ROOT / "data" / "models":
            raise SystemExit(
                "--augment trains a deliberately-degraded model and must not "
                "overwrite the shipped ensemble.\n"
                "Pass --model-dir data/models/augmented (see `make augmented`)."
            )

        # Synthetic events join the TRAINING split and nothing else. Validation
        # and test stay entirely real, so any improvement has to show up on
        # data the augmentation never touched.
        synthetic = pd.read_csv(args.augment)
        synthetic = add_derived_features(synthetic)
        synthetic_labels = (
            synthetic.sort_values("time_to_tca").groupby("event_id")["risk"].first()
        )
        overlap = set(synthetic_labels.index) & set(labels.index)
        if overlap:
            raise ValueError(
                f"{len(overlap)} synthetic event ids collide with real ones; "
                "regenerate with a higher --first-event-id"
            )
        train_frame = pd.concat([train_frame, synthetic], ignore_index=True)
        train_labels = pd.concat([train_labels, synthetic_labels]).sort_index()
        n_high = int((synthetic_labels >= HIGH_RISK_THRESHOLD).sum())
        print(
            f"  augmented training split with {len(synthetic_labels):,} synthetic "
            f"events ({n_high:,} high-risk); val and test remain 100% real"
        )

    datasets = {
        name: build_sequences(split.frame, split.labels, spec)
        for name, split in splits.items()
    }
    datasets["train"] = build_sequences(train_frame, train_labels, spec)

    config = ForecasterConfig(
        n_features=spec.n_features,
        hidden_size=args.hidden_size,
        n_mixture=args.n_mixture,
    )

    print()
    print(f"Training a {args.members}-member deep ensemble ...")
    members = []
    for member_index in range(args.members):
        print(f"  member {member_index + 1}/{args.members}")
        members.append(
            train_member(
                seed=args.seed + 1000 * member_index,
                config=config,
                train_data=datasets["train"],
                val_data=datasets["val"],
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                high_risk_multiplier=args.high_risk_multiplier,
                arrival_weight=args.arrival_weight,
            )
        )

    ensemble = ForecasterEnsemble(members, config)

    print()
    print("=" * 78)
    print("EVALUATION AGAINST THE BASELINE")
    print("=" * 78)

    # The submission rule is tuned on validation only and then applied
    # unchanged to test. Tuning it on test would be scoring on the tuning set.
    val_data = datasets["val"]
    val_prediction = ensemble.predict(
        val_data.sequences,
        val_data.mask,
        anchor=val_data.last_risk,
        mc_dropout_samples=args.mc_dropout_samples,
        truth=val_data.targets,
    )
    rule, sweep = tune_threshold(
        val_data.targets.astype(float),
        val_prediction.probability_high_risk,
        val_prediction.conditional_mean_high_risk,
        val_prediction.mean,
    )
    print(f"\n  submission rule tuned on validation: {rule.describe()}")

    report: dict[str, dict] = {"submission_rule": {"tau": rule.tau, "sweep": sweep}}
    for split_name in ("val", "test"):
        split = splits[split_name]
        data = datasets[split_name]

        prediction = (
            val_prediction
            if split_name == "val"
            else ensemble.predict(
                data.sequences,
                data.mask,
                anchor=data.last_risk,
                mc_dropout_samples=args.mc_dropout_samples,
                truth=data.targets,
            )
        )

        truth = data.targets.astype(float)

        model_predictions = pooled_point_estimates(
            prediction.probability_high_risk,
            prediction.conditional_mean_high_risk,
            prediction.mean,
            rule,
        )
        model_score = esa_score(truth, model_predictions)
        model_ci = bootstrap_score_interval(truth, model_predictions, seed=args.seed)

        baseline_pred = (
            latest_risk_prediction(split.frame).reindex(data.event_ids).to_numpy(dtype=float)
        )
        baseline_score = esa_score(truth, baseline_pred)
        baseline_ci = bootstrap_score_interval(truth, baseline_pred, seed=args.seed)

        ece = expected_calibration_error(truth, prediction.cdf_at_truth)
        nominal, empirical = reliability_curve(prediction.cdf_at_truth)

        print(f"\n  [{split_name}] {len(data)} events, {int((truth >= -6).sum())} high risk")
        print(f"    KAVACH   {model_score}")
        print(f"             95% CI [{model_ci['lo']:.3f}, {model_ci['hi']:.3f}]")
        print(f"    baseline {baseline_score}")
        print(f"             95% CI [{baseline_ci['lo']:.3f}, {baseline_ci['hi']:.3f}]")
        print(f"    expected calibration error {ece:.4f}")
        print(
            f"    mean epistemic sigma {prediction.epistemic_std.mean():.3f}, "
            f"aleatoric sigma {prediction.aleatoric_std.mean():.3f}"
        )

        report[split_name] = {
            "n_events": len(data),
            "n_high_risk": int((truth >= -6).sum()),
            "kavach": {
                "score": model_score.score,
                "mse_high_risk": model_score.mse_high_risk,
                "f2": model_score.f2,
                "precision": model_score.precision,
                "recall": model_score.recall,
                "bootstrap": model_ci,
            },
            "baseline": {
                "score": baseline_score.score,
                "mse_high_risk": baseline_score.mse_high_risk,
                "f2": baseline_score.f2,
                "precision": baseline_score.precision,
                "recall": baseline_score.recall,
                "bootstrap": baseline_ci,
            },
            "expected_calibration_error": ece,
            "reliability_curve": {
                "nominal": nominal.tolist(),
                "empirical": empirical.tolist(),
            },
            "mean_epistemic_std": float(prediction.epistemic_std.mean()),
            "mean_aleatoric_std": float(prediction.aleatoric_std.mean()),
        }

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "states": ensemble.state_dicts(),
            "config": vars(config),
            "feature_spec": {
                "columns": spec.columns,
                "medians": spec.medians,
                "means": spec.means,
                "stds": spec.stds,
                "missing_indicator_columns": spec.missing_indicator_columns,
            },
        },
        model_dir / "forecaster.pt",
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "config": vars(config),
                "members": args.members,
                "epochs": args.epochs,
                "seed": args.seed,
                "results": report,
                "elapsed_seconds": time.time() - started,
            },
            indent=2,
            default=float,
        )
    )

    print()
    print("=" * 78)
    test = report["test"]
    print(
        f"O2: KAVACH {test['kavach']['score']:.4f} vs baseline "
        f"{test['baseline']['score']:.4f} on the held-out split"
    )
    print(f"    expected calibration error {test['expected_calibration_error']:.4f}")
    print(f"    trained in {time.time() - started:.0f}s")
    print("=" * 78)
    print(f"\nWrote {model_dir / 'forecaster.pt'} and {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
