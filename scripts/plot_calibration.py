#!/usr/bin/env python
"""Objective O2's calibration deliverable: expected calibration error and the
reliability diagram.

What is being measured
----------------------
The forecaster does not emit a probability of one event; it emits a *density*
over the final log-risk. The right calibration check for a density is the
Probability Integral Transform. If the predicted distribution is correct, then
the quantile at which the realised value actually landed -- ``F_i(y_i)`` --
is uniform on [0, 1] across events.

So the reliability diagram plots nominal coverage against empirical coverage:
for each level ``q``, the fraction of events whose outcome fell at or below the
model's own ``q``-th quantile. A perfectly calibrated forecaster traces the
diagonal. Expected calibration error is the mean absolute gap from it.

Why one number is not enough here
---------------------------------
The PIT check assumes a *continuous* target, and ours is not. Roughly four
events in five land exactly on the ``-30`` corpus floor, which is an atom. A
continuous mixture density evaluated at an atom returns a CDF near the middle
of the mass it placed there, so the PIT histogram develops a large spike at 0.5
however good the forecast is, and the PIT-based ECE inherits it. That number
(~0.13 here) is mostly measuring the mismatch between "point mass" and "narrow
continuous bump", not forecast quality.

The figure therefore carries three panels: the PIT reliability diagram, the PIT
histogram that shows *why* it is distorted, and the calibration of
``P(final risk >= 1e-6)`` against observed frequency -- a plain binary
probability with no atom problem, and the exact quantity the decision engine
consumes. The third panel is the one to quote.

    python scripts/plot_calibration.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.data.features import FeatureSpec, add_derived_features, build_sequences
from kavach.data.kelvins import build_events, load_raw, split_events
from kavach.ml.ensemble import ForecasterEnsemble
from kavach.ml.forecaster import ForecasterConfig
from kavach.ml.metrics import (
    binary_calibration,
    expected_calibration_error,
    reliability_curve,
)

CREAM = "#FBF5EA"
INK = "#141210"
MOSS = "#5A6B4B"
EMBER = "#C4462F"
CLAY = "#C8B49A"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--model", default=str(ROOT / "data" / "models" / "forecaster.pt"))
    parser.add_argument("--out-plot", default=str(ROOT / "artifacts" / "reliability_diagram.png"))
    parser.add_argument("--out-json", default=str(ROOT / "artifacts" / "calibration.json"))
    parser.add_argument("--mc-dropout-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260811)
    args = parser.parse_args()

    # MC dropout samples a different sub-network on every call, so without a
    # seed the reported ECE moves in the third decimal between runs and the
    # figures quoted in the submission cannot be reproduced exactly.
    torch.manual_seed(args.seed)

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

    report: dict[str, dict] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pits: dict[str, np.ndarray] = {}
    binaries: dict[str, dict] = {}

    for split_name in ("val", "test"):
        split = splits[split_name]
        data = build_sequences(split.frame, split.labels, spec)
        prediction = ensemble.predict(
            data.sequences,
            data.mask,
            anchor=data.last_risk,
            mc_dropout_samples=args.mc_dropout_samples,
            truth=data.targets,
        )

        pit = prediction.cdf_at_truth
        truth = data.targets.astype(float)

        ece = expected_calibration_error(truth, pit)
        nominal, empirical = reliability_curve(pit)

        # The tail is what the decision layer actually consumes, so it is
        # reported separately rather than averaged away with the bulk.
        high_risk = truth >= -6.0
        ece_high = (
            expected_calibration_error(truth[high_risk], pit[high_risk])
            if high_risk.sum() > 2
            else float("nan")
        )

        # The calibration the decision layer actually consumes.
        binary = binary_calibration(high_risk, prediction.probability_high_risk)

        curves[split_name] = (nominal, empirical)
        pits[split_name] = pit
        binaries[split_name] = binary
        report[split_name] = {
            "n_events": len(truth),
            "n_high_risk": int(high_risk.sum()),
            "expected_calibration_error": float(ece),
            "expected_calibration_error_high_risk_only": float(ece_high),
            "max_deviation_from_diagonal": float(np.max(np.abs(empirical - nominal))),
            "mean_pit": float(np.mean(pit)),
            "reliability_curve": {
                "nominal": nominal.tolist(),
                "empirical": empirical.tolist(),
            },
            "binary_calibration_high_risk": binary,
        }

        print(f"\n  [{split_name}] {len(truth):,} events, {int(high_risk.sum())} high risk")
        print(f"    expected calibration error       {ece:.4f}")
        print(f"    ECE on high-risk events only     {ece_high:.4f}")
        print(f"    max deviation from the diagonal  {report[split_name]['max_deviation_from_diagonal']:.4f}")
        print(f"    mean PIT (0.5 = unbiased)        {report[split_name]['mean_pit']:.4f}")
        print(
            f"    ECE on P(risk >= 1e-6)           "
            f"{binary['expected_calibration_error']:.4f}   <- decision-relevant"
        )

    # ---- Figure -------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), facecolor=CREAM)
    for ax in axes:
        ax.set_facecolor(CREAM)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(INK)
            ax.spines[spine].set_alpha(0.35)
        ax.tick_params(colors=INK, labelsize=9)

    # --- Panel 1: PIT reliability diagram.
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=INK, alpha=0.35, linestyle="--", linewidth=1.2,
            label="perfect calibration", zorder=1)
    for split_name, colour in (("val", CLAY), ("test", MOSS)):
        nominal, empirical = curves[split_name]
        ax.plot(
            nominal, empirical, color=colour, linewidth=2.2, marker="o", markersize=3.5,
            label=f"{split_name}  (ECE {report[split_name]['expected_calibration_error']:.3f})",
            zorder=3,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("nominal coverage", color=INK, fontsize=10)
    ax.set_ylabel("empirical coverage", color=INK, fontsize=10)
    ax.set_title("1 · PIT reliability", color=INK, fontsize=12, loc="left", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.12, color=INK)
    ax.text(
        0.03, 0.94,
        "distorted by the -30 atom;\nsee panel 2",
        fontsize=8, color=EMBER, alpha=0.9, va="top",
    )

    # --- Panel 2: PIT histogram, showing why panel 1 is misleading.
    ax = axes[1]
    ax.hist(pits["test"], bins=20, range=(0, 1), color=MOSS, alpha=0.75,
            edgecolor=CREAM, linewidth=1.0)
    ax.axhline(len(pits["test"]) / 20, color=EMBER, linestyle="--", linewidth=1.4,
               label="uniform (perfect calibration)")
    ax.set_xlabel("PIT  F(observed outcome)", color=INK, fontsize=10)
    ax.set_ylabel("events", color=INK, fontsize=10)
    ax.set_title("2 · PIT histogram (test)", color=INK, fontsize=12, loc="left", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.12, color=INK, axis="y")
    ax.annotate(
        "spike is an artefact: 80% of events sit\n"
        "exactly on the -30 floor, an atom, and a\n"
        "continuous density evaluated at an atom\n"
        "returns ~0.5 however good the forecast is",
        xy=(0.52, 0.62), xycoords=("data", "axes fraction"),
        xytext=(0.60, 0.55), textcoords="axes fraction",
        fontsize=8, color=INK, alpha=0.75,
        arrowprops={"arrowstyle": "->", "color": INK, "alpha": 0.45, "linewidth": 1.0},
    )

    # --- Panel 3: the calibration the decision layer consumes.
    #
    # Marker area is proportional to how many events fall in each bin. Without
    # that, the upper bins -- which hold one or two events out of the fourteen
    # high-risk events in a split -- draw the eye exactly as hard as the bins
    # holding a thousand, and the plot reads as wild instability when it is
    # mostly small-sample noise. The count-weighted ECE already discounts them;
    # the marker sizing makes the plot agree with the number.
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color=INK, alpha=0.35, linestyle="--", linewidth=1.2,
            label="perfect calibration", zorder=1)
    for split_name, colour in (("val", CLAY), ("test", MOSS)):
        b = binaries[split_name]
        predicted = np.asarray(b["predicted_mean"], dtype=float)
        observed = np.asarray(b["observed_frequency"], dtype=float)
        counts = np.asarray(b["counts"], dtype=float)
        keep = counts > 0
        ax.plot(predicted[keep], observed[keep], color=colour, linewidth=1.2,
                alpha=0.55, zorder=2)
        ax.scatter(
            predicted[keep], observed[keep],
            s=18 + 340 * counts[keep] / counts.max(),
            color=colour, alpha=0.75, edgecolor=CREAM, linewidth=1.0, zorder=3,
            label=f"{split_name}  (ECE {b['expected_calibration_error']:.3f})",
        )

    # Label the support of the sparse bins on the held-out split.
    b = binaries["test"]
    predicted = np.asarray(b["predicted_mean"], dtype=float)
    observed = np.asarray(b["observed_frequency"], dtype=float)
    counts = np.asarray(b["counts"], dtype=float)
    for x, y, n in zip(predicted, observed, counts, strict=True):
        if 0 < n <= 12:
            ax.annotate(f"n={int(n)}", (x, y), textcoords="offset points",
                        xytext=(6, 5), fontsize=7, color=INK, alpha=0.6)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("predicted P(final risk >= 1e-6)", color=INK, fontsize=10)
    ax.set_ylabel("observed frequency", color=INK, fontsize=10)
    ax.set_title("3 · Decision-relevant calibration", color=INK, fontsize=12, loc="left", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.12, color=INK)
    ax.text(
        0.98, 0.02,
        "marker area ∝ events in bin\nthis is what the decision engine consumes",
        fontsize=7.5, color=INK, ha="right", va="bottom", alpha=0.6,
    )

    fig.suptitle(
        "KAVACH risk forecaster — calibration (objective O2)",
        color=INK, fontsize=15, x=0.005, ha="left", y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out_plot = Path(args.out_plot)
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=160, facecolor=CREAM)
    print(f"\nWrote {out_plot}")

    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(report, indent=2, default=float))
    print(f"Wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
