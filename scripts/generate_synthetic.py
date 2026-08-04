#!/usr/bin/env python
"""Dataset D4 — Kessler-based synthetic CDM generation.

Two jobs, both of which the historical record cannot do on its own.

**Class augmentation.** Ninety-three high-risk events is a thin basis for
learning a tail. This writes a synthetic high-risk corpus, calibrated to the
measured statistics of the real high-risk population, for use as training
augmentation.

**Abstention stress-testing (novelty N4).** The claim that the system escalates
rather than guessing on out-of-distribution events is untestable on the
historical record, because the historical record *is* the training
distribution. This constructs geometries that are physically meaningful and
absent from the corpus -- a loitering encounter, a non-positive-definite
covariance, GNSS-grade state knowledge -- and checks the gate on each.

    python scripts/generate_synthetic.py

Writes ``data/processed/synthetic_high_risk.csv`` and reports the stress-test
results to ``artifacts/abstention_stress.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from kavach.data.features import FeatureSpec, add_derived_features
from kavach.data.kelvins import (
    FORECAST_HORIZON_DAYS,
    build_events,
    load_raw,
    split_events,
)
from kavach.data.synthetic import (
    SyntheticConfig,
    generate_high_risk_events,
    generate_out_of_distribution_cases,
)
from kavach.decision.abstention import AbstentionGate


def recomputed_mahalanobis(frame):
    """3D diagonal Mahalanobis distance, recomputed identically for both sides.

    The corpus ships its own ``mahalanobis_distance`` column computed by ESA
    from the full covariance, off-diagonal terms included, and its exact
    definition is not published -- a diagonal reconstruction correlates about
    0.55 with it. Comparing our synthetic column against ESA's would therefore
    be comparing two different quantities and calling the difference a
    calibration error. This recomputes the same reconstruction on both sides.
    """
    r = np.stack(
        [
            frame["relative_position_r"].to_numpy(dtype=float),
            frame["relative_position_t"].to_numpy(dtype=float),
            frame["relative_position_n"].to_numpy(dtype=float),
        ],
        axis=1,
    )
    sigma = np.stack(
        [
            np.hypot(frame[f"t_sigma_{a}"].to_numpy(dtype=float),
                     frame[f"c_sigma_{a}"].to_numpy(dtype=float))
            for a in "rtn"
        ],
        axis=1,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(np.nansum((r / sigma) ** 2, axis=1))


def compare_distributions(real, synthetic, columns) -> list[dict]:
    """Quantile comparison, so the calibration claim is checkable not asserted."""
    report = []
    for column in columns:
        if column not in real.columns or column not in synthetic.columns:
            continue
        r = real[column].dropna().to_numpy(dtype=float)
        s = synthetic[column].dropna().to_numpy(dtype=float)
        if not len(r) or not len(s):
            continue
        report.append(
            {
                "column": column,
                "real": [float(np.quantile(r, q)) for q in (0.1, 0.5, 0.9)],
                "synthetic": [float(np.quantile(s, q)) for q in (0.1, 0.5, 0.9)],
            }
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--n-events", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260811)
    parser.add_argument(
        "--out-csv", default=str(ROOT / "data" / "processed" / "synthetic_high_risk.csv")
    )
    parser.add_argument(
        "--out-json", default=str(ROOT / "artifacts" / "abstention_stress.json")
    )
    args = parser.parse_args()

    try:
        import kessler

        kessler_version = getattr(kessler, "__version__", "installed")
    except ImportError:
        kessler_version = None

    print("Dataset D4 — synthetic CDM generation")
    print(f"  Kessler: {kessler_version or 'NOT INSTALLED (falling back to recorded constants)'}")

    raw = load_raw(args.data_dir, "train")
    frame, labels = build_events(raw)

    # Templates come from the *training* split only. Drawing ancillary columns
    # from a validation or test event would leak that event's nuisance
    # structure into training through the back door.
    splits = split_events(frame, labels, seed=args.seed)
    train_frame = splits["train"].frame
    train_labels = splits["train"].labels

    high_risk_ids = train_labels[train_labels >= -6.0].index
    templates = train_frame[train_frame["event_id"].isin(high_risk_ids)]
    print(f"  templates: {len(high_risk_ids)} real high-risk events from the train split")

    # ---- 1. Class augmentation --------------------------------------
    print(f"\nGenerating {args.n_events} synthetic high-risk events ...")
    config = SyntheticConfig()
    synthetic = generate_high_risk_events(
        templates, args.n_events, config=config, seed=args.seed
    )

    admissible = synthetic[synthetic["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    final = synthetic.sort_values("time_to_tca").groupby("event_id")["risk"].first()

    print(f"  {len(synthetic):,} CDM rows across {synthetic['event_id'].nunique():,} events")
    print(f"  final risk: p10 {final.quantile(0.1):.2f}  median {final.median():.2f}  "
          f"p90 {final.quantile(0.9):.2f}")
    print(f"  of which >= 1e-6: {int((final >= -6).sum()):,} "
          f"({100 * (final >= -6).mean():.1f}%)")

    real_high = train_frame[train_frame["event_id"].isin(high_risk_ids)]
    real_high = real_high[real_high["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    columns = ["miss_distance", "relative_speed", "t_sigma_r", "c_sigma_t"]
    comparison = compare_distributions(real_high, admissible, columns)

    real_m = recomputed_mahalanobis(real_high)
    syn_m = recomputed_mahalanobis(admissible)
    comparison.append(
        {
            "column": "mahalanobis (recomputed)",
            "real": [float(np.nanquantile(real_m, q)) for q in (0.1, 0.5, 0.9)],
            "synthetic": [float(np.nanquantile(syn_m, q)) for q in (0.1, 0.5, 0.9)],
        }
    )

    print("\n  CALIBRATION CHECK — p10 / median / p90, real against synthetic:")
    for row in comparison:
        r, s = row["real"], row["synthetic"]
        print(f"    {row['column']:<22} real {r[0]:>10.1f} {r[1]:>10.1f} {r[2]:>10.1f}")
        print(f"    {'':<22} syn  {s[0]:>10.1f} {s[1]:>10.1f} {s[2]:>10.1f}")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    synthetic.to_csv(out_csv, index=False)
    print(f"\n  Wrote {out_csv}")

    # ---- 2. Abstention stress test ----------------------------------
    print("\n" + "=" * 78)
    print("ABSTENTION GATE STRESS TEST (novelty N4)")
    print("=" * 78)

    featured_train = add_derived_features(train_frame)
    spec = FeatureSpec.fit(featured_train)
    gate = AbstentionGate.fit(spec.transform(featured_train))

    cases = generate_out_of_distribution_cases(templates, seed=args.seed)
    results = []
    for case in cases:
        featured = add_derived_features(case.frame)
        features = spec.transform(featured.tail(1))
        verdict = gate.evaluate(
            features,
            epistemic_std=0.3,
            object_type=case.object_type,
            covariance=case.covariance,
            relative_speed_km_s=case.relative_speed_km_s,
        )
        matched = any(case.expected_reason in reason for reason in verdict.reasons)
        results.append(
            {
                "name": case.name,
                "description": case.description,
                "abstained": verdict.abstain,
                "confidence": verdict.confidence,
                "expected_reason": case.expected_reason,
                "matched_expected_reason": matched,
                "reasons": verdict.reasons,
                "mahalanobis": verdict.mahalanobis,
            }
        )
        status = "ESCALATED" if verdict.abstain else "!! ACCEPTED !!"
        flag = "" if matched else "   (caught, but not for the expected reason)"
        print(f"\n  {case.name}")
        print(f"    {case.description}")
        print(f"    -> {status}  confidence={verdict.confidence}{flag}")
        for reason in verdict.reasons:
            print(f"       - {reason}")

    # A control: a perfectly ordinary event must NOT be escalated, or the gate
    # is just an alarm that is always on.
    ordinary = add_derived_features(real_high)
    control = gate.evaluate(
        spec.transform(ordinary.tail(1)),
        epistemic_std=0.3,
        object_type="DEBRIS",
        covariance=np.diag([1e-4, 4e-4, 1e-4]),
        relative_speed_km_s=12.0,
    )
    print("\n  CONTROL — an ordinary real high-risk event")
    print(f"    -> {'ESCALATED (BAD)' if control.abstain else 'accepted (correct)'}  "
          f"confidence={control.confidence}")

    n_caught = sum(r["abstained"] for r in results)
    print("\n" + "=" * 78)
    print(f"  {n_caught}/{len(results)} constructed out-of-distribution cases escalated")
    print(f"  control event {'WRONGLY escalated' if control.abstain else 'correctly accepted'}")
    print("=" * 78)

    payload = {
        "kessler_version": kessler_version,
        "n_synthetic_events": int(synthetic["event_id"].nunique()),
        "n_synthetic_rows": len(synthetic),
        "synthetic_final_risk_median": float(final.median()),
        "calibration_comparison": comparison,
        "stress_cases": results,
        "n_escalated": int(n_caught),
        "n_cases": len(results),
        "control_abstained": bool(control.abstain),
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, default=float))
    print(f"\nWrote {out_json}")

    # Fail loudly if the gate misses a case or fires on the control: this
    # script is a test of N4, not a demonstration of it.
    return 0 if (n_caught == len(results) and not control.abstain) else 1


if __name__ == "__main__":
    raise SystemExit(main())
