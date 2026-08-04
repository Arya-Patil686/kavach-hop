"""Evaluation metrics.

The headline metric is ESA's own competition score, reproduced here so that
every number KAVACH reports is directly comparable to the published results of
the 2019 Kelvins Collision Avoidance Challenge.

ESA's score
-----------
An event is *high risk* when its final collision risk is at least ``1e-6``
(``risk >= -6`` in log10). The score combines how well a model finds those
events with how accurately it predicts their risk value:

    score = MSE(final risk, predicted risk | event is truly high risk) / F_2

The mean squared error is computed **only over events that are truly high
risk**, so a model cannot buy a good score by being accurate on the harmless
majority. The F-beta score with beta = 2 measures the high-risk classification
and weights recall four times as heavily as precision, because missing a
dangerous conjunction is far worse than investigating a safe one.

Lower is better. A model that never predicts high risk scores infinity, since
its F2 is zero. This structure is why 85 of 97 teams failed to beat a baseline
that simply repeats the most recent risk value.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "HIGH_RISK_THRESHOLD",
    "ScoreBreakdown",
    "fbeta",
    "esa_score",
    "expected_calibration_error",
    "binary_calibration",
    "reliability_curve",
]

HIGH_RISK_THRESHOLD = -6.0


@dataclass
class ScoreBreakdown:
    """The ESA score together with the pieces it is built from.

    Reporting the components rather than only the ratio matters: a score can
    improve because the MSE fell or because the F2 rose, and those mean very
    different things operationally.
    """

    score: float
    mse_high_risk: float
    f2: float
    precision: float
    recall: float
    n_true_high_risk: int
    n_predicted_high_risk: int
    n_true_positive: int
    n_events: int
    extra: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"ESA score {self.score:.4f}  (MSE {self.mse_high_risk:.4f} / F2 {self.f2:.4f})  "
            f"precision {self.precision:.3f} recall {self.recall:.3f}  "
            f"TP {self.n_true_positive}/{self.n_true_high_risk} true high-risk, "
            f"{self.n_predicted_high_risk} predicted, {self.n_events} events"
        )


def fbeta(
    y_true_binary: np.ndarray,
    y_pred_binary: np.ndarray,
    beta: float = 2.0,
) -> tuple[float, float, float]:
    """F-beta score with its precision and recall.

    Returns ``(fbeta, precision, recall)``. All three are zero when there are
    no true positives, which is the correct degenerate behaviour here: a model
    that finds none of the dangerous events has earned no credit.
    """
    y_true_binary = np.asarray(y_true_binary, dtype=bool)
    y_pred_binary = np.asarray(y_pred_binary, dtype=bool)

    true_positive = int(np.count_nonzero(y_true_binary & y_pred_binary))
    false_positive = int(np.count_nonzero(~y_true_binary & y_pred_binary))
    false_negative = int(np.count_nonzero(y_true_binary & ~y_pred_binary))

    if true_positive == 0:
        return 0.0, 0.0, 0.0

    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / (true_positive + false_negative)

    beta_sq = beta * beta
    denominator = beta_sq * precision + recall
    if denominator == 0.0:
        return 0.0, precision, recall
    return float((1 + beta_sq) * precision * recall / denominator), float(precision), float(recall)


def esa_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = HIGH_RISK_THRESHOLD,
) -> ScoreBreakdown:
    """Compute ESA's Kelvins competition score.

    Parameters
    ----------
    y_true, y_pred:
        Final collision risk per event, as base-10 log probabilities.
    threshold:
        The high-risk cutoff. ESA used ``-6``.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")

    true_high = y_true >= threshold
    pred_high = y_pred >= threshold

    f2, precision, recall = fbeta(true_high, pred_high, beta=2.0)

    n_true_high = int(np.count_nonzero(true_high))
    if n_true_high == 0:
        mse = 0.0
    else:
        residual = y_true[true_high] - y_pred[true_high]
        mse = float(np.mean(residual * residual))

    # F2 of zero means the model found nothing; the score is undefined and we
    # report infinity rather than silently dividing by zero.
    score = float("inf") if f2 == 0.0 else mse / f2

    return ScoreBreakdown(
        score=score,
        mse_high_risk=mse,
        f2=f2,
        precision=precision,
        recall=recall,
        n_true_high_risk=n_true_high,
        n_predicted_high_risk=int(np.count_nonzero(pred_high)),
        n_true_positive=int(np.count_nonzero(true_high & pred_high)),
        n_events=int(y_true.size),
    )


def bootstrap_score_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    threshold: float = HIGH_RISK_THRESHOLD,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap a confidence interval for the ESA score by resampling events.

    The metric is extremely heavy-tailed on this corpus. A single event whose
    risk leaps from the ``-30`` floor to ``1e-6`` inside the final two days
    contributes a squared error of several hundred, which is larger than the
    entire rest of the high-risk population combined. Quoting a point estimate
    without an interval would therefore be quoting an accident of which events
    landed in which fold.

    Resampling is over *events*, which is the unit of independence.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rng = np.random.default_rng(seed)
    n = y_true.size

    scores = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        breakdown = esa_score(y_true[idx], y_pred[idx], threshold=threshold)
        if np.isfinite(breakdown.score):
            scores.append(breakdown.score)

    if not scores:
        return {"median": float("inf"), "lo": float("inf"), "hi": float("inf"), "n_finite": 0}

    arr = np.asarray(scores, dtype=float)
    alpha = (1.0 - confidence) / 2.0
    return {
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "lo": float(np.quantile(arr, alpha)),
        "hi": float(np.quantile(arr, 1.0 - alpha)),
        "n_finite": int(arr.size),
        "confidence": confidence,
    }


def expected_calibration_error(
    y_true: np.ndarray,
    quantile_of_truth: np.ndarray,
    n_bins: int = 20,
) -> float:
    """Expected calibration error for a probabilistic forecast.

    For a distributional forecast the natural calibration check is the
    Probability Integral Transform: if the predicted distribution is right,
    the quantile at which the observed value actually landed is uniform on
    [0, 1]. This measures the mean absolute deviation of the empirical CDF of
    those quantiles from the diagonal.

    ``quantile_of_truth[i]`` is ``F_i(y_true[i])``, the predicted CDF for event
    ``i`` evaluated at the value that actually occurred.

    Zero is perfect. This is objective O2's reported number.
    """
    quantile_of_truth = np.asarray(quantile_of_truth, dtype=float)
    quantile_of_truth = quantile_of_truth[np.isfinite(quantile_of_truth)]
    if quantile_of_truth.size == 0:
        return float("nan")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    observed = np.array(
        [np.mean(quantile_of_truth <= edge) for edge in edges[1:]],
        dtype=float,
    )
    expected = edges[1:]
    return float(np.mean(np.abs(observed - expected)))


def binary_calibration(
    y_true_binary: np.ndarray,
    predicted_probability: np.ndarray,
    n_bins: int = 10,
) -> dict:
    """Calibration of a predicted *probability* against observed frequency.

    This is the calibration measure that matters operationally, and it is the
    one to quote alongside -- or instead of -- the PIT-based number.

    The PIT check assumes a continuous target. Ours is not: roughly four events
    in five land exactly on the ``-30`` corpus floor, which is an atom. A
    continuous mixture density evaluated at an atom returns a CDF near the
    middle of the mass it placed there, so the PIT histogram develops a spike
    at 0.5 no matter how good the forecast is. Expected calibration error
    computed from that spike is measuring the mismatch between "point mass" and
    "narrow continuous bump", not the quality of the forecast.

    ``P(final risk >= threshold)`` has no such problem. It is a plain
    probability of a binary event, the decision engine consumes it directly,
    and comparing it to observed frequency in bins is unambiguous.

    Returns bin centres, predicted means, observed frequencies, counts, and the
    count-weighted expected calibration error.
    """
    y_true_binary = np.asarray(y_true_binary, dtype=bool)
    predicted_probability = np.asarray(predicted_probability, dtype=float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-closed bins so a predicted probability of exactly 1 lands in the
    # final bin rather than falling off the end.
    index = np.clip(np.digitize(predicted_probability, edges[1:-1], right=True), 0, n_bins - 1)

    predicted_mean, observed_frequency, counts = [], [], []
    for b in range(n_bins):
        mask = index == b
        n = int(mask.sum())
        counts.append(n)
        predicted_mean.append(float(predicted_probability[mask].mean()) if n else np.nan)
        observed_frequency.append(float(y_true_binary[mask].mean()) if n else np.nan)

    counts_arr = np.asarray(counts, dtype=float)
    predicted_arr = np.asarray(predicted_mean, dtype=float)
    observed_arr = np.asarray(observed_frequency, dtype=float)

    populated = counts_arr > 0
    ece = float(
        np.sum(
            counts_arr[populated]
            * np.abs(predicted_arr[populated] - observed_arr[populated])
        )
        / max(counts_arr.sum(), 1.0)
    )

    return {
        "bin_edges": edges.tolist(),
        "predicted_mean": predicted_arr.tolist(),
        "observed_frequency": observed_arr.tolist(),
        "counts": counts,
        "expected_calibration_error": ece,
    }


def reliability_curve(
    quantile_of_truth: np.ndarray,
    n_bins: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Points for a reliability diagram: ``(nominal, empirical)`` coverage.

    A perfectly calibrated forecaster traces the diagonal.
    """
    quantile_of_truth = np.asarray(quantile_of_truth, dtype=float)
    quantile_of_truth = quantile_of_truth[np.isfinite(quantile_of_truth)]
    nominal = np.linspace(0.0, 1.0, n_bins + 1)
    empirical = np.array([np.mean(quantile_of_truth <= q) for q in nominal], dtype=float)
    return nominal, empirical
