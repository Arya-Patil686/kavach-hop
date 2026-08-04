"""Turning a predictive distribution into a single number for ESA's metric.

ESA's score consumes one point prediction per event and thresholds it at
``-6`` to decide whether the model called the event high risk. A distributional
forecaster therefore needs an explicit rule for collapsing its density to a
scalar, and the choice of rule is not cosmetic: it is worth far more on this
metric than any architectural change.

Why the mean is the wrong answer
--------------------------------
The score has two parts pulling in opposite directions. The MSE term is
minimised by the conditional mean. The F2 term only pays out when the
submitted value crosses ``-6``, and it weights recall four times as heavily as
precision. Because roughly four events in five collapse to the ``-30`` floor,
the unconditional mean of a correctly-fitted bimodal forecast sits far below
``-6`` even for events the model believes are dangerous. A model can be
perfectly calibrated, know an event is risky, and still score infinity.

The rule
--------
Flag an event when the forecast says there is at least a ``tau`` chance of
crossing the high-risk threshold, and when flagging, submit
``E[risk | risk >= threshold]`` -- the model's best estimate *of the case it is
warning about*.

When *not* flagging, submit a value just below the threshold rather than the
unconditional mean. This is the single largest scoring effect in the whole
pipeline and the reason deserves stating plainly.

ESA computes the MSE term over events whose *true* risk is at or above the
threshold, whether or not the model flagged them. So a true high-risk event
that goes unflagged still contributes a squared error. If the submitted value
for such an event is the unconditional mean -- which for a correctly-fitted
bimodal forecast sits near the ``-30`` floor -- that single event contributes
``(-5 - (-25))^2 = 400`` to the mean. A handful of them dominates the metric
entirely, which is exactly what we observed: sweeping ``tau`` upward past the
point where one high-risk event slipped through made the score jump from 4 to
over 500.

Since the MSE term is only ever evaluated at truths at or above the threshold,
the error-minimising submission for an unflagged event is the threshold
itself. That is not a trick; it is the Bayes estimator under the loss ESA
actually defined, restricted to the values that keep the event unflagged.

We report this choice rather than burying it, and we also report calibration
metrics that do not depend on it, because those measure the forecast quality
itself rather than the mapping from forecast to submission.

``tau`` is a genuine decision threshold, tuned on validation data only. Because
F2 rewards recall so heavily, the optimum sits well below 0.5: it is correct
here to flag events the model thinks will probably resolve harmlessly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .forecaster import MixtureDistribution
from .metrics import HIGH_RISK_THRESHOLD, esa_score

__all__ = ["SubmissionRule", "point_estimates", "tune_threshold"]


@dataclass(frozen=True)
class SubmissionRule:
    """A tuned rule for collapsing a forecast to an ESA submission value."""

    tau: float
    """Flag the event when P(risk >= threshold) is at least this."""

    threshold: float = HIGH_RISK_THRESHOLD

    def describe(self) -> str:
        return f"flag when P(risk >= {self.threshold:.0f}) >= {self.tau:.3f}"


def point_estimates(
    distribution: MixtureDistribution,
    rule: SubmissionRule,
) -> np.ndarray:
    """Collapse a batch of forecasts to ESA submission values."""
    probability = distribution.probability_above(rule.threshold)
    conditional = distribution.conditional_mean_above(rule.threshold)
    unconditional = distribution.mean()

    flag = probability >= rule.tau

    # When flagging, the value must sit at or above the threshold or the
    # metric will not count it as a positive; the conditional mean does by
    # construction, but clamp defensively against numerical edge cases.
    flagged_value = torch.clamp(conditional, min=rule.threshold + 1e-6)
    # When not flagging, sit just below the threshold: see the module
    # docstring for why this and not the unconditional mean.
    unflagged_value = torch.full_like(unconditional, rule.threshold - 1e-6)

    return torch.where(flag, flagged_value, unflagged_value).detach().cpu().numpy()


def pooled_point_estimates(
    probability_high_risk: np.ndarray,
    conditional_mean: np.ndarray,
    unconditional_mean: np.ndarray,
    rule: SubmissionRule,
) -> np.ndarray:
    """Numpy equivalent, for a pooled ensemble prediction."""
    flag = probability_high_risk >= rule.tau
    flagged = np.maximum(conditional_mean, rule.threshold + 1e-6)
    unflagged = np.full_like(unconditional_mean, rule.threshold - 1e-6)
    return np.where(flag, flagged, unflagged)


def tune_threshold(
    truth: np.ndarray,
    probability_high_risk: np.ndarray,
    conditional_mean: np.ndarray,
    unconditional_mean: np.ndarray,
    *,
    threshold: float = HIGH_RISK_THRESHOLD,
    grid: np.ndarray | None = None,
) -> tuple[SubmissionRule, list[dict]]:
    """Choose ``tau`` by sweeping it on validation data.

    Returns the best rule and the full sweep, so the choice can be shown rather
    than asserted. The sweep is reported in the metrics artefact for exactly
    that reason.
    """
    if grid is None:
        grid = np.concatenate(
            [
                np.linspace(0.001, 0.05, 25),
                np.linspace(0.06, 0.5, 23),
                np.linspace(0.55, 0.95, 9),
            ]
        )

    sweep: list[dict] = []
    best_rule, best_score = SubmissionRule(tau=float(grid[0]), threshold=threshold), np.inf

    for tau in grid:
        rule = SubmissionRule(tau=float(tau), threshold=threshold)
        predictions = pooled_point_estimates(
            probability_high_risk, conditional_mean, unconditional_mean, rule
        )
        breakdown = esa_score(truth, predictions, threshold=threshold)
        sweep.append(
            {
                "tau": float(tau),
                "score": breakdown.score,
                "mse_high_risk": breakdown.mse_high_risk,
                "f2": breakdown.f2,
                "precision": breakdown.precision,
                "recall": breakdown.recall,
                "n_flagged": breakdown.n_predicted_high_risk,
            }
        )
        if np.isfinite(breakdown.score) and breakdown.score < best_score:
            best_score, best_rule = breakdown.score, rule

    return best_rule, sweep
