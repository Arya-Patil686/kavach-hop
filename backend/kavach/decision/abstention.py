"""Calibrated abstention (novelty N4).

The corpus is brutally imbalanced. Of 15,321 events in the full Kelvins
release, 515 carry a final risk at or above 1e-6, 131 at or above 1e-5, and
only 30 at or above 1e-4. Any model trained on this will be excellent at the
harmless majority and unreliable on precisely the events that matter.

Hiding that produces a system that is confidently wrong exactly when being
wrong is expensive. KAVACH instead detects when an event lies outside the
region its training data actually covers and escalates to a human rather than
issuing a recommendation it cannot support.

Three independent signals, because each catches a different failure
------------------------------------------------------------------
``ensemble disagreement``
    Members trained from different initialisations converge to similar answers
    where data constrained them and diverge where it did not. High spread means
    "the data did not pin this down".

``Mahalanobis distance to the training manifold``
    Distance from the event's features to the training distribution, in units
    of its covariance. Catches events that are unremarkable individually but
    sit in a combination of feature values never observed together.

``physical plausibility``
    Hard bounds that do not depend on any model: a covariance that is not
    positive definite, an object class absent from training, a geometry the
    encounter model does not apply to. These are not statistical judgements
    and are not negotiable.

A system that knows when to stop talking is more deployable than one that is
confidently wrong on the tail.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["AbstentionVerdict", "AbstentionGate"]


@dataclass
class AbstentionVerdict:
    """Whether to trust the model on this event, and why not if not."""

    abstain: bool
    reasons: list[str] = field(default_factory=list)

    epistemic_std: float = 0.0
    mahalanobis: float = 0.0
    in_distribution: bool = True

    confidence: str = "high"
    """``high``, ``moderate`` or ``low``: what the rationale card displays."""

    def to_dict(self) -> dict:
        return {
            "abstain": self.abstain,
            "reasons": self.reasons,
            "epistemic_std": self.epistemic_std,
            "mahalanobis": self.mahalanobis,
            "in_distribution": self.in_distribution,
            "confidence": self.confidence,
        }


@dataclass
class AbstentionGate:
    """Fitted out-of-distribution detector.

    Thresholds are set from *training-set quantiles* rather than chosen by
    hand, so "unusual" means unusual relative to what the model actually saw
    rather than relative to an arbitrary number.
    """

    mean: np.ndarray
    precision: np.ndarray
    """Inverse covariance of the training features."""

    mahalanobis_threshold: float
    epistemic_threshold: float

    known_object_types: tuple[str, ...] = (
        "PAYLOAD",
        "ROCKET BODY",
        "DEBRIS",
        "UNKNOWN",
        "TBA",
    )

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        epistemic_std: np.ndarray | None = None,
        *,
        mahalanobis_quantile: float = 0.99,
        epistemic_quantile: float = 0.95,
        shrinkage: float = 1e-3,
    ) -> AbstentionGate:
        """Fit the detector on training-set features.

        The covariance is shrunk toward the identity because the feature
        matrix is wide relative to the number of events and the empirical
        covariance is close to singular; inverting it raw would produce a
        distance dominated by directions the data barely constrains.
        """
        features = np.asarray(features, dtype=float)
        features = features[np.isfinite(features).all(axis=1)]
        if features.size == 0:
            raise ValueError("no finite feature rows to fit the abstention gate on")

        mean = features.mean(axis=0)
        centred = features - mean
        covariance = (centred.T @ centred) / max(len(features) - 1, 1)
        covariance += shrinkage * np.trace(covariance) / len(covariance) * np.eye(
            len(covariance)
        )
        precision = np.linalg.pinv(covariance)

        distances = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", centred, precision, centred), 0.0))
        mahalanobis_threshold = float(np.quantile(distances, mahalanobis_quantile))

        if epistemic_std is not None and len(epistemic_std):
            epistemic_threshold = float(np.quantile(epistemic_std, epistemic_quantile))
        else:
            epistemic_threshold = float("inf")

        return cls(
            mean=mean,
            precision=precision,
            mahalanobis_threshold=mahalanobis_threshold,
            epistemic_threshold=epistemic_threshold,
        )

    def mahalanobis_distance(self, features: np.ndarray) -> np.ndarray:
        """Distance from each row to the training manifold."""
        features = np.atleast_2d(np.asarray(features, dtype=float))
        centred = features - self.mean
        squared = np.einsum("ij,jk,ik->i", centred, self.precision, centred)
        return np.sqrt(np.maximum(squared, 0.0))

    def evaluate(
        self,
        features: np.ndarray,
        *,
        epistemic_std: float = 0.0,
        object_type: str | None = None,
        covariance: np.ndarray | None = None,
        relative_speed_km_s: float | None = None,
    ) -> AbstentionVerdict:
        """Decide whether to trust the model on one event."""
        reasons: list[str] = []

        distance = float(self.mahalanobis_distance(features)[0])
        if distance > self.mahalanobis_threshold:
            reasons.append(
                f"event geometry is unlike the training distribution "
                f"(Mahalanobis {distance:.1f} vs {self.mahalanobis_threshold:.1f} threshold)"
            )

        if epistemic_std > self.epistemic_threshold:
            reasons.append(
                f"ensemble members disagree substantially "
                f"(spread {epistemic_std:.2f} vs {self.epistemic_threshold:.2f} threshold)"
            )

        if object_type is not None and object_type not in self.known_object_types:
            reasons.append(f"secondary object class '{object_type}' was not seen in training")

        # --- Hard physical checks, independent of any model -------------
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float)
            symmetric = 0.5 * (covariance + covariance.T)
            eigenvalues = np.linalg.eigvalsh(symmetric)
            if np.any(eigenvalues < -1e-12):
                reasons.append("combined covariance is not positive semi-definite")
            elif np.min(eigenvalues) <= 0.0:
                reasons.append("combined covariance is singular; the encounter plane is degenerate")
            elif np.max(eigenvalues) / max(np.min(eigenvalues), 1e-30) > 1e12:
                reasons.append("combined covariance is numerically ill-conditioned")

        if relative_speed_km_s is not None and relative_speed_km_s < 0.05:
            # The rectilinear encounter model underpinning the Foster integral
            # breaks down for very slow encounters, where the objects linger in
            # proximity and curvature matters.
            reasons.append(
                f"relative speed {relative_speed_km_s:.3f} km/s is too low for the "
                "rectilinear encounter model to apply"
            )

        abstain = bool(reasons)
        if not reasons:
            confidence = "high"
        elif len(reasons) == 1 and distance <= self.mahalanobis_threshold * 1.5:
            confidence = "moderate"
        else:
            confidence = "low"

        return AbstentionVerdict(
            abstain=abstain,
            reasons=reasons,
            epistemic_std=float(epistemic_std),
            mahalanobis=distance,
            in_distribution=not abstain,
            confidence=confidence,
        )
