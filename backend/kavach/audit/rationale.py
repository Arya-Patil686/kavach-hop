"""Plain-language rationale cards (Layer E).

A probability in a table has never told anyone when to fire a thruster. The
primary object in KAVACH's interface is a *recommendation* carrying a cost, a
deadline and a reason, and this module builds the reason.

Three things go on every card, and the third is the one usually missing from
academic work:

**What we recommend, and what it costs.** The action, the delta-v, the epoch.

**Why.** The drivers, named in the operator's vocabulary, with the model's
confidence and how much evidence it is standing on.

**The counterfactual.** What happens if the operator does nothing. An operator
overriding a recommendation is a normal and legitimate event, and they are
entitled to know what they are accepting when they do.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["RationaleCard", "build_card", "humanise_feature", "format_delta_v"]


def format_delta_v(value: float) -> str:
    """Delta-v at a precision that does not erase the number.

    Avoidance burns in this regime are millimetres per second. Formatting a
    genuine 0.0045 m/s manoeuvre to two decimals yields "0.00 m/s", which reads
    as "no burn at all" and quietly undercuts the recommendation it belongs to.
    Below a centimetre per second we change unit rather than adding decimals,
    because "4.5 mm/s" is a quantity an operator can hold in their head.
    """
    if value is None or not np.isfinite(value):
        return "an indeterminate amount"
    millimetres = value * 1000.0
    if abs(millimetres) < 1.0:
        return f"{millimetres:.2f} mm/s"
    if abs(value) < 0.01:
        return f"{millimetres:.1f} mm/s"
    if abs(value) < 1.0:
        return f"{value:.3f} m/s"
    return f"{value:.2f} m/s"

# Maps internal feature names onto phrases an operator would actually say.
_FEATURE_PHRASES = {
    "risk_last": "the most recent reported risk",
    "risk_trend": "the trend in reported risk across the message history",
    "risk_std": "how much the reported risk has been fluctuating",
    "miss_distance_last": "the current predicted miss distance",
    "miss_distance_trend": "how the predicted miss distance has moved",
    "relative_speed_last": "the encounter speed",
    "mahalanobis_distance_last": "the miss distance measured in units of its own uncertainty",
    "t_sigma_r_last": "the radial position uncertainty of your spacecraft",
    "c_sigma_r_last": "the radial position uncertainty of the secondary object",
    "c_sigma_t_last": "the along-track position uncertainty of the secondary object",
    "t_actual_od_span_last": "how much tracking data your orbit solution rests on",
    "c_actual_od_span_last": "how much tracking data the secondary's orbit solution rests on",
    "c_obs_used_last": "the number of observations used for the secondary",
    "c_rcs_estimate_last": "the secondary's radar cross-section, a proxy for its size",
    "n_cdms": "the number of conjunction messages received so far",
    "observation_span_days": "how long this event has been tracked",
    "c_weighted_rms_last": "the fit quality of the secondary's orbit solution",
    "combined_sigma_r_last": "the combined radial uncertainty of the two objects",
}


def humanise_feature(name: str) -> str:
    """Turn a feature name into a phrase, falling back gracefully."""
    if name in _FEATURE_PHRASES:
        return _FEATURE_PHRASES[name]
    readable = name.replace("_", " ")
    for suffix, replacement in (
        (" last", ""),
        (" trend", " trend"),
        (" mean", " average"),
        (" std", " variability"),
    ):
        if readable.endswith(suffix.strip()) and suffix.strip():
            readable = readable[: -len(suffix.strip())].strip() + replacement
            break
    return readable


@dataclass
class RationaleCard:
    """Everything the decision card renders."""

    headline: str
    action: str
    confidence: str
    rationale: str
    counterfactual: str
    drivers: list[str] = field(default_factory=list)
    evidence_count: int = 0
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "headline": self.headline,
            "action": self.action,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "counterfactual": self.counterfactual,
            "drivers": self.drivers,
            "evidence_count": self.evidence_count,
            "caveats": self.caveats,
        }


def _describe_driver(name: str, contribution: float) -> str:
    direction = "raising" if contribution > 0 else "lowering"
    return f"{humanise_feature(name)} is {direction} the forecast"


def build_counterfactual(
    collision_probability: float,
    miss_distance_km: float,
    hard_body_radius_m: float,
    threshold: float,
) -> str:
    """State plainly what happens if the operator does nothing."""
    # Odds are a good intuition pump at 1 in 50,000 and meaningless at 1 in
    # 10^58. Past the point where the number stops being readable, say so in
    # words instead of printing sixty digits.
    odds = None
    if collision_probability > 0:
        raw_odds = 1.0 / collision_probability
        if raw_odds < 1e12:
            odds = int(round(raw_odds))

    if collision_probability >= threshold:
        severity = (
            f"That is above your {threshold:.0e} action threshold, so taking no "
            f"action means accepting a risk you have already declared unacceptable."
        )
    else:
        severity = (
            f"That is below your {threshold:.0e} action threshold, so taking no "
            f"action is consistent with your own stated risk policy."
        )

    if odds and odds > 1:
        odds_text = f" Expressed as odds, roughly one chance in {odds:,}."
    elif collision_probability > 0:
        odds_text = " The odds against a collision are astronomically long."
    else:
        odds_text = ""

    return (
        f"If you do nothing, the two objects pass at a predicted "
        f"{miss_distance_km:.3f} km. The probability of collision for that "
        f"geometry, as computed now, is {collision_probability:.2e}."
        f"{odds_text} {severity}"
    )


def build_card(
    *,
    action: str,
    collision_probability: float,
    miss_distance_km: float,
    hard_body_radius_m: float,
    risk_threshold: float,
    evidence_count: int,
    confidence: str,
    waiting_rationale: str,
    drivers: list[tuple[str, float]] | None = None,
    abstention_reasons: list[str] | None = None,
    delta_v_m_s: float | None = None,
    hours_until_deadline: float | None = None,
) -> RationaleCard:
    """Assemble the full rationale card for one recommendation."""
    drivers = drivers or []
    abstention_reasons = abstention_reasons or []

    if action == "manoeuvre" and delta_v_m_s is not None:
        headline = f"Manoeuvre: {format_delta_v(delta_v_m_s)} along-track"
    elif action == "wait":
        if hours_until_deadline is not None and np.isfinite(hours_until_deadline):
            headline = f"Wait. Decision deadline in {hours_until_deadline:.0f} hours"
        else:
            headline = "Wait for the next conjunction message"
    else:
        headline = "Escalate to a human analyst"

    driver_phrases = [_describe_driver(name, value) for name, value in drivers[:4]]

    counterfactual = build_counterfactual(
        collision_probability, miss_distance_km, hard_body_radius_m, risk_threshold
    )

    caveats = list(abstention_reasons)
    if evidence_count < 3:
        caveats.append(
            f"This recommendation rests on only {evidence_count} conjunction "
            "message(s); the forecast is correspondingly weakly constrained."
        )

    return RationaleCard(
        headline=headline,
        action=action,
        confidence=confidence,
        rationale=waiting_rationale,
        counterfactual=counterfactual,
        drivers=driver_phrases,
        evidence_count=evidence_count,
        caveats=caveats,
    )
