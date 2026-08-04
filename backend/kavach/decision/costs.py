"""The cost model.

Every recommendation KAVACH issues is the argument minimising an expected
cost, so this module is where the system's values live. It is deliberately
small and explicit: an operator who disagrees with a recommendation should be
able to find the number they disagree with and change it.

All costs are expressed in a single abstract unit. What matters is not the
unit but the *ratios* between the four terms, because those ratios are what
determine behaviour:

``collision_loss``
    Losing the spacecraft. The reference magnitude everything else is measured
    against.

``delta_v_shadow_price``
    Propellant is not priced per event. It is priced as a share of the
    remaining lifetime budget, because a metre per second spent today is a
    metre per second unavailable for station-keeping or end-of-life disposal.
    This is what makes novelty N3 possible and it is computed in
    :mod:`kavach.decision.budget`.

``disruption_cost``
    A manoeuvre costs more than fuel: attitude slews, interrupted science,
    ground-station passes, re-planning downstream.

``analyst_cost``
    Escalating to a human is not free either. Without a price on it the
    abstention gate would escalate everything and be useless.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CostModel", "SpacecraftProfile"]


@dataclass(frozen=True)
class SpacecraftProfile:
    """The four mission parameters an operator supplies at registration.

    Deliberately the minimum a small-satellite team can actually answer. A
    system that demands a full mass-properties model will not be used by the
    people it is meant for.
    """

    norad_id: int
    name: str = "Registered spacecraft"

    hard_body_radius_m: float = 5.0
    """Combined hard-body radius used in the probability integral."""

    delta_v_budget_m_s: float = 30.0
    """Remaining propellant, expressed as delta-v."""

    delta_v_remaining_m_s: float | None = None
    """Current remaining budget, if less than the full budget."""

    propulsion_type: str = "chemical"
    """``chemical`` (impulsive) or ``electric`` (finite burn, needs lead time)."""

    risk_threshold: float = 1e-4
    """Acceptable residual collision probability after a manoeuvre."""

    mission_months_remaining: float = 24.0
    """Used to convert propellant into months of remaining mission life."""

    expected_events_per_year: float = 2.0
    """How many actionable conjunctions to expect. Drives the shadow price on
    propellant: with many events ahead, each one deserves less of the budget."""

    def __post_init__(self) -> None:
        if self.hard_body_radius_m <= 0:
            raise ValueError("hard-body radius must be positive")
        if self.delta_v_budget_m_s < 0:
            raise ValueError("delta-v budget cannot be negative")
        if not 0.0 < self.risk_threshold < 1.0:
            raise ValueError("risk threshold must lie strictly between 0 and 1")

    @property
    def remaining(self) -> float:
        if self.delta_v_remaining_m_s is None:
            return self.delta_v_budget_m_s
        return self.delta_v_remaining_m_s

    @property
    def minimum_lead_time_hours(self) -> float:
        """How far ahead a burn must be committed.

        Electric propulsion needs far longer because the same momentum change
        is delivered over hours of thrusting rather than one impulse, and that
        directly moves the decision deadline earlier.
        """
        return 24.0 if self.propulsion_type == "electric" else 6.0


@dataclass(frozen=True)
class CostModel:
    """Prices the consequences of each action."""

    collision_loss: float = 1.0
    """Cost of losing the spacecraft, in abstract units."""

    disruption_cost: float = 1e-4
    """Fixed cost of executing any manoeuvre, independent of its size."""

    analyst_cost: float = 2e-5
    """Cost of escalating one event to a human."""

    delta_v_shadow_price_per_m_s: float = 1e-3
    """Marginal cost of one metre per second of delta-v. Recomputed per
    spacecraft from the remaining budget; see :mod:`kavach.decision.budget`."""

    debris_externality: float = 0.25
    """A collision does not only destroy this spacecraft: it creates a debris
    cloud that degrades the shell for decades. Priced as a fraction of the
    collision loss, so the system internalises a cost that is currently
    externalised onto everyone else in orbit."""

    def collision_cost(self) -> float:
        """Total cost charged to a collision, including the debris externality."""
        return self.collision_loss * (1.0 + self.debris_externality)

    def manoeuvre_cost(self, delta_v_m_s: float) -> float:
        """Cost of executing a burn of a given size."""
        if delta_v_m_s <= 0.0:
            return 0.0
        return self.disruption_cost + self.delta_v_shadow_price_per_m_s * delta_v_m_s

    def expected_cost_of_doing_nothing(self, collision_probability: float) -> float:
        """Expected cost of accepting the risk as it stands."""
        return float(collision_probability) * self.collision_cost()

    def expected_cost_of_manoeuvre(
        self, delta_v_m_s: float, residual_probability: float
    ) -> float:
        """Expected cost of burning, including the risk that remains afterwards.

        A manoeuvre never drives the probability to zero, and pretending
        otherwise would make manoeuvring look unconditionally better than it is.
        """
        return self.manoeuvre_cost(delta_v_m_s) + self.expected_cost_of_doing_nothing(
            residual_probability
        )

    def expected_cost_of_escalation(self, collision_probability: float) -> float:
        """Expected cost of handing the event to a human.

        The analyst is assumed to resolve the event correctly, so the risk term
        is the cost of the better of the two concrete actions, plus their time.
        We do not assume the analyst is free *or* infallible-and-instant: the
        risk does not vanish while they think.
        """
        return self.analyst_cost + self.expected_cost_of_doing_nothing(
            collision_probability
        )

    def with_shadow_price(self, price: float) -> CostModel:
        """Return a copy repriced for a particular propellant situation."""
        return CostModel(
            collision_loss=self.collision_loss,
            disruption_cost=self.disruption_cost,
            analyst_cost=self.analyst_cost,
            delta_v_shadow_price_per_m_s=price,
            debris_externality=self.debris_externality,
        )

    @classmethod
    def from_profile(cls, profile: SpacecraftProfile, **overrides) -> CostModel:
        """Calibrate the cost model to the operator's declared risk threshold.

        This closes a hole that is easy to leave open and produces a system
        that looks broken. The cost model and the operator's stated threshold
        must agree, because the threshold *is* a statement about costs: an
        operator who says "I will accept a residual risk of 1e-4" is telling
        you that at a collision probability of 1e-4 they are indifferent
        between burning and not burning. Their indifference point is therefore

            disruption_cost = risk_threshold x collision_cost

        Set those two independently and the engine will confidently refuse to
        manoeuvre on events the same operator has declared unacceptable --
        which is exactly what happened the first time this was measured. The
        MDP was behaving correctly; it was being asked the wrong question.

        Deriving the cost from the threshold makes the policy's break-even sit
        precisely where the operator said it should, so a fixed-threshold
        comparison at that same threshold is a fair fight.
        """
        parameters = {"collision_loss": 1.0, "debris_externality": 0.25}
        parameters.update(overrides)

        collision_cost = parameters["collision_loss"] * (1.0 + parameters["debris_externality"])
        parameters.setdefault("disruption_cost", profile.risk_threshold * collision_cost)

        # An analyst's time is real. Priced as a fraction of a manoeuvre --
        # cheaper than burning, so escalating is the right move when the model
        # is genuinely unsure, but far from free, so the gate cannot escalate
        # its way out of every decision and leave the operator with the same
        # unmanageable alert stream they started with.
        parameters.setdefault("analyst_cost", 0.2 * parameters["disruption_cost"])
        parameters.setdefault("delta_v_shadow_price_per_m_s", 1e-3)
        return cls(**parameters)


def risk_to_probability(log_risk: float | np.ndarray) -> float | np.ndarray:
    """Convert the corpus's base-10 log risk into a probability."""
    return np.power(10.0, log_risk)


def probability_to_risk(probability: float | np.ndarray) -> float | np.ndarray:
    """Inverse of :func:`risk_to_probability`, floored at the corpus floor."""
    probability = np.clip(probability, 1e-30, 1.0)
    return np.log10(probability)
