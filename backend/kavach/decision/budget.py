"""Lifetime propellant budget coupling (novelty N3).

Existing formulations treat each conjunction independently: given this event,
is a burn worth it? That question is unanswerable in isolation, because the
propellant it spends is drawn from a budget that also has to cover
station-keeping and end-of-life disposal for the rest of the mission.

The consequence is a failure mode no per-event tool can see. A policy that
looks defensible at every individual event can still exhaust the budget with a
year of mission left, at which point the spacecraft can neither avoid
collisions nor deorbit itself. ISRO explicitly manages around this, absorbing
avoidance requirements into routine orbit corrections rather than spending
dedicated manoeuvres.

The mechanism is a **shadow price**: the marginal value of the last metre per
second in the tank. When propellant is plentiful the price is low and the
system manoeuvres readily. As the budget depletes relative to the events still
expected, the price rises steeply and the system demands a correspondingly
higher risk before it will spend.

This is what lets KAVACH say something a per-event tool cannot:

    *"If you keep manoeuvring at this threshold you exhaust your
    station-keeping budget in eleven months and you will not be able
    to deorbit."*
"""

from __future__ import annotations

from dataclasses import dataclass

from .costs import CostModel, SpacecraftProfile

__all__ = ["BudgetState", "shadow_price", "project_depletion"]


@dataclass(frozen=True)
class BudgetState:
    """Where the mission stands on propellant."""

    remaining_m_s: float
    reserved_for_disposal_m_s: float
    expected_remaining_events: float
    months_remaining: float

    @property
    def available_m_s(self) -> float:
        """Propellant genuinely available for collision avoidance.

        The disposal reserve is ring-fenced. Spending it is not a trade-off
        the system is permitted to make on the operator's behalf, because an
        un-deorbitable spacecraft is precisely the outcome the whole field is
        trying to avoid.
        """
        return max(self.remaining_m_s - self.reserved_for_disposal_m_s, 0.0)

    @property
    def per_event_allowance_m_s(self) -> float:
        """Fair share of the available budget for one upcoming event."""
        if self.expected_remaining_events <= 0:
            return self.available_m_s
        return self.available_m_s / self.expected_remaining_events


def disposal_reserve(profile: SpacecraftProfile) -> float:
    """Delta-v that must be held back for end-of-life disposal.

    A rough but defensible rule: deorbiting from a typical LEO altitude within
    the 25-year (now 5-year) rule costs of order tens of metres per second from
    a low shell and far more from a high one. We reserve a fixed fraction of
    the original budget rather than pretending to model the specific disposal
    manoeuvre, and we say so.
    """
    return 0.25 * profile.delta_v_budget_m_s


def build_state(profile: SpacecraftProfile) -> BudgetState:
    """Derive the budget state from a spacecraft profile."""
    months = max(profile.mission_months_remaining, 0.0)
    expected_events = profile.expected_events_per_year * months / 12.0
    return BudgetState(
        remaining_m_s=profile.remaining,
        reserved_for_disposal_m_s=disposal_reserve(profile),
        expected_remaining_events=max(expected_events, 1.0),
        months_remaining=months,
    )


def shadow_price(
    state: BudgetState,
    cost_model: CostModel,
    *,
    scarcity_exponent: float = 2.0,
) -> float:
    """Marginal cost of one metre per second of delta-v.

    The price is anchored so that spending an entire per-event allowance costs
    a small fraction of the collision loss when propellant is plentiful, and
    rises as a power of scarcity as the tank empties.

    ``scarcity_exponent`` controls how sharply the system becomes reluctant.
    Two is a deliberate middle: linear barely changes behaviour until the tank
    is nearly dry, while a high exponent makes the system refuse to manoeuvre
    long before it genuinely must.
    """
    allowance = state.per_event_allowance_m_s
    if allowance <= 0.0:
        # No budget left for avoidance at all: any burn eats the disposal
        # reserve, which we price prohibitively rather than forbidding
        # outright, so the MDP can still choose it against a certain collision.
        return cost_model.collision_cost()

    # Fraction of the original avoidance budget still available.
    if state.remaining_m_s <= 0.0:
        scarcity = 1.0
    else:
        scarcity = 1.0 - min(state.available_m_s / max(state.remaining_m_s, 1e-9), 1.0)

    base_price = 0.02 * cost_model.collision_cost() / max(allowance, 1e-6)
    return float(base_price * (1.0 + scarcity) ** scarcity_exponent)


def project_depletion(
    state: BudgetState,
    mean_delta_v_per_manoeuvre_m_s: float,
    manoeuvres_per_year: float,
) -> dict[str, float]:
    """Project when the avoidance budget runs out under a given policy.

    This is the sentence the interface renders verbatim. It is a deliberately
    simple linear extrapolation: the honest uncertainty is in the manoeuvre
    *rate*, not in the arithmetic, so a more elaborate model would add
    precision the inputs do not support.
    """
    if manoeuvres_per_year <= 0 or mean_delta_v_per_manoeuvre_m_s <= 0:
        return {
            "months_until_depleted": float("inf"),
            "manoeuvres_affordable": float("inf"),
            "survives_mission": True,
            "annual_spend_m_s": 0.0,
        }

    annual_spend = mean_delta_v_per_manoeuvre_m_s * manoeuvres_per_year
    months = 12.0 * state.available_m_s / annual_spend
    affordable = state.available_m_s / mean_delta_v_per_manoeuvre_m_s

    return {
        "months_until_depleted": float(months),
        "manoeuvres_affordable": float(affordable),
        "survives_mission": bool(months >= state.months_remaining),
        "annual_spend_m_s": float(annual_spend),
        "shortfall_months": float(max(state.months_remaining - months, 0.0)),
    }


def months_of_life_from_delta_v(
    delta_v_saved_m_s: float,
    profile: SpacecraftProfile,
    station_keeping_m_s_per_year: float = 4.0,
) -> float:
    """Convert saved propellant into additional months of mission life.

    This is the unit the impact claim is stated in, because "we saved 3.2 m/s"
    means nothing to anyone outside flight dynamics while "that is five more
    months of mission" means something to everyone.

    The station-keeping rate is the conversion factor and is altitude
    dependent; the default is a mid-LEO figure and is reported alongside any
    number derived from it rather than hidden inside it.
    """
    if station_keeping_m_s_per_year <= 0:
        return 0.0
    return 12.0 * delta_v_saved_m_s / station_keeping_m_s_per_year


def summarise(profile: SpacecraftProfile, cost_model: CostModel) -> dict[str, float]:
    """Everything the interface needs to render the budget panel."""
    state = build_state(profile)
    price = shadow_price(state, cost_model)
    return {
        "remaining_m_s": state.remaining_m_s,
        "reserved_for_disposal_m_s": state.reserved_for_disposal_m_s,
        "available_m_s": state.available_m_s,
        "per_event_allowance_m_s": state.per_event_allowance_m_s,
        "expected_remaining_events": state.expected_remaining_events,
        "shadow_price_per_m_s": price,
        "fraction_of_budget_remaining": (
            profile.remaining / profile.delta_v_budget_m_s
            if profile.delta_v_budget_m_s > 0
            else 0.0
        ),
    }
