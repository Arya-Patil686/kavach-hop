"""The value-of-waiting engine (novelty N2, our strongest claim).

The question operators actually agonise over is not "what is the collision
probability". It is "do I burn fuel today, or wait for tomorrow's message".
This module answers that question with a number, and tells the operator when
their last safe moment to decide arrives.

The computation
---------------
This is an expected-value-of-sample-information calculation, and getting its
structure right matters more than any parameter in it.

Both branches must be evaluated against the **same distribution over the
final risk**. The final risk is whatever it is going to be; our decision to
wait does not change it, it only changes whether we choose our action before
or after learning more about it. An earlier version of this module compared
the cost under the current belief against the cost under the *next* belief,
which charges "the risk might turn out to be higher than I currently think"
as though it were a cost of waiting. That is not a cost of waiting. It made
information look actively harmful and produced negative values of waiting for
events where waiting is obviously correct.

Write ``F`` for the distribution over final risk implied by the current
belief, obtained by propagating the belief through the transition kernel for
the number of messages still expected before the deadline.

*Deciding now* means committing to one action under ``F``:

    C_now = min_a  E_F [ cost(a) ]

*Waiting* means seeing the next message, which resolves the belief to a
posterior ``F_j`` with probability ``p_j``, and only then committing:

    C_wait = sum_j p_j  min_a  E_{F_j} [ cost(a) ]

The value of waiting is ``C_now - C_wait``. Because a minimum of expectations
is concave, this is non-negative before costs -- which is the mathematical
statement of "information cannot hurt" -- and the *expectation of a minimum*
rather than the *minimum of an expectation* is precisely what makes it so.

Two things then make waiting genuinely costly, and both are priced:

**Waiting is not free.** The same displacement costs more delta-v the later
the burn happens, so the manoeuvre branch inside ``C_wait`` is priced at the
*later* epoch. This is what can drive the value of waiting negative and
correctly trigger an act-now recommendation.

**The next message might not arrive in time.** The arrival-time head of the
forecaster predicts when the next CDM lands. If its predicted arrival falls
past the decision deadline, waiting forfeits the option to act at all, and the
engine says so rather than quietly assuming the message shows up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..audit.rationale import format_delta_v
from .costs import CostModel, SpacecraftProfile
from .mdp import Action, MDPSolution, TransitionModel, required_delta_v_m_s

__all__ = ["WaitingAnalysis", "analyse", "kernel_power"]

RESIDUAL_RISK_FRACTION = 0.01
"""Fraction of the pre-manoeuvre probability that survives a successful burn.

A manoeuvre never reduces risk to exactly zero, and pretending otherwise would
make burning look unconditionally better than it is.
"""


def kernel_power(transition: TransitionModel, n: int) -> np.ndarray:
    """``transition.matrix ** n``, memoised on the transition model.

    Every call to :func:`analyse` needs the kernel raised to the number of
    messages still expected, and a replay over the corpus calls it about a
    hundred thousand times with only a handful of distinct exponents. Repeating
    ``matrix_power`` each time dominated the runtime of the parameter sweeps for
    no reason: the kernel is fitted once and never mutated.
    """
    cache = getattr(transition, "_power_cache", None)
    if cache is None:
        cache = {}
        # Attached to the model rather than held in a module-level dict so the
        # cache dies with the model it belongs to.
        object.__setattr__(transition, "_power_cache", cache)
    if n not in cache:
        cache[n] = np.linalg.matrix_power(transition.matrix, n)
    return cache[n]


@dataclass
class WaitingAnalysis:
    """The answer to 'should I act now or wait?', with its reasoning."""

    recommendation: str
    """``wait``, ``manoeuvre`` or ``escalate``."""

    value_of_waiting: float
    """Expected cost saved by waiting for the next CDM. Positive favours
    waiting."""

    cost_now: float
    cost_if_wait: float

    decision_deadline_days: float
    """Time before closest approach at which waiting stops being recoverable."""

    hours_until_deadline: float

    next_cdm_expected_days: float
    """Predicted time until the next message arrives."""

    next_cdm_arrives_before_deadline: bool

    probability_resolves_itself: float
    """Probability the event decays below the action threshold on its own."""

    delta_v_if_act_now_m_s: float
    delta_v_if_act_later_m_s: float

    collision_probability_now: float

    action_threshold: float = 1e-6
    """The operator threshold this analysis was run against, kept so the
    rationale can be rebuilt if a later stage overrides the decision."""

    escalation_reason: str | None = None
    """Why escalation was chosen, when it was.

    The card exists to be legible, so it must name the reason that actually
    bound rather than a plausible-sounding one. Escalation has several
    genuinely different causes and they call for different operator responses:

    ``unaffordable_burn``
        No burn fits inside the remaining propellant or the remaining time.
    ``burn_costs_more_than_the_risk``
        A burn exists and is affordable, but it costs more than the risk it
        removes. This is the propellant shadow price binding -- the same event
        on a better-fuelled spacecraft would be manoeuvred.
    ``policy``
        The solved MDP policy escalates from this belief state.
    ``out_of_distribution``
        Set by the abstention gate, not here. The model is outside the region
        it was trained on and declines to answer at all.
    """

    rationale: str = ""
    """One-paragraph plain-language justification, rendered on the card."""

    def escalate_because(self, reason: str, detail: str | None = None) -> None:
        """Override the decision to escalation and rewrite its explanation.

        Stages after the decision engine can legitimately force escalation --
        the abstention gate when the event is out of distribution, the solver
        when no affordable burn exists. Overriding ``recommendation`` alone
        leaves the card carrying the *previous* explanation, so it would read
        "Escalate to a human analyst" above a paragraph that begins "Wait."
        Rewriting the rationale here keeps the two in step by construction.
        """
        self.recommendation = "escalate"
        self.escalation_reason = reason
        self.rationale = _build_rationale(
            recommendation="escalate",
            escalation_reason=reason,
            collision_probability_now=self.collision_probability_now,
            next_cdm_days=self.next_cdm_expected_days,
            hours_until_deadline=self.hours_until_deadline,
            delta_v_now=self.delta_v_if_act_now_m_s,
            resolves=self.probability_resolves_itself,
            value_of_waiting=self.value_of_waiting,
            arrives_in_time=self.next_cdm_arrives_before_deadline,
            threshold=self.action_threshold,
            detail=detail,
        )

    def to_dict(self) -> dict:
        return {
            "recommendation": self.recommendation,
            "value_of_waiting": self.value_of_waiting,
            "cost_now": self.cost_now,
            "cost_if_wait": self.cost_if_wait,
            "decision_deadline_days": self.decision_deadline_days,
            "hours_until_deadline": self.hours_until_deadline,
            "next_cdm_expected_days": self.next_cdm_expected_days,
            "next_cdm_arrives_before_deadline": self.next_cdm_arrives_before_deadline,
            "probability_resolves_itself": self.probability_resolves_itself,
            "delta_v_if_act_now_m_s": self.delta_v_if_act_now_m_s,
            "delta_v_if_act_later_m_s": self.delta_v_if_act_later_m_s,
            "collision_probability_now": self.collision_probability_now,
            "escalation_reason": self.escalation_reason,
            "rationale": self.rationale,
        }


def _format_hours(hours: float) -> str:
    if not np.isfinite(hours):
        return "an indeterminate time"
    if hours < 1.0:
        return f"{hours * 60:.0f} minutes"
    if hours < 48.0:
        return f"{hours:.0f} hours"
    return f"{hours / 24:.1f} days"


def analyse(
    belief: np.ndarray,
    time_to_tca_days: float,
    solution: MDPSolution,
    transition: TransitionModel,
    profile: SpacecraftProfile,
    cost_model: CostModel,
    *,
    next_cdm_days: float | None = None,
    nominal_displacement_km: float = 1.0,
    action_threshold: float | None = None,
    chance_constraint_tau: float | None = None,
) -> WaitingAnalysis:
    """Compute the act-now versus wait trade-off for one event.

    Parameters
    ----------
    belief:
        Distribution over the MDP's risk grid, from the Layer B forecaster.
    time_to_tca_days:
        Current time until closest approach.
    next_cdm_days:
        Predicted time until the next CDM. Taken from the forecaster's arrival
        head; falls back to the corpus median gap when unavailable.
    chance_constraint_tau:
        Treat the operator's risk threshold as a *chance constraint* rather
        than a constraint on the expectation: refuse to accept the risk when
        ``P(final risk >= threshold) >= tau``.

        This matters far more than it sounds. Expected collision probability
        under a bimodal belief is dominated by the floor mass, because roughly
        four events in five decay to nothing. A forecast saying "85% chance
        this is harmless, 15% chance it lands at 1e-5" has an expectation of
        about 1.5e-6 -- and against a 1e-6 threshold that is a marginal call,
        even though the operator is being told there is a one-in-seven chance
        of an event they have declared unacceptable.

        Averaging over that is also not what an operator means. "I will not
        accept more than 1e-4 residual probability" is a statement about the
        outcome, not about its average over the model's own uncertainty.
        Reading it as a chance constraint is both closer to the words and
        markedly safer; expected cost still chooses among the actions that
        satisfy it.

        ``None`` keeps the pure expected-cost behaviour.
    """
    belief = np.asarray(belief, dtype=float)
    total = belief.sum()
    if total <= 0:
        raise ValueError("belief distribution has no mass")
    belief = belief / total

    grid = solution.grid
    probabilities = grid.probabilities()
    threshold = action_threshold if action_threshold is not None else profile.risk_threshold

    collision_probability_now = float(belief @ probabilities)

    # Three distinct situations, and collapsing any two of them is a bug:
    #   None / NaN -> the arrival time is unknown, fall back to the corpus median
    #   +inf       -> no further message is coming at all; waiting is not an option
    #   a number   -> use it
    if next_cdm_days is None or (
        isinstance(next_cdm_days, float) and np.isnan(next_cdm_days)
    ):
        next_cdm_days = transition.mean_gap_days
    next_cdm_days = float(max(float(next_cdm_days), 0.0))

    deadline = solution.decision_deadline_days
    hours_until_deadline = max(time_to_tca_days - deadline, 0.0) * 24.0

    lead_time_days = profile.minimum_lead_time_hours / 24.0
    burn_lead_now = max(time_to_tca_days - lead_time_days, 0.0)
    burn_lead_later = max(time_to_tca_days - next_cdm_days - lead_time_days, 0.0)

    delta_v_now = (
        required_delta_v_m_s(nominal_displacement_km, burn_lead_now)
        if burn_lead_now > 0
        else float("inf")
    )
    delta_v_later = (
        required_delta_v_m_s(nominal_displacement_km, burn_lead_later)
        if burn_lead_later > 0
        else float("inf")
    )

    arrives_in_time = (time_to_tca_days - next_cdm_days) >= deadline

    # How many further messages are expected before the decision deadline.
    # This sets how far the belief must be propagated to describe the *final*
    # risk, which is the common yardstick both branches are measured against.
    usable_days = max(time_to_tca_days - deadline, 0.0)
    n_messages_remaining = (
        int(np.floor(usable_days / next_cdm_days)) if next_cdm_days > 0 else 0
    )

    kernel = transition.matrix
    final_kernel = kernel_power(transition, max(n_messages_remaining, 0))
    final_belief = belief @ final_kernel

    collision_cost = cost_model.collision_cost()

    def action_costs(delta_v: float) -> np.ndarray:
        """Cost of each action as a function of the realised final risk."""
        accept = probabilities * collision_cost
        if np.isfinite(delta_v) and delta_v <= profile.remaining:
            # The burn's own cost does not depend on the realised risk, so it
            # factors out of the per-bin loop entirely.
            manoeuvre = (
                cost_model.manoeuvre_cost(delta_v)
                + probabilities * RESIDUAL_RISK_FRACTION * collision_cost
            )
        else:
            manoeuvre = np.full(grid.n, np.inf)
        escalate = cost_model.analyst_cost + accept
        return np.vstack([accept, manoeuvre, escalate])

    # --- Cost of deciding now: commit to one action under the final-risk
    # distribution we currently believe in.
    costs_now = action_costs(delta_v_now)
    expected_now = costs_now @ final_belief
    cost_now = float(expected_now.min())

    cost_accept_now = float(expected_now[0])
    cost_manoeuvre_now = float(expected_now[1])
    cost_escalate_now = float(expected_now[2])

    # --- Cost of waiting: see the next message, then commit.
    if not arrives_in_time or n_messages_remaining < 1:
        # Waiting forfeits the ability to act at all, so the only outcome left
        # is accepting whatever risk the event turns out to carry.
        cost_wait = float(final_belief @ (probabilities * cost_model.collision_cost()))
    else:
        # Distribution over what the next message will report.
        observation = belief @ kernel
        # Given that report, the remaining propagation to the final risk.
        posterior_kernel = kernel_power(transition, n_messages_remaining - 1)

        costs_later = action_costs(delta_v_later)
        # For each possible observation j, the best action once it is known.
        # This is the expectation of a minimum rather than the minimum of an
        # expectation, and that ordering is the entire value of information.
        per_observation = (costs_later @ posterior_kernel.T).min(axis=0)
        cost_wait = float(observation @ per_observation)

    # Clamped at zero, and the clamp is a statement about the mathematics
    # rather than a convenience. `cost_now` is the minimum of an expectation and
    # `cost_wait` the expectation of a minimum over the same distribution, so by
    # concavity the difference cannot be negative: seeing the next message can
    # never make you worse off before its costs are charged.
    #
    # It can, however, be *exactly* zero -- whenever no observation would change
    # the chosen action, which is the common case for an event sitting orders of
    # magnitude below the operator's threshold. There the two branches evaluate
    # the same arithmetic, and whether the last bit comes out positive, negative
    # or zero is a property of the platform's floating point, not of the
    # decision. Leaving that unclamped let a value like -6.8e-21 reach the card,
    # where it would render as a negative value of information.
    value_of_waiting = max(cost_now - cost_wait, 0.0)

    # Probability the event settles below the operator's action threshold on
    # its own: the "it resolves by itself" number on the card.
    resolves = float(final_belief[probabilities < threshold].sum())

    # --- Choose the recommendation --------------------------------------
    stage = int(np.argmin(np.abs(solution.stages_days - time_to_tca_days)))
    policy_view = solution.recommend(belief, stage=stage)

    waiting_available = arrives_in_time and hours_until_deadline > 0
    escalation_reason: str | None = None

    # Probability the event lands at or above the operator's declared
    # threshold, under the belief propagated to closest approach.
    probability_above_threshold = float(final_belief[probabilities >= threshold].sum())
    constraint_binds = (
        chance_constraint_tau is not None
        and probability_above_threshold >= chance_constraint_tau
    )

    def best_committing_action() -> str:
        """The better of the two actions that actually resolve the event.

        Accepting the risk is represented by manoeuvring being too expensive to
        justify, so the choice here is between burning and handing the event to
        a human.
        """
        nonlocal escalation_reason
        if constraint_binds:
            # Accepting the risk is not an admissible action: the operator has
            # said so. Choose the cheaper way of not accepting it.
            if np.isfinite(cost_manoeuvre_now) and cost_manoeuvre_now <= cost_escalate_now:
                return "manoeuvre"
            escalation_reason = (
                "unaffordable_burn"
                if not np.isfinite(cost_manoeuvre_now)
                else "burn_costs_more_than_the_risk"
            )
            return "escalate"
        if cost_manoeuvre_now <= min(cost_escalate_now, cost_accept_now):
            return "manoeuvre"
        if cost_escalate_now < cost_accept_now:
            escalation_reason = "burn_costs_more_than_the_risk"
            return "escalate"
        # Accepting the risk is cheapest, so the correct action is to take no
        # action. The policy expresses that as "wait" -- ride the event out --
        # and it stays "wait" even when no further message is coming.
        #
        # Escalating here instead would be actively harmful: on this corpus
        # roughly four events in five are harmless at the final message, so
        # routing them to a human escalates 85% of the alert stream and hands
        # the operator back exactly the unmanageable queue the system exists to
        # remove. Escalation is the abstention gate's job, triggered by the
        # model being out of its depth, not by the risk being negligible.
        return "wait"

    if not waiting_available:
        # No further information is coming, or the deadline has passed. The
        # decision has to be made now on what we already know.
        recommendation = best_committing_action()
    elif value_of_waiting > 0 and not constraint_binds:
        recommendation = "wait"
    else:
        # Waiting is still physically possible but is not worth what it costs.
        recommendation = policy_view["action"]
        if recommendation == Action.NAMES[Action.WAIT]:
            recommendation = best_committing_action()
        elif recommendation == "escalate":
            escalation_reason = "policy"

    if recommendation != "escalate":
        escalation_reason = None

    rationale = _build_rationale(
        recommendation=recommendation,
        escalation_reason=escalation_reason,
        collision_probability_now=collision_probability_now,
        next_cdm_days=next_cdm_days,
        hours_until_deadline=hours_until_deadline,
        delta_v_now=delta_v_now,
        resolves=resolves,
        value_of_waiting=value_of_waiting,
        arrives_in_time=arrives_in_time,
        threshold=threshold,
    )

    return WaitingAnalysis(
        recommendation=recommendation,
        value_of_waiting=float(value_of_waiting),
        cost_now=cost_now,
        cost_if_wait=cost_wait,
        decision_deadline_days=deadline,
        hours_until_deadline=float(hours_until_deadline),
        next_cdm_expected_days=next_cdm_days,
        next_cdm_arrives_before_deadline=bool(arrives_in_time),
        probability_resolves_itself=resolves,
        delta_v_if_act_now_m_s=float(delta_v_now),
        delta_v_if_act_later_m_s=float(delta_v_later),
        collision_probability_now=collision_probability_now,
        action_threshold=threshold,
        escalation_reason=escalation_reason,
        rationale=rationale,
    )


ESCALATION_RATIONALE = {
    "unaffordable_burn": (
        "No burn that clears your threshold fits inside the propellant and the "
        "time remaining, so this needs a human to weigh options the engine has "
        "run out of."
    ),
    "burn_costs_more_than_the_risk": (
        "A burn is available and affordable, but priced against your remaining "
        "propellant it costs more than the risk it would remove, so the engine "
        "will not spend it on your behalf. On a better-fuelled spacecraft this "
        "same event would be manoeuvred."
    ),
    "policy": (
        "The solved policy escalates from this belief state: neither burning "
        "nor accepting is clearly right at this risk and this budget."
    ),
    "out_of_distribution": (
        "This event sits outside the range the model was trained on, so its "
        "confidence here is not trustworthy."
    ),
}


def _build_rationale(
    *,
    recommendation: str,
    collision_probability_now: float,
    next_cdm_days: float,
    hours_until_deadline: float,
    delta_v_now: float,
    resolves: float,
    value_of_waiting: float,
    arrives_in_time: bool,
    threshold: float,
    escalation_reason: str | None = None,
    detail: str | None = None,
) -> str:
    """Plain-language justification. No jargon the operator has to decode."""
    # This is the *forecast* probability of the final risk, which is a
    # different quantity from the probability of the geometry as it stands
    # today. Labelling both "collision probability" would put two different
    # numbers under one name on the same card.
    probability_text = f"{collision_probability_now:.2e}"
    deadline_text = _format_hours(hours_until_deadline)
    next_text = _format_hours(next_cdm_days * 24.0)

    if recommendation == "wait":
        return (
            f"Wait. Forecast collision probability at closest approach is "
            f"{probability_text}. "
            f"The next conjunction message is expected in approximately {next_text}, "
            f"and your decision deadline is {deadline_text} away, so the message "
            f"arrives while you can still act on it. There is a "
            f"{resolves * 100:.0f} percent chance the event falls below your "
            f"{threshold:.0e} threshold on its own. Acting now would cost "
            f"{format_delta_v(delta_v_now)} for information you are about "
            f"to receive for free."
        )

    if recommendation == "manoeuvre":
        if not arrives_in_time:
            return (
                f"Manoeuvre. Forecast collision probability at closest approach is "
                f"{probability_text}. "
                f"The next message is not expected for another {next_text}, which is "
                f"past your decision deadline {deadline_text} from now. Waiting would "
                f"forfeit the ability to act at all. The burn costs "
                f"{format_delta_v(delta_v_now)}."
            )
        return (
            f"Manoeuvre. Forecast collision probability at closest approach is "
            f"{probability_text}, high "
            f"enough that the expected cost of the risk exceeds the "
            f"{format_delta_v(delta_v_now)} the burn costs. Waiting would save "
            f"an expected {abs(value_of_waiting):.2e} at best, which does not cover "
            f"the additional propellant a later burn would need. Decision deadline is "
            f"{deadline_text} away."
        )

    # Name the reason that actually bound. Defaulting to the
    # out-of-distribution wording regardless -- which is what this did
    # originally -- puts a false explanation on the one surface whose entire
    # purpose is legibility: it told operators the model was out of its depth
    # when the real driver was the propellant shadow price, which is a
    # different problem with a different fix.
    cause = ESCALATION_RATIONALE.get(
        escalation_reason or "policy", ESCALATION_RATIONALE["policy"]
    )
    if detail:
        cause = f"{cause} Specifically: {detail}."
    return (
        f"Escalate to a human analyst. Forecast collision probability at closest "
        f"approach is {probability_text}. {cause} Decision deadline is "
        f"{deadline_text} away and the next message is expected in {next_text}."
    )
