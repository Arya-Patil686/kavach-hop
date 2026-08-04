"""Finite-horizon MDP over the belief state (Layer C).

The decision, stated properly
-----------------------------
An operator holding a conjunction warning is not solving a prediction problem.
They are solving a stopping problem under a budget constraint:

* Every further CDM shrinks the covariance, so **waiting buys information**.
* A burn's effect grows with the time left before closest approach, so
  **waiting costs propellant** -- and eventually the burn stops being possible
  at all.
* Most events resolve on their own, so **acting early usually wastes fuel**.

That is a finite-horizon Markov decision process over the belief about final
risk, and it is small enough to solve *exactly* by backward induction rather
than approximately by reinforcement learning. Exactness matters here for a
reason that is not aesthetic: an operator can be shown why the policy chose
what it chose, and the behaviour is inspectable rather than emergent. A
learned policy that occasionally declines to manoeuvre for reasons nobody can
reconstruct is not deployable.

Why a Markov belief state is legitimate
--------------------------------------
The strength of ESA's naive baseline is itself the evidence: if the most
recent risk value is very nearly a sufficient statistic for the final one,
then CDM sequences approximately satisfy the Markov property. That is exactly
the structure that makes a tractable belief-state formulation well posed, and
it is why we estimate the transition kernel empirically from the corpus rather
than assuming a parametric form.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.kelvins import FORECAST_HORIZON_DAYS, RISK_FLOOR
from .costs import CostModel, SpacecraftProfile, risk_to_probability

__all__ = [
    "Action",
    "RiskGrid",
    "TransitionModel",
    "MDPSolution",
    "solve",
]


class Action:
    """The three things an operator can do about a conjunction."""

    WAIT = 0
    MANOEUVRE = 1
    ESCALATE = 2

    NAMES = {WAIT: "wait", MANOEUVRE: "manoeuvre", ESCALATE: "escalate"}


@dataclass(frozen=True)
class RiskGrid:
    """Discretisation of the belief over final log-risk.

    The floor bin is kept separate and wide because the corpus piles roughly
    four events in five onto exactly ``-30``; treating that spike as just
    another interior bin would smear it across neighbours that are genuinely
    different situations.
    """

    edges: np.ndarray

    @classmethod
    def default(cls, n_bins: int = 40, lo: float = RISK_FLOOR, hi: float = -3.0) -> RiskGrid:
        interior = np.linspace(-12.0, hi, n_bins - 1)
        return cls(edges=np.concatenate([[lo], interior]))

    @property
    def centres(self) -> np.ndarray:
        return self.edges

    @property
    def n(self) -> int:
        return len(self.edges)

    def digitise(self, values: np.ndarray) -> np.ndarray:
        """Map log-risk values onto grid indices (nearest centre)."""
        values = np.asarray(values, dtype=float)
        return np.abs(values[:, None] - self.edges[None, :]).argmin(axis=1)

    def probabilities(self) -> np.ndarray:
        """Collision probability at each grid point."""
        return risk_to_probability(self.edges)


@dataclass
class TransitionModel:
    """Empirical Markov kernel for how risk evolves between messages.

    ``matrix[i, j]`` is the probability that an event currently in risk bin
    ``i`` is reported in bin ``j`` by the next CDM. Estimated by counting
    consecutive CDM pairs across the training corpus.
    """

    grid: RiskGrid
    matrix: np.ndarray
    mean_gap_days: float = 0.5
    counts: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        grid: RiskGrid | None = None,
        *,
        smoothing: float = 0.5,
    ) -> TransitionModel:
        """Estimate the kernel from consecutive CDMs in a training frame.

        Laplace smoothing is applied because many bins are visited only a
        handful of times, and a kernel with hard zeros would make the backward
        induction claim that certain transitions are impossible when it has
        simply never seen them.
        """
        grid = grid or RiskGrid.default()
        frame = frame.sort_values(["event_id", "time_to_tca"], ascending=[True, False])

        risk = frame["risk"].to_numpy(dtype=float)
        event = frame["event_id"].to_numpy()
        ttc = frame["time_to_tca"].to_numpy(dtype=float)

        same_event = event[:-1] == event[1:]
        current = grid.digitise(risk[:-1][same_event])
        following = grid.digitise(risk[1:][same_event])
        gaps = (ttc[:-1] - ttc[1:])[same_event]

        counts = np.zeros((grid.n, grid.n), dtype=float)
        np.add.at(counts, (current, following), 1.0)

        smoothed = counts + smoothing
        matrix = smoothed / smoothed.sum(axis=1, keepdims=True)

        positive_gaps = gaps[gaps > 0]
        mean_gap = float(np.median(positive_gaps)) if positive_gaps.size else 0.5

        return cls(grid=grid, matrix=matrix, mean_gap_days=mean_gap, counts=counts)

    def step(self, belief: np.ndarray) -> np.ndarray:
        """Propagate a belief distribution forward by one message."""
        return belief @ self.matrix


def required_delta_v_m_s(
    displacement_km: float,
    lead_time_days: float,
) -> float:
    """Delta-v for an along-track burn to open a given miss distance.

    An along-track impulse changes the semi-major axis, which produces a
    secular along-track drift. To first order in the Clohessy-Wiltshire
    dynamics the displacement accumulated after a lead time ``T`` is
    ``3 * dv * T``, so the cost of a given displacement falls inversely with
    how early the burn happens.

    This inverse relationship *is* the dilemma the whole system exists to
    resolve: waiting one more day to learn whether the event is real can
    double or triple the price of dealing with it.
    """
    lead_time_s = max(lead_time_days, 1e-6) * 86400.0
    displacement_m = displacement_km * 1000.0
    return displacement_m / (3.0 * lead_time_s)


@dataclass
class MDPSolution:
    """The solved policy and the quantities the interface renders."""

    stages_days: np.ndarray
    """Time-to-closest-approach at each decision stage, descending."""

    values: np.ndarray
    """``(n_stages, n_risk_bins)`` expected cost-to-go under the optimal policy."""

    policy: np.ndarray
    """``(n_stages, n_risk_bins)`` optimal action index."""

    action_values: np.ndarray
    """``(n_stages, n_risk_bins, 3)`` expected cost of each action."""

    grid: RiskGrid
    decision_deadline_days: float
    """Latest stage at which a manoeuvre is still feasible."""

    def recommend(self, belief: np.ndarray, stage: int = 0) -> dict:
        """Read the policy for a belief distribution at a given stage."""
        belief = np.asarray(belief, dtype=float)
        belief = belief / belief.sum()

        costs = belief @ self.action_values[stage]
        best = int(np.argmin(costs))

        return {
            "action": Action.NAMES[best],
            "action_index": best,
            "expected_costs": {
                Action.NAMES[i]: float(costs[i]) for i in range(len(costs))
            },
            "expected_cost": float(costs[best]),
            "decision_deadline_days": self.decision_deadline_days,
            "stage_days": float(self.stages_days[stage]),
        }


def solve(
    transition: TransitionModel,
    profile: SpacecraftProfile,
    cost_model: CostModel,
    *,
    horizon_days: float = 7.0,
    n_stages: int = 24,
    nominal_displacement_km: float = 1.0,
    residual_risk_factor: float = 0.01,
) -> MDPSolution:
    """Solve the finite-horizon MDP by backward induction.

    Parameters
    ----------
    nominal_displacement_km:
        How far the burn must move the spacecraft to make the event safe. Layer
        D solves for this exactly per event; the MDP uses a representative
        value so the policy can be precomputed once per spacecraft.
    residual_risk_factor:
        Fraction of the pre-manoeuvre probability that survives a successful
        burn. A manoeuvre never reduces risk to exactly zero.

    Returns the value function, the policy, and the decision deadline.
    """
    grid = transition.grid
    probabilities = grid.probabilities()

    # Stages run from the screening horizon down to closest approach. The last
    # stage at which a burn can still be committed is set by the propulsion
    # system's lead time, and that is the decision deadline.
    stages = np.linspace(horizon_days, 0.0, n_stages)
    lead_time_days = profile.minimum_lead_time_hours / 24.0

    feasible = stages >= max(lead_time_days, FORECAST_HORIZON_DAYS * 0.0)
    deadline = float(stages[feasible].min()) if feasible.any() else 0.0

    values = np.zeros((n_stages, grid.n), dtype=float)
    policy = np.zeros((n_stages, grid.n), dtype=int)
    action_values = np.zeros((n_stages, grid.n, 3), dtype=float)

    collision_cost = cost_model.collision_cost()

    # --- Terminal stage: closest approach has arrived, nothing left to do.
    values[-1] = probabilities * collision_cost
    policy[-1] = Action.WAIT
    action_values[-1, :, Action.WAIT] = values[-1]
    action_values[-1, :, Action.MANOEUVRE] = np.inf
    action_values[-1, :, Action.ESCALATE] = values[-1] + cost_model.analyst_cost

    # --- Backward induction over the remaining stages.
    for stage in range(n_stages - 2, -1, -1):
        time_left = stages[stage]

        # Cost of manoeuvring now. Burning later costs more delta-v for the
        # same displacement, which is what creates the deadline.
        burn_lead = max(time_left - lead_time_days, 0.0)
        if burn_lead <= 0.0:
            manoeuvre_cost = np.full(grid.n, np.inf)
        else:
            delta_v = required_delta_v_m_s(nominal_displacement_km, burn_lead)
            if delta_v > profile.remaining:
                # The burn is unaffordable, not merely expensive.
                manoeuvre_cost = np.full(grid.n, np.inf)
            else:
                residual = probabilities * residual_risk_factor
                manoeuvre_cost = np.array(
                    [
                        cost_model.expected_cost_of_manoeuvre(delta_v, r)
                        for r in residual
                    ]
                )

        # Cost of waiting: the belief evolves by one message, then we act
        # optimally at the next stage. This expectation over the transition
        # kernel is precisely the value of the information the next CDM brings.
        wait_cost = transition.matrix @ values[stage + 1]

        escalate_cost = cost_model.analyst_cost + probabilities * collision_cost

        action_values[stage, :, Action.WAIT] = wait_cost
        action_values[stage, :, Action.MANOEUVRE] = manoeuvre_cost
        action_values[stage, :, Action.ESCALATE] = escalate_cost

        stacked = np.vstack([wait_cost, manoeuvre_cost, escalate_cost])
        policy[stage] = np.argmin(stacked, axis=0)
        values[stage] = stacked.min(axis=0)

    return MDPSolution(
        stages_days=stages,
        values=values,
        policy=policy,
        action_values=action_values,
        grid=grid,
        decision_deadline_days=deadline,
    )
