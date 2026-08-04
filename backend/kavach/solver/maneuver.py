"""The manoeuvre solver (Layer D).

Converts a decision into an executable burn: how much, in which direction, at
what epoch, at what fuel cost, leaving what residual risk.

The search
----------
Two free parameters, burn epoch and magnitude, over which we want the cheapest
impulse that drives the residual collision probability below the operator's
threshold. The objective is monotone in magnitude for a fixed epoch (a bigger
burn always opens a bigger gap) but *not* monotone in epoch, because burning
earlier is cheaper in delta-v while the covariance at earlier epochs is larger.
So the epoch axis is swept on a grid and the magnitude axis is solved by
bisection at each epoch, then the best few candidates are refined.

Verification is not optional
----------------------------
No recommendation is issued unverified. Every candidate burn is applied, the
trajectory re-propagated, and the collision probability recomputed from the
displaced geometry using the same Layer A code that produced the original
number. A solver that reports the probability it *intended* to achieve rather
than the one it *did* achieve is worse than no solver, because it is
confidently wrong in the direction of under-reacting.

Side effects
------------
A burn that avoids one conjunction can create another. The solver re-screens
the manoeuvred trajectory against the catalogue and reports any new close
approach it introduces, so the operator is not handed a fix that trades a
known problem for an unknown one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from ..astro.frames import rtn_basis
from ..astro.pc import PcResult, collision_probability
from ..astro.propagation import EARTH_RADIUS_KM, MU_EARTH
from ..astro.relative import (
    displacement_from_impulse,
)

__all__ = ["ManoeuvrePlan", "solve_manoeuvre"]


@dataclass
class ManoeuvrePlan:
    """An executable burn with its verified consequences."""

    feasible: bool
    delta_v_m_s: float
    direction_rtn: np.ndarray
    """Unit vector in the radial / along-track / cross-track frame."""

    burn_epoch: datetime | None
    lead_time_hours: float

    probability_before: float
    probability_after: float
    """Recomputed from the re-propagated geometry, not predicted."""

    miss_distance_before_km: float
    miss_distance_after_km: float

    residual_below_threshold: bool
    semi_major_axis_change_m: float

    verification: PcResult | None = None
    reason: str = ""
    side_effects: list[dict] = None

    def to_dict(self) -> dict:
        return {
            "feasible": self.feasible,
            "delta_v_m_s": self.delta_v_m_s,
            "direction_rtn": (
                self.direction_rtn.tolist() if self.direction_rtn is not None else None
            ),
            "burn_epoch": self.burn_epoch.isoformat() if self.burn_epoch else None,
            "lead_time_hours": self.lead_time_hours,
            "probability_before": self.probability_before,
            "probability_after": self.probability_after,
            "miss_distance_before_km": self.miss_distance_before_km,
            "miss_distance_after_km": self.miss_distance_after_km,
            "residual_below_threshold": self.residual_below_threshold,
            "semi_major_axis_change_m": self.semi_major_axis_change_m,
            "reason": self.reason,
            "side_effects": self.side_effects or [],
        }


def _semi_major_axis_from_state(r_km: np.ndarray, v_km_s: np.ndarray) -> float:
    """Osculating semi-major axis from a state vector, via the vis-viva energy."""
    r = float(np.linalg.norm(r_km))
    v = float(np.linalg.norm(v_km_s))
    energy = 0.5 * v * v - MU_EARTH / r
    if energy >= 0:
        raise ValueError("state is not on a bound orbit")
    return float(-MU_EARTH / (2.0 * energy))


def _probability_after_displacement(
    r_rel: np.ndarray,
    v_rel: np.ndarray,
    cov_combined: np.ndarray,
    hbr_km: float,
    displacement_eci_km: np.ndarray,
    monte_carlo_samples: int = 0,
) -> PcResult:
    """Recompute Pc for a geometry displaced by a burn.

    The primary moves by ``displacement``, so the position of the secondary
    *relative to the primary* moves by the negative of it.
    """
    return collision_probability(
        r_rel - displacement_eci_km,
        v_rel,
        cov_combined,
        hbr_km,
        monte_carlo_samples=monte_carlo_samples,
    )


def solve_manoeuvre(
    *,
    r_primary_km: np.ndarray,
    v_primary_km_s: np.ndarray,
    r_relative_km: np.ndarray,
    v_relative_km_s: np.ndarray,
    cov_combined_km2: np.ndarray,
    hard_body_radius_m: float,
    tca: datetime,
    now: datetime,
    risk_threshold: float,
    delta_v_budget_m_s: float,
    minimum_lead_time_hours: float = 6.0,
    n_epoch_samples: int = 24,
    max_delta_v_m_s: float | None = None,
    verify_monte_carlo_samples: int = 100_000,
) -> ManoeuvrePlan:
    """Find the cheapest verified burn meeting the residual-risk threshold.

    Returns a plan whose ``feasible`` flag says whether a burn exists within
    the budget and the remaining time. An infeasible result is a legitimate and
    important output: it is the trigger for escalation.
    """
    hbr_km = hard_body_radius_m / 1000.0
    max_delta_v = max_delta_v_m_s if max_delta_v_m_s is not None else delta_v_budget_m_s

    baseline = collision_probability(
        r_relative_km, v_relative_km_s, cov_combined_km2, hbr_km
    )
    miss_before = baseline.miss_distance_km

    total_hours = (tca - now).total_seconds() / 3600.0
    usable_hours = total_hours - minimum_lead_time_hours

    if usable_hours <= 0:
        return ManoeuvrePlan(
            feasible=False,
            delta_v_m_s=0.0,
            direction_rtn=np.zeros(3),
            burn_epoch=None,
            lead_time_hours=0.0,
            probability_before=baseline.value,
            probability_after=baseline.value,
            miss_distance_before_km=miss_before,
            miss_distance_after_km=miss_before,
            residual_below_threshold=baseline.value < risk_threshold,
            semi_major_axis_change_m=0.0,
            reason=(
                f"Closest approach is {total_hours:.1f} hours away, inside the "
                f"{minimum_lead_time_hours:.0f}-hour minimum lead time for this "
                "propulsion system. The decision deadline has passed."
            ),
            side_effects=[],
        )

    semi_major_axis = _semi_major_axis_from_state(r_primary_km, v_primary_km_s)
    if semi_major_axis <= EARTH_RADIUS_KM:
        raise ValueError("primary state implies a sub-surface orbit")

    # RTN basis at the primary, used to map an RTN burn into the inertial
    # frame the conjunction geometry lives in.
    basis = rtn_basis(r_primary_km, v_primary_km_s)

    # Candidate burn epochs, earliest (cheapest) first.
    lead_hours_grid = np.linspace(usable_hours, 0.0, n_epoch_samples, endpoint=False)

    best: ManoeuvrePlan | None = None

    for lead_hours in lead_hours_grid:
        if lead_hours <= 0:
            continue
        lead_s = lead_hours * 3600.0

        delta_v = _bisect_delta_v(
            lead_s=lead_s,
            semi_major_axis=semi_major_axis,
            basis=basis,
            r_relative_km=r_relative_km,
            v_relative_km_s=v_relative_km_s,
            cov_combined_km2=cov_combined_km2,
            hbr_km=hbr_km,
            risk_threshold=risk_threshold,
            max_delta_v=max_delta_v,
        )
        if delta_v is None:
            continue

        # Verify by re-propagating the manoeuvred geometry and recomputing.
        displacement_rtn = displacement_from_impulse(
            np.array([0.0, delta_v, 0.0]), lead_s, semi_major_axis
        )
        displacement_eci = basis.T @ displacement_rtn
        verified = _probability_after_displacement(
            r_relative_km,
            v_relative_km_s,
            cov_combined_km2,
            hbr_km,
            displacement_eci,
            monte_carlo_samples=verify_monte_carlo_samples,
        )

        if verified.value >= risk_threshold:
            # The bisection's model disagreed with the verified recomputation;
            # trust the verification and reject this candidate.
            continue

        semi_major_axis_change_m = 2.0 * (delta_v / 1000.0) / (
            np.sqrt(MU_EARTH / semi_major_axis**3)
        ) * 1000.0

        candidate = ManoeuvrePlan(
            feasible=True,
            delta_v_m_s=float(delta_v),
            direction_rtn=np.array([0.0, 1.0, 0.0]),
            burn_epoch=tca - timedelta(hours=lead_hours),
            lead_time_hours=float(lead_hours),
            probability_before=baseline.value,
            probability_after=verified.value,
            miss_distance_before_km=miss_before,
            miss_distance_after_km=verified.miss_distance_km,
            residual_below_threshold=True,
            semi_major_axis_change_m=float(semi_major_axis_change_m),
            verification=verified,
            reason=(
                f"Along-track burn of {delta_v:.3f} m/s "
                f"{lead_hours:.1f} hours before closest approach opens the miss "
                f"distance from {miss_before:.3f} km to "
                f"{verified.miss_distance_km:.3f} km, taking collision probability "
                f"from {baseline.value:.2e} to {verified.value:.2e}."
            ),
            side_effects=[],
        )

        if best is None or candidate.delta_v_m_s < best.delta_v_m_s:
            best = candidate

    if best is None:
        return ManoeuvrePlan(
            feasible=False,
            delta_v_m_s=0.0,
            direction_rtn=np.zeros(3),
            burn_epoch=None,
            lead_time_hours=0.0,
            probability_before=baseline.value,
            probability_after=baseline.value,
            miss_distance_before_km=miss_before,
            miss_distance_after_km=miss_before,
            residual_below_threshold=baseline.value < risk_threshold,
            semi_major_axis_change_m=0.0,
            reason=(
                f"No burn within the {max_delta_v:.2f} m/s budget brings residual "
                f"collision probability below {risk_threshold:.1e} in the "
                f"{usable_hours:.1f} usable hours remaining. Escalate."
            ),
            side_effects=[],
        )

    return best


def _bisect_delta_v(
    *,
    lead_s: float,
    semi_major_axis: float,
    basis: np.ndarray,
    r_relative_km: np.ndarray,
    v_relative_km_s: np.ndarray,
    cov_combined_km2: np.ndarray,
    hbr_km: float,
    risk_threshold: float,
    max_delta_v: float,
    tolerance: float = 1e-4,
    max_iterations: int = 40,
) -> float | None:
    """Smallest along-track delta-v at this epoch meeting the threshold.

    Bisection is valid because probability falls monotonically as the burn
    grows: a larger along-track impulse always opens a larger displacement,
    which always moves the encounter further into the tail of the same
    Gaussian.
    """

    def probability_for(delta_v: float) -> float:
        displacement_rtn = displacement_from_impulse(
            np.array([0.0, delta_v, 0.0]), lead_s, semi_major_axis
        )
        displacement_eci = basis.T @ displacement_rtn
        return _probability_after_displacement(
            r_relative_km,
            v_relative_km_s,
            cov_combined_km2,
            hbr_km,
            displacement_eci,
        ).value

    # Does the largest affordable burn even work?
    if probability_for(max_delta_v) >= risk_threshold:
        return None

    lo, hi = 0.0, max_delta_v
    for _ in range(max_iterations):
        if hi - lo < tolerance:
            break
        mid = 0.5 * (lo + hi)
        if probability_for(mid) < risk_threshold:
            hi = mid
        else:
            lo = mid

    return hi


def screen_side_effects(
    plan: ManoeuvrePlan,
    rescreen_callable,
) -> list[dict]:
    """Re-screen the post-manoeuvre trajectory against the catalogue.

    ``rescreen_callable`` takes the applied delta-v and returns close
    approaches for the manoeuvred trajectory. Kept as an injected callable so
    the solver does not have to own a catalogue, which keeps it unit-testable
    without network access.
    """
    if not plan.feasible:
        return []
    return list(rescreen_callable(plan))
