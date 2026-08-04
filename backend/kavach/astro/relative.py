"""Relative orbital dynamics for manoeuvre planning (Layer D).

Two complementary models.

**Clohessy-Wiltshire.** The linearised equations of relative motion about a
circular reference orbit, in the local radial / along-track / cross-track
frame. Its state transition matrix maps an impulsive burn directly to the
displacement it produces at closest approach, which is exactly the map the
solver needs to invert.

The linearisation is appropriate here and not merely convenient. Collision
avoidance burns in LEO are of order centimetres to a few metres per second
against orbital velocities of 7.7 km/s, so the relative motion stays deep in
the regime where the linear model is accurate, and it is fast enough to
evaluate inside a search loop over thousands of candidate burns.

**Gauss variational equations.** How an impulse changes the orbital elements.
Used to sanity-check the CW result and to report the semi-major-axis change an
operator will actually see on their orbit, which is the quantity they can
verify against their own ground software.

The dominant effect
-------------------
An along-track impulse changes the semi-major axis, which changes the orbital
period, which accumulates an along-track position error that grows *linearly
with time*. The radial and cross-track responses are bounded and oscillatory.
This is why avoidance burns are along-track dominated, and why acting early is
so much cheaper than acting late: the displacement from a given burn scales
with the lead time, so the delta-v needed for a fixed displacement scales
inversely with it.
"""

from __future__ import annotations

import numpy as np

from .propagation import MU_EARTH

__all__ = [
    "mean_motion",
    "cw_state_transition",
    "displacement_from_impulse",
    "along_track_displacement",
    "delta_v_for_displacement",
    "gauss_semi_major_axis_change",
]


def mean_motion(semi_major_axis_km: float) -> float:
    """Orbital mean motion in rad/s."""
    if semi_major_axis_km <= 0:
        raise ValueError("semi-major axis must be positive")
    return float(np.sqrt(MU_EARTH / semi_major_axis_km**3))


def cw_state_transition(n: float, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Clohessy-Wiltshire state transition submatrices.

    Returns ``(Phi_rr, Phi_rv)``: the blocks mapping initial relative position
    and initial relative velocity to relative position at time ``t``. The
    solver only needs the position rows, since it cares where the spacecraft
    ends up at closest approach, not how fast it is moving through it.

    Frame convention: x radial (outward), y along-track (direction of motion),
    z cross-track (along the orbit normal).
    """
    nt = n * t
    sin_nt, cos_nt = np.sin(nt), np.cos(nt)

    phi_rr = np.array(
        [
            [4.0 - 3.0 * cos_nt, 0.0, 0.0],
            [6.0 * (sin_nt - nt), 1.0, 0.0],
            [0.0, 0.0, cos_nt],
        ]
    )

    if abs(n) < 1e-15:
        raise ValueError("mean motion must be non-zero")

    phi_rv = np.array(
        [
            [sin_nt / n, 2.0 * (1.0 - cos_nt) / n, 0.0],
            [-2.0 * (1.0 - cos_nt) / n, (4.0 * sin_nt - 3.0 * nt) / n, 0.0],
            [0.0, 0.0, sin_nt / n],
        ]
    )

    return phi_rr, phi_rv


def displacement_from_impulse(
    delta_v_rtn_m_s: np.ndarray,
    lead_time_s: float,
    semi_major_axis_km: float,
) -> np.ndarray:
    """Displacement at closest approach produced by an impulsive burn.

    Parameters
    ----------
    delta_v_rtn_m_s:
        Impulse in the radial / along-track / cross-track frame, in m/s.
    lead_time_s:
        Time between the burn and closest approach, in seconds.

    Returns the displacement in **km**, in the same RTN frame.
    """
    n = mean_motion(semi_major_axis_km)
    _, phi_rv = cw_state_transition(n, lead_time_s)
    # Impulse in m/s -> km/s so the result comes out in km.
    delta_v_km_s = np.asarray(delta_v_rtn_m_s, dtype=float) / 1000.0
    return phi_rv @ delta_v_km_s


def along_track_displacement(
    delta_v_m_s: float,
    lead_time_s: float,
    semi_major_axis_km: float,
) -> float:
    """Along-track displacement in km from a purely along-track burn.

    The exact CW expression, not the ``3 * dv * t`` asymptote. They differ by
    a few percent over a single orbit, which matters when the solver is being
    asked to certify that a burn clears a threshold.
    """
    displacement = displacement_from_impulse(
        np.array([0.0, delta_v_m_s, 0.0]), lead_time_s, semi_major_axis_km
    )
    return float(displacement[1])


def delta_v_for_displacement(
    displacement_km: float,
    lead_time_s: float,
    semi_major_axis_km: float,
) -> float:
    """Along-track delta-v needed to achieve a displacement, in m/s.

    Inverts :func:`along_track_displacement`, which is linear in delta-v, so
    the inversion is exact rather than iterative.
    """
    unit_response = along_track_displacement(1.0, lead_time_s, semi_major_axis_km)
    if abs(unit_response) < 1e-15:
        return float("inf")
    return float(abs(displacement_km / unit_response))


def gauss_semi_major_axis_change(
    delta_v_along_track_m_s: float,
    semi_major_axis_km: float,
    eccentricity: float = 0.0,
    true_anomaly_rad: float = 0.0,
) -> float:
    """Change in semi-major axis from a tangential impulse, in km.

    The Gauss variational equation for ``a`` under a tangential perturbation.
    For a near-circular orbit this reduces to the familiar ``da = 2 dv / n``.

    Reported to the operator because semi-major axis is the element their own
    ground software will show changing, which makes the recommendation
    checkable against a tool they already trust.
    """
    n = mean_motion(semi_major_axis_km)
    delta_v_km_s = delta_v_along_track_m_s / 1000.0

    if eccentricity < 1e-6:
        return float(2.0 * delta_v_km_s / n)

    # General form: da/dt = (2 a^2 v / mu) * a_tangential
    p = semi_major_axis_km * (1.0 - eccentricity**2)
    r = p / (1.0 + eccentricity * np.cos(true_anomaly_rad))
    speed = np.sqrt(MU_EARTH * (2.0 / r - 1.0 / semi_major_axis_km))
    return float(2.0 * semi_major_axis_km**2 * speed * delta_v_km_s / MU_EARTH)
