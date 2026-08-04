"""Reference-frame utilities shared by the screening and solver layers.

Everything in KAVACH is expressed in one of three frames:

``ECI``
    Earth-centred inertial (TEME as produced by SGP4). Positions in km,
    velocities in km/s. This is the frame the propagator speaks.

``RTN``
    Radial / along-track (transverse) / cross-track (normal), centred on the
    primary spacecraft. This is the frame an operator thinks in, and the frame
    in which CDM covariances are published (CCSDS 508.0-B-1).

``ENCOUNTER``
    The 2D plane perpendicular to the relative velocity at closest approach.
    This is where the collision-probability integral lives.

The conversions here are pure numpy and carry no astropy dependency so that
they stay cheap enough to run inside the all-pairs screening loop.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "rtn_basis",
    "eci_to_rtn_matrix",
    "rotate_covariance",
    "encounter_plane_basis",
    "project_to_encounter_plane",
]


def rtn_basis(r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """Return the RTN basis vectors as rows of a 3x3 matrix.

    Row 0 is radial (along the position vector), row 1 is transverse
    (in-track, completing the right-handed set), row 2 is normal (along the
    orbital angular momentum).

    Note that the transverse axis is only parallel to the velocity for a
    circular orbit; for an eccentric orbit it is ``N x R``, which is the
    CCSDS convention.
    """
    r_eci = np.asarray(r_eci, dtype=float)
    v_eci = np.asarray(v_eci, dtype=float)

    r_norm = np.linalg.norm(r_eci)
    if r_norm == 0.0:
        raise ValueError("position vector has zero magnitude")
    radial = r_eci / r_norm

    h = np.cross(r_eci, v_eci)
    h_norm = np.linalg.norm(h)
    if h_norm == 0.0:
        raise ValueError("degenerate orbit: position and velocity are parallel")
    normal = h / h_norm

    transverse = np.cross(normal, radial)
    return np.vstack((radial, transverse, normal))


def eci_to_rtn_matrix(r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """Rotation matrix ``M`` such that ``x_rtn = M @ x_eci``."""
    return rtn_basis(r_eci, v_eci)


def rotate_covariance(cov: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Apply a similarity transform ``R C R^T`` to a covariance matrix."""
    cov = np.asarray(cov, dtype=float)
    rotation = np.asarray(rotation, dtype=float)
    return rotation @ cov @ rotation.T


def encounter_plane_basis(v_rel: np.ndarray, r_rel: np.ndarray) -> np.ndarray:
    """Build the 2D encounter-plane basis for a conjunction.

    The encounter plane is perpendicular to the relative velocity. Its first
    axis is aligned with the in-plane component of the relative position, so
    the projected miss vector always has a non-negative first component and a
    (numerically) zero second component. That choice is arbitrary but makes
    the projected geometry easy to sanity-check by eye.

    Returns a ``(2, 3)`` matrix whose rows are the two in-plane basis vectors.
    """
    v_rel = np.asarray(v_rel, dtype=float)
    r_rel = np.asarray(r_rel, dtype=float)

    v_norm = np.linalg.norm(v_rel)
    if v_norm == 0.0:
        raise ValueError("relative velocity is zero; encounter plane is undefined")
    out_of_plane = v_rel / v_norm

    # In-plane component of the relative position.
    in_plane = r_rel - np.dot(r_rel, out_of_plane) * out_of_plane
    in_plane_norm = np.linalg.norm(in_plane)

    if in_plane_norm < 1e-12:
        # Head-on geometry: the miss vector is (almost) parallel to the
        # relative velocity, so any in-plane direction is as good as another.
        # Pick one deterministically off the least-aligned coordinate axis.
        seed = np.eye(3)[int(np.argmin(np.abs(out_of_plane)))]
        axis_1 = seed - np.dot(seed, out_of_plane) * out_of_plane
        axis_1 /= np.linalg.norm(axis_1)
    else:
        axis_1 = in_plane / in_plane_norm

    axis_2 = np.cross(out_of_plane, axis_1)
    return np.vstack((axis_1, axis_2))


def project_to_encounter_plane(
    r_rel: np.ndarray,
    v_rel: np.ndarray,
    cov_combined: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a 3D conjunction geometry onto the 2D encounter plane.

    Parameters
    ----------
    r_rel, v_rel:
        Relative position (km) and velocity (km/s) of the secondary with
        respect to the primary at closest approach, in a common frame.
    cov_combined:
        The 3x3 combined position covariance (km^2) in that same frame, i.e.
        the sum of the primary and secondary position covariances. Summing is
        valid because the two objects' state errors are independent.

    Returns
    -------
    (miss_2d, cov_2d):
        The projected miss vector (km, shape ``(2,)``) and the projected
        covariance (km^2, shape ``(2, 2)``).
    """
    basis = encounter_plane_basis(v_rel, r_rel)
    miss_2d = basis @ np.asarray(r_rel, dtype=float)
    cov_2d = rotate_covariance(np.asarray(cov_combined, dtype=float), basis)
    return miss_2d, cov_2d
