"""Probability of collision.

Layer A of the KAVACH architecture. This module implements the Foster 2D
encounter-plane method with the Alfriend-Akella principal-axis formulation,
plus an independent Monte Carlo estimator used to cross-check every analytic
value the system produces.

The short version of the physics
--------------------------------
At closest approach the two objects' position errors are independent Gaussians,
so their difference is Gaussian with covariance ``C_p + C_s``. Over the few
seconds that matter, both objects move in near-straight lines at a relative
speed of several km/s while the covariance barely changes. That justifies
collapsing the 3D problem onto the plane perpendicular to the relative velocity
(the *encounter plane*) and integrating a 2D Gaussian over a disc whose radius
is the combined hard-body radius:

    Pc = INT INT_{|v| <= HBR} N(v; mu, C_2d) dv

Foster [8] introduced this reduction; Alfriend and Akella [9] showed it is
cleanest evaluated in the principal axes of ``C_2d``, where the covariance is
diagonal and the integral admits a fast series expansion. Both are implemented
here, and both are checked against Monte Carlo in the test suite.

References
----------
[8]  Foster & Estes, "A parametric analysis of orbital debris collision
     probability and maneuver rate for space vehicles", NASA JSC, 1992.
[9]  Akella & Alfriend, "Probability of collision between space objects",
     Journal of Guidance, Control and Dynamics, 2000.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .frames import project_to_encounter_plane

__all__ = [
    "PcResult",
    "principal_axes",
    "pc_foster_2d",
    "pc_alfriend_akella",
    "pc_monte_carlo",
    "collision_probability",
]

# Below this the 2D covariance is treated as degenerate. Real CDM covariances
# are many orders of magnitude larger; hitting this means something upstream
# produced a rank-deficient matrix.
_MIN_VARIANCE_KM2 = 1e-18


@dataclass(frozen=True)
class PcResult:
    """A collision-probability evaluation with its cross-check."""

    value: float
    """Probability of collision from the analytic Foster 2D integral."""

    method: str
    """Which analytic path produced ``value``."""

    miss_distance_km: float
    """Norm of the 3D relative position at closest approach."""

    projected_miss_km: float
    """Norm of the miss vector projected into the encounter plane."""

    sigma_x_km: float
    """Larger principal standard deviation in the encounter plane."""

    sigma_y_km: float
    """Smaller principal standard deviation in the encounter plane."""

    mahalanobis: float
    """Miss distance in units of the combined covariance."""

    miss_x_km: float = 0.0
    """Miss vector along the major principal axis of the encounter plane."""

    miss_y_km: float = 0.0
    """Miss vector along the minor principal axis."""

    monte_carlo: float | None = None
    """Independent Monte Carlo estimate, when one was requested."""

    monte_carlo_stderr: float | None = None
    """Standard error of the Monte Carlo estimate."""

    def agrees_with_monte_carlo(self, n_sigma: float = 4.0) -> bool:
        """Whether the analytic and sampled values are statistically consistent.

        A ``True`` here is the check that keeps Layer A honest: if the Foster
        integral and the sampler disagree, one of them is wrong and no
        recommendation should be issued from either.
        """
        if self.monte_carlo is None or self.monte_carlo_stderr is None:
            return True
        # Monte Carlo cannot resolve probabilities far below its resolution
        # floor, so only compare when it actually saw hits.
        if self.monte_carlo == 0.0:
            return self.value < 1e-5
        tolerance = n_sigma * self.monte_carlo_stderr + 0.05 * self.monte_carlo
        return abs(self.value - self.monte_carlo) <= tolerance


def principal_axes(cov_2d: np.ndarray, miss_2d: np.ndarray) -> tuple[float, float, float, float]:
    """Rotate a 2D encounter geometry into the principal axes of its covariance.

    This is the Alfriend-Akella step. In the rotated frame the covariance is
    diagonal, which decouples the two integration directions.

    Returns ``(sigma_x, sigma_y, x_m, y_m)`` with ``sigma_x >= sigma_y``.
    """
    cov_2d = np.asarray(cov_2d, dtype=float)
    # Symmetrise: CDM-derived covariances are occasionally a hair asymmetric
    # from round-tripping through text, and eigh assumes symmetry.
    cov_2d = 0.5 * (cov_2d + cov_2d.T)

    eigenvalues, eigenvectors = np.linalg.eigh(cov_2d)
    # eigh returns ascending order; we want the major axis first.
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Clip away negative eigenvalues from round-off on near-singular matrices.
    eigenvalues = np.clip(eigenvalues, _MIN_VARIANCE_KM2, None)

    miss_rotated = eigenvectors.T @ np.asarray(miss_2d, dtype=float)
    sigma_x = float(np.sqrt(eigenvalues[0]))
    sigma_y = float(np.sqrt(eigenvalues[1]))
    return sigma_x, sigma_y, float(miss_rotated[0]), float(miss_rotated[1])


def pc_foster_2d(
    sigma_x: float,
    sigma_y: float,
    x_m: float,
    y_m: float,
    hbr: float,
    n_radial: int = 96,
    n_angular: int = 192,
) -> float:
    """Evaluate the Foster 2D integral by Gauss-Legendre quadrature.

    Integrates the encounter-plane Gaussian over the hard-body disc in polar
    coordinates centred on the disc. Quadrature rather than a series expansion
    is the reference implementation here because it stays accurate in the
    regime the series struggles with, namely a hard-body radius comparable to
    or larger than the covariance.

    All lengths in km. Returns a probability in [0, 1].
    """
    if hbr <= 0.0:
        return 0.0
    sigma_x = max(float(sigma_x), np.sqrt(_MIN_VARIANCE_KM2))
    sigma_y = max(float(sigma_y), np.sqrt(_MIN_VARIANCE_KM2))

    # Gauss-Legendre nodes on the radial direction, mapped from [-1, 1] to
    # [0, hbr]; the trapezoid rule is exact enough on the periodic angular
    # direction and cheaper.
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(n_radial)
    radii = 0.5 * hbr * (gl_nodes + 1.0)
    radial_weights = 0.5 * hbr * gl_weights

    theta = np.linspace(0.0, 2.0 * np.pi, n_angular, endpoint=False)
    d_theta = 2.0 * np.pi / n_angular

    r_grid = radii[:, None]
    x = r_grid * np.cos(theta)[None, :] - x_m
    y = r_grid * np.sin(theta)[None, :] - y_m

    exponent = -0.5 * ((x / sigma_x) ** 2 + (y / sigma_y) ** 2)
    integrand = np.exp(exponent) * r_grid

    integral = float(np.sum(radial_weights[:, None] * integrand) * d_theta)
    return float(np.clip(integral / (2.0 * np.pi * sigma_x * sigma_y), 0.0, 1.0))


def pc_alfriend_akella(
    sigma_x: float,
    sigma_y: float,
    x_m: float,
    y_m: float,
    hbr: float,
    n_terms: int = 12,
) -> float:
    """Alfriend-Akella series approximation to the same integral.

    Valid when the hard-body radius is small relative to the covariance, which
    is the operational regime for the conjunctions in our corpus: hard-body
    radii are metres while position uncertainties are hundreds of metres to
    kilometres. Retained as a fast path and as a second opinion on
    :func:`pc_foster_2d`.

    The expansion factors the Gaussian into its value at the disc centre times
    a correction, then integrates the correction over the disc term by term.
    The term linear in the miss vector is dropped: its angular average over the
    disc vanishes, so it contributes only at second order in ``hbr / sigma``.

    This is an approximation with a domain of validity, not a drop-in
    replacement for the quadrature. It is accurate to better than 0.1% for
    ``hbr <= sigma / 25`` and degrades smoothly beyond that, which is why
    :func:`pc_foster_2d` and not this function is what
    :func:`collision_probability` uses by default.
    """
    if hbr <= 0.0:
        return 0.0
    sigma_x = max(float(sigma_x), np.sqrt(_MIN_VARIANCE_KM2))
    sigma_y = max(float(sigma_y), np.sqrt(_MIN_VARIANCE_KM2))

    inv_var_x = 1.0 / (sigma_x * sigma_x)
    inv_var_y = 1.0 / (sigma_y * sigma_y)

    # Leading exponential: the Gaussian evaluated at the centre of the disc.
    leading = np.exp(-0.5 * (x_m * x_m * inv_var_x + y_m * y_m * inv_var_y))

    # Series in the disc radius. Terms alternate through the moments of the
    # quadratic form over the disc; truncating at n_terms is ample because
    # successive terms fall off factorially for hbr << sigma.
    total = 0.0
    for k in range(n_terms):
        # Angular average of ((r cos t)^2 / sx^2 + (r sin t)^2 / sy^2 - cross
        # terms) raised to the k-th power, integrated radially.
        coefficient = 0.0
        for j in range(k + 1):
            # Binomial split between the two principal directions.
            binom = _binomial(k, j)
            angular = _angular_moment(2 * j, 2 * (k - j))
            coefficient += binom * angular * (inv_var_x**j) * (inv_var_y ** (k - j))
        radial = (hbr ** (2 * k + 2)) / (2 * k + 2)
        total += ((-0.5) ** k / _factorial(k)) * coefficient * radial

    value = leading * total / (2.0 * np.pi * sigma_x * sigma_y)
    return float(np.clip(value, 0.0, 1.0))


def _factorial(n: int) -> float:
    result = 1.0
    for i in range(2, n + 1):
        result *= i
    return result


def _binomial(n: int, k: int) -> float:
    return _factorial(n) / (_factorial(k) * _factorial(n - k))


def _angular_moment(p: int, q: int) -> float:
    """Integral of cos^p(t) sin^q(t) over [0, 2pi], for even p and q."""
    if p % 2 or q % 2:
        return 0.0
    # Uses the beta-function identity for even powers.
    from math import gamma, pi

    return (
        2.0
        * pi
        * gamma((p + 1) / 2)
        * gamma((q + 1) / 2)
        / (gamma((p + q) / 2 + 1) * gamma(0.5) ** 2)
    )


def pc_monte_carlo(
    r_rel: np.ndarray,
    v_rel: np.ndarray,
    cov_combined: np.ndarray,
    hbr: float,
    n_samples: int = 200_000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Independent Monte Carlo estimate of the collision probability.

    Samples the full 3D combined covariance and, for each draw, asks whether
    the *relative trajectory* passes within the hard-body radius. Because the
    encounter is rectilinear over the seconds that matter, the closest approach
    of the sampled trajectory to the origin is just the component of the
    sampled relative position perpendicular to the relative velocity.

    A note on what this does and does not check. Counting samples that sit
    inside the hard-body sphere *at the epoch of closest approach* would be a
    different and much smaller quantity: it asks where the object is at one
    instant rather than whether the paths ever touch. Getting that wrong is an
    easy way to build a cross-check that disagrees with a correct analytic
    value and then "fix" the analytic value to match it.

    What this shares with :func:`pc_foster_2d` is only the rectilinear
    encounter model. It builds no encounter-plane basis and diagonalises no
    covariance, so it independently checks the projection and quadrature
    algebra, which is where the bugs actually live.

    Returns ``(probability, standard_error)``.
    """
    if rng is None:
        rng = np.random.default_rng(0xC0111DE)

    r_rel = np.asarray(r_rel, dtype=float)
    v_rel = np.asarray(v_rel, dtype=float)
    cov = np.asarray(cov_combined, dtype=float)
    cov = 0.5 * (cov + cov.T)

    speed = np.linalg.norm(v_rel)
    if speed == 0.0:
        raise ValueError("relative velocity is zero; the encounter model does not apply")
    direction = v_rel / speed

    # Eigen-decomposition rather than Cholesky: CDM covariances are frequently
    # near-singular and Cholesky will simply refuse them.
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    transform = eigenvectors * np.sqrt(eigenvalues)

    samples = rng.standard_normal((n_samples, 3)) @ transform.T + r_rel

    # Distance of each sampled rectilinear trajectory from the origin.
    along = samples @ direction
    perpendicular_sq = np.einsum("ij,ij->i", samples, samples) - along * along
    hits = int(np.count_nonzero(perpendicular_sq <= hbr * hbr))

    probability = hits / n_samples
    stderr = float(np.sqrt(max(probability * (1.0 - probability), 0.0) / n_samples))
    return float(probability), stderr


def collision_probability(
    r_rel: np.ndarray,
    v_rel: np.ndarray,
    cov_combined: np.ndarray,
    hbr: float,
    *,
    method: str = "foster",
    monte_carlo_samples: int = 0,
    rng: np.random.Generator | None = None,
) -> PcResult:
    """Compute the probability of collision for one conjunction.

    Parameters
    ----------
    r_rel, v_rel:
        Relative position (km) and velocity (km/s) of the secondary with
        respect to the primary at closest approach.
    cov_combined:
        Combined 3x3 position covariance (km^2) in the same frame.
    hbr:
        Combined hard-body radius (km), i.e. the sum of the two objects'
        radii. For the Kelvins corpus this is derived from the published
        object spans.
    method:
        ``"foster"`` for the quadrature reference, ``"alfriend_akella"`` for
        the series approximation.
    monte_carlo_samples:
        If positive, also run the independent sampler and attach the result.

    Returns
    -------
    A :class:`PcResult` carrying the probability, the encounter geometry, and
    the cross-check.
    """
    r_rel = np.asarray(r_rel, dtype=float)
    v_rel = np.asarray(v_rel, dtype=float)

    miss_2d, cov_2d = project_to_encounter_plane(r_rel, v_rel, cov_combined)
    sigma_x, sigma_y, x_m, y_m = principal_axes(cov_2d, miss_2d)

    if method == "foster":
        value = pc_foster_2d(sigma_x, sigma_y, x_m, y_m, hbr)
    elif method == "alfriend_akella":
        value = pc_alfriend_akella(sigma_x, sigma_y, x_m, y_m, hbr)
    else:
        raise ValueError(f"unknown method: {method!r}")

    mc_value: float | None = None
    mc_stderr: float | None = None
    if monte_carlo_samples > 0:
        mc_value, mc_stderr = pc_monte_carlo(
            r_rel, v_rel, cov_combined, hbr, n_samples=monte_carlo_samples, rng=rng
        )

    mahalanobis = float(np.sqrt((x_m / sigma_x) ** 2 + (y_m / sigma_y) ** 2))

    return PcResult(
        value=value,
        method=method,
        miss_distance_km=float(np.linalg.norm(r_rel)),
        projected_miss_km=float(np.linalg.norm(miss_2d)),
        sigma_x_km=sigma_x,
        sigma_y_km=sigma_y,
        mahalanobis=mahalanobis,
        miss_x_km=x_m,
        miss_y_km=y_m,
        monte_carlo=mc_value,
        monte_carlo_stderr=mc_stderr,
    )
