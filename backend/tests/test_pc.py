"""Tests for the probability-of-collision implementation.

This is the layer that must not be wrong. A subtly incorrect Pc would produce
a demo that looks perfect and is meaningless, so every claim here is checked
either against a closed form or against an independent sampler.
"""

from __future__ import annotations

import numpy as np
import pytest

from kavach.astro.frames import encounter_plane_basis, project_to_encounter_plane
from kavach.astro.pc import (
    collision_probability,
    pc_alfriend_akella,
    pc_foster_2d,
    pc_monte_carlo,
    principal_axes,
)


class TestEncounterPlane:
    def test_basis_is_orthonormal_and_perpendicular_to_relative_velocity(self):
        v_rel = np.array([1.2, -7.4, 3.1])
        r_rel = np.array([0.4, 0.02, -0.9])
        basis = encounter_plane_basis(v_rel, r_rel)

        assert basis.shape == (2, 3)
        np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(basis @ v_rel, np.zeros(2), atol=1e-10)

    def test_miss_vector_lies_along_first_axis(self):
        """The basis is built so the projected miss has a zero second component."""
        v_rel = np.array([0.0, 7.5, 0.0])
        r_rel = np.array([0.3, 1000.0, 0.4])
        cov = np.eye(3) * 1e-4

        miss_2d, _ = project_to_encounter_plane(r_rel, v_rel, cov)
        assert miss_2d[0] > 0.0
        assert abs(miss_2d[1]) < 1e-12

    def test_head_on_geometry_does_not_degenerate(self):
        """A miss vector parallel to the relative velocity must still work."""
        v_rel = np.array([0.0, 0.0, 5.0])
        r_rel = np.array([0.0, 0.0, 10.0])
        basis = encounter_plane_basis(v_rel, r_rel)
        np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(basis @ v_rel, np.zeros(2), atol=1e-12)


class TestFosterAgainstClosedForm:
    """For an isotropic covariance centred on the origin the integral is exact."""

    @pytest.mark.parametrize("sigma", [0.05, 0.2, 1.0])
    @pytest.mark.parametrize("hbr", [0.005, 0.02, 0.1])
    def test_zero_miss_isotropic_matches_rayleigh(self, sigma, hbr):
        # P(|v| <= R) for 2D isotropic N(0, sigma^2 I) is 1 - exp(-R^2/(2 sigma^2)).
        expected = 1.0 - np.exp(-(hbr**2) / (2.0 * sigma**2))
        computed = pc_foster_2d(sigma, sigma, 0.0, 0.0, hbr)
        assert computed == pytest.approx(expected, rel=1e-6)

    def test_probability_grows_with_hard_body_radius(self):
        values = [pc_foster_2d(0.3, 0.15, 0.4, 0.0, hbr) for hbr in (0.001, 0.01, 0.05, 0.2)]
        assert all(a < b for a, b in zip(values, values[1:], strict=False))

    def test_probability_falls_as_miss_distance_grows(self):
        values = [pc_foster_2d(0.3, 0.15, miss, 0.0, 0.02) for miss in (0.0, 0.3, 0.9, 2.0)]
        assert all(a > b for a, b in zip(values, values[1:], strict=False))

    def test_zero_hard_body_radius_is_zero_probability(self):
        assert pc_foster_2d(0.3, 0.2, 0.1, 0.0, 0.0) == 0.0

    def test_quadrature_is_converged(self):
        """Doubling the quadrature resolution must not move the answer."""
        args = (0.25, 0.11, 0.33, 0.07, 0.03)
        coarse = pc_foster_2d(*args, n_radial=48, n_angular=96)
        fine = pc_foster_2d(*args, n_radial=192, n_angular=384)
        assert coarse == pytest.approx(fine, rel=1e-8)


class TestPrincipalAxes:
    def test_diagonalisation_preserves_the_quadratic_form(self):
        cov = np.array([[0.09, 0.02], [0.02, 0.04]])
        miss = np.array([0.3, -0.1])
        sigma_x, sigma_y, x_m, y_m = principal_axes(cov, miss)

        assert sigma_x >= sigma_y
        # Mahalanobis distance is invariant under the rotation.
        expected = float(miss @ np.linalg.inv(cov) @ miss)
        rotated = (x_m / sigma_x) ** 2 + (y_m / sigma_y) ** 2
        assert rotated == pytest.approx(expected, rel=1e-10)

    def test_near_singular_covariance_does_not_explode(self):
        cov = np.array([[1e-6, 0.0], [0.0, 1e-22]])
        sigma_x, sigma_y, _, _ = principal_axes(cov, np.array([0.001, 0.0]))
        assert np.isfinite(sigma_x) and np.isfinite(sigma_y)
        assert sigma_y > 0.0


class TestMonteCarloCrossCheck:
    """The independent estimator must agree with the analytic integral."""

    @pytest.mark.parametrize(
        "miss_km,sigma_km,hbr_km",
        [
            (0.5, 0.4, 0.02),
            (0.2, 0.3, 0.05),
            (1.0, 0.8, 0.03),
            (0.05, 0.2, 0.01),
        ],
    )
    def test_foster_agrees_with_monte_carlo(self, miss_km, sigma_km, hbr_km):
        v_rel = np.array([0.0, 12.5, 0.0])
        r_rel = np.array([miss_km, 0.0, 0.0])
        cov = np.diag([sigma_km**2, (3.0 * sigma_km) ** 2, (0.6 * sigma_km) ** 2])

        result = collision_probability(
            r_rel, v_rel, cov, hbr_km, monte_carlo_samples=400_000
        )
        assert result.monte_carlo is not None
        assert result.agrees_with_monte_carlo(), (
            f"analytic {result.value:.3e} vs "
            f"monte carlo {result.monte_carlo:.3e} "
            f"+/- {result.monte_carlo_stderr:.3e}"
        )

    def test_rotated_geometry_agrees(self):
        """A geometry with correlated covariance and an oblique velocity."""
        rng = np.random.default_rng(7)
        rotation, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        cov = rotation @ np.diag([0.16, 0.9, 0.05]) @ rotation.T
        v_rel = rotation @ np.array([1.0, 9.0, -2.0])
        r_rel = rotation @ np.array([0.35, 0.0, 0.12])

        result = collision_probability(r_rel, v_rel, cov, 0.03, monte_carlo_samples=400_000)
        assert result.agrees_with_monte_carlo(), (
            f"analytic {result.value:.3e} vs monte carlo {result.monte_carlo:.3e}"
        )

    def test_monte_carlo_is_invariant_to_relative_velocity_magnitude(self):
        """Only the direction of the relative velocity enters the model."""
        cov = np.diag([0.09, 0.25, 0.04])
        r_rel = np.array([0.3, 0.0, 0.1])
        slow, _ = pc_monte_carlo(r_rel, np.array([0.0, 1.0, 0.0]), cov, 0.02, 200_000)
        fast, _ = pc_monte_carlo(r_rel, np.array([0.0, 40.0, 0.0]), cov, 0.02, 200_000)
        assert slow == pytest.approx(fast, abs=3e-4)


class TestAlfriendAkella:
    def test_series_matches_quadrature_in_the_small_hbr_regime(self):
        """Where the series is valid it should track the reference closely."""
        sigma_x, sigma_y, x_m, y_m = 0.4, 0.25, 0.3, 0.1
        for hbr in (0.001, 0.005, 0.01):
            series = pc_alfriend_akella(sigma_x, sigma_y, x_m, y_m, hbr)
            reference = pc_foster_2d(sigma_x, sigma_y, x_m, y_m, hbr)
            assert series == pytest.approx(reference, rel=1e-3), f"hbr={hbr}"

    def test_series_reduces_to_the_leading_order_term(self):
        """For a tiny disc the probability is density times area."""
        sigma_x, sigma_y, x_m, y_m, hbr = 0.5, 0.3, 0.2, 0.05, 1e-4
        density = np.exp(-0.5 * ((x_m / sigma_x) ** 2 + (y_m / sigma_y) ** 2)) / (
            2 * np.pi * sigma_x * sigma_y
        )
        expected = density * np.pi * hbr**2
        assert pc_alfriend_akella(sigma_x, sigma_y, x_m, y_m, hbr) == pytest.approx(
            expected, rel=1e-6
        )


class TestPcResultReporting:
    def test_geometry_fields_are_populated(self):
        v_rel = np.array([0.0, 10.0, 0.0])
        r_rel = np.array([0.4, 0.0, 0.3])
        cov = np.diag([0.04, 0.09, 0.01])
        result = collision_probability(r_rel, v_rel, cov, 0.02)

        assert result.miss_distance_km == pytest.approx(0.5)
        assert result.projected_miss_km == pytest.approx(0.5)
        assert result.sigma_x_km >= result.sigma_y_km
        assert result.mahalanobis > 0.0

    def test_unknown_method_is_rejected(self):
        with pytest.raises(ValueError, match="unknown method"):
            collision_probability(
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 7.0, 0.0]),
                np.eye(3) * 0.01,
                0.01,
                method="wishful_thinking",
            )
