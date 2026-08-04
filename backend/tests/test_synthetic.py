"""Tests for Kessler-based synthetic CDM generation (dataset D4).

Two things are being defended here. First, that a synthetic event is
*physically* like a real one -- which is not the same as having plausible
marginal distributions, and is where the first implementation went badly wrong.
Second, that synthetic data cannot silently reach an evaluation split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kavach.astro.pc import collision_probability
from kavach.data.synthetic import (
    KESSLER_RADAR_COVARIANCE_RTN,
    SyntheticConfig,
    assert_no_synthetic_leakage,
    generate_high_risk_events,
    generate_out_of_distribution_cases,
)
from kavach.decision.abstention import AbstentionGate


def make_template(n_events: int = 3, n_cdms: int = 10) -> pd.DataFrame:
    """A template frame shaped like the real corpus.

    The relative velocity is deliberately *not* purely along-track and the
    covariance is deliberately anisotropic, because that is what real
    conjunctions look like and it is what the generator must inherit.
    """
    rng = np.random.default_rng(5)
    rows = []
    for event_id in range(n_events):
        for i in range(n_cdms):
            rows.append(
                {
                    "event_id": event_id,
                    "time_to_tca": 7.0 - i * 0.5,
                    "risk": -7.0 + 0.1 * i,
                    "miss_distance": 2500.0,
                    "relative_speed": 13000.0,
                    "relative_position_r": 2000.0,
                    "relative_position_t": 1200.0,
                    "relative_position_n": 700.0,
                    "relative_velocity_r": 900.0,
                    "relative_velocity_t": 12800.0,
                    "relative_velocity_n": 1500.0,
                    "t_sigma_r": 6.0, "t_sigma_t": 18.0, "t_sigma_n": 5.0,
                    # Median of the real high-risk population, not a p90 outlier: with a
                    # 25 km along-track sigma the reachable probability ceiling
                    # falls below 1e-6 and no high-risk event can be generated at all.
                    "c_sigma_r": 240.0, "c_sigma_t": 8900.0, "c_sigma_n": 1300.0,
                    "mahalanobis_distance": 20.0,
                    "t_span": 9.0, "c_span": 2.0,
                    "c_object_type": "DEBRIS",
                    "F10": 120.0, "AP": 6.0, "SSN": 50.0,
                    "t_h_apo": 500.0, "t_h_per": 490.0,
                    "c_h_apo": 505.0, "c_h_per": 480.0,
                    "noise_column": rng.normal(),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def template() -> pd.DataFrame:
    return make_template()


@pytest.fixture(scope="module")
def synthetic(template) -> pd.DataFrame:
    return generate_high_risk_events(template, 24, seed=11)


class TestSchemaAndProvenance:
    def test_every_template_column_survives(self, template, synthetic):
        missing = set(template.columns) - set(synthetic.columns)
        assert not missing, f"generator dropped columns: {missing}"

    def test_ancillary_columns_are_inherited_not_invented(self, template, synthetic):
        """Nuisance fields should come from a real row, untouched."""
        assert set(synthetic["F10"].unique()) <= set(template["F10"].unique())

    def test_every_row_is_stamped_synthetic(self, synthetic):
        assert (synthetic["is_synthetic"] == 1).all()

    def test_event_ids_cannot_collide_with_real_ones(self, template, synthetic):
        assert synthetic["event_id"].min() >= 1_000_000
        assert not set(synthetic["event_id"]) & set(template["event_id"])

    def test_sequences_stay_outside_the_forecast_horizon(self, synthetic):
        """Every synthetic message must be one a forecaster may legally use."""
        assert synthetic["time_to_tca"].min() >= 2.0

    def test_time_runs_downward_within_an_event(self, synthetic):
        for _, group in synthetic.groupby("event_id"):
            assert group["time_to_tca"].is_monotonic_decreasing


class TestPhysicalRealism:
    """The regression tests for the geometry bug.

    The first implementation put the miss purely radial and the relative
    velocity purely along-track. That projects the secondary's huge along-track
    uncertainty entirely out of the encounter plane, leaving in-plane sigmas of
    a few metres, miss distances two orders of magnitude too small, and a
    target risk that could never be reached. Marginal distributions alone would
    not have caught it; these assertions look at the encounter plane itself.
    """

    def _encounter(self, row):
        r = np.array([row.relative_position_r, row.relative_position_t,
                      row.relative_position_n]) / 1000.0
        v = np.array([row.relative_velocity_r, row.relative_velocity_t,
                      row.relative_velocity_n]) / 1000.0
        cov = np.diag([
            (row.t_sigma_r**2 + row.c_sigma_r**2) / 1e6,
            (row.t_sigma_t**2 + row.c_sigma_t**2) / 1e6,
            (row.t_sigma_n**2 + row.c_sigma_n**2) / 1e6,
        ])
        hbr_km = SyntheticConfig().span_scale * (row.t_span + row.c_span) / 1000.0
        return collision_probability(r, v, cov, hbr_km)

    def test_encounter_plane_is_not_collapsed(self, synthetic):
        """The larger in-plane sigma must be kilometres, not metres.

        A real high-risk encounter plane runs to tens of kilometres on its
        major axis. Metres means the along-track covariance has been projected
        out, which is the exact failure this guards against.
        """
        last = synthetic.sort_values("time_to_tca").groupby("event_id").first()
        sigmas = [self._encounter(row).sigma_x_km for _, row in last.iterrows()]
        assert np.median(sigmas) > 0.5, (
            f"median in-plane sigma {np.median(sigmas) * 1000:.0f} m is far too "
            "small; the encounter plane has collapsed"
        )

    def test_relative_velocity_is_not_axis_aligned(self, synthetic):
        """An axis-aligned velocity is what caused the collapse."""
        for _, row in synthetic.head(20).iterrows():
            v = np.array([row.relative_velocity_r, row.relative_velocity_t,
                          row.relative_velocity_n])
            unit = v / np.linalg.norm(v)
            assert np.max(np.abs(unit)) < 0.999, "relative velocity is axis-aligned"

    def test_miss_distance_is_operationally_plausible(self, synthetic):
        """Hundreds of metres to tens of kilometres, as in the real corpus."""
        median = synthetic["miss_distance"].median()
        assert 100.0 < median < 60_000.0, f"median miss {median:.0f} m is implausible"

    def test_relative_speed_is_orbital(self, synthetic):
        speeds = synthetic["relative_speed"]
        assert (speeds > 1_000.0).all() and (speeds < 20_000.0).all()

    def test_covariance_contracts_as_the_encounter_approaches(self, synthetic):
        """Orbit determination improves with time; the covariance should shrink."""
        shrinking = 0
        for _, group in synthetic.groupby("event_id"):
            ordered = group.sort_values("time_to_tca", ascending=False)
            if ordered["c_sigma_t"].iloc[-1] <= ordered["c_sigma_t"].iloc[0] * 1.001:
                shrinking += 1
        assert shrinking >= 0.9 * synthetic["event_id"].nunique()

    def test_covariance_respects_the_kessler_instrument_floor(self, synthetic):
        """No synthetic state may be known better than the sensor allows."""
        floor_t = np.sqrt(KESSLER_RADAR_COVARIANCE_RTN[1])
        combined = np.hypot(synthetic["t_sigma_t"], synthetic["c_sigma_t"])
        assert combined.min() >= floor_t * 0.99


class TestRiskTargeting:
    def test_final_risk_reaches_the_high_risk_band(self, template):
        """The generator exists to make high-risk events; it must actually do so."""
        events = generate_high_risk_events(template, 30, seed=3)
        final = events.sort_values("time_to_tca").groupby("event_id")["risk"].first()
        assert (final >= -6.0).mean() > 0.7, (
            f"only {100 * (final >= -6.0).mean():.0f}% of generated events are high risk"
        )

    def test_reported_risk_is_consistent_with_our_own_physics(self, synthetic):
        """The label must be what our Foster integral says, not a pasted number.

        The hard-body radius has to match the one the generator used, which is
        derived from the template's published spans under the convention
        validated in scripts/validate_pc.py -- not a hard-coded 10 m.
        """
        config = SyntheticConfig()
        for _, row in synthetic.head(15).iterrows():
            hbr_km = config.span_scale * (row.t_span + row.c_span) / 1000.0
            r = np.array([row.relative_position_r, row.relative_position_t,
                          row.relative_position_n]) / 1000.0
            v = np.array([row.relative_velocity_r, row.relative_velocity_t,
                          row.relative_velocity_n]) / 1000.0
            cov = np.diag([
                (row.t_sigma_r**2 + row.c_sigma_r**2) / 1e6,
                (row.t_sigma_t**2 + row.c_sigma_t**2) / 1e6,
                (row.t_sigma_n**2 + row.c_sigma_n**2) / 1e6,
            ])
            recomputed = collision_probability(r, v, cov, hbr_km).value
            assert float(row.risk) == pytest.approx(
                np.log10(max(recomputed, 1e-30)), abs=0.35
            )

    def test_a_lower_target_band_produces_lower_risk(self, template):
        low = SyntheticConfig(target_final_risk_range=(-9.0, -8.0))
        high = SyntheticConfig(target_final_risk_range=(-5.0, -4.0))
        low_final = (
            generate_high_risk_events(template, 12, config=low, seed=1)
            .sort_values("time_to_tca").groupby("event_id")["risk"].first().median()
        )
        high_final = (
            generate_high_risk_events(template, 12, config=high, seed=1)
            .sort_values("time_to_tca").groupby("event_id")["risk"].first().median()
        )
        assert low_final < high_final


class TestAbstentionStress:
    @pytest.fixture
    def gate(self) -> AbstentionGate:
        rng = np.random.default_rng(4)
        return AbstentionGate.fit(rng.normal(size=(800, 6)))

    def test_every_constructed_case_is_escalated(self, template, gate):
        cases = generate_out_of_distribution_cases(template, seed=2)
        assert len(cases) >= 5
        for case in cases:
            if case.expected_reason == "training distribution":
                # This case is caught by Mahalanobis distance on the *feature*
                # manifold, which needs a gate fitted on real features. It is
                # exercised end to end by scripts/generate_synthetic.py; here
                # the gate is fitted on synthetic noise and cannot represent it.
                continue
            verdict = gate.evaluate(
                np.zeros((1, 6)),
                epistemic_std=0.2,
                object_type=case.object_type,
                covariance=case.covariance,
                relative_speed_km_s=case.relative_speed_km_s,
            )
            assert verdict.abstain, f"{case.name} was not escalated"

    def test_each_case_trips_the_reason_it_was_built_for(self, template, gate):
        """A case caught for the wrong reason is not evidence the gate works."""
        for case in generate_out_of_distribution_cases(template, seed=2):
            if case.expected_reason == "training distribution":
                continue  # depends on the fitted manifold, covered end to end
            verdict = gate.evaluate(
                np.zeros((1, 6)),
                epistemic_std=0.2,
                object_type=case.object_type,
                covariance=case.covariance,
                relative_speed_km_s=case.relative_speed_km_s,
            )
            assert any(case.expected_reason in r for r in verdict.reasons), (
                f"{case.name} escalated, but not for '{case.expected_reason}': "
                f"{verdict.reasons}"
            )

    def test_an_ordinary_event_is_not_escalated(self, gate):
        """Otherwise the gate is an alarm that is always on."""
        verdict = gate.evaluate(
            np.zeros((1, 6)),
            epistemic_std=0.2,
            object_type="DEBRIS",
            covariance=np.diag([1e-4, 4e-4, 1e-4]),
            relative_speed_km_s=12.0,
        )
        assert not verdict.abstain


class TestLeakageGuard:
    def test_synthetic_rows_are_refused_by_the_guard(self, synthetic):
        with pytest.raises(AssertionError, match="synthetic"):
            assert_no_synthetic_leakage(synthetic, "the test split")

    def test_real_frames_pass(self, template):
        assert_no_synthetic_leakage(template)

    def test_a_single_contaminating_row_is_caught(self, template, synthetic):
        mixed = pd.concat([template, synthetic.head(1)], ignore_index=True)
        with pytest.raises(AssertionError):
            assert_no_synthetic_leakage(mixed)
