"""Tests for the decision engine (Layer C) and the manoeuvre solver (Layer D).

These assert *behaviour an operator would recognise as correct*, not merely
that the code runs: that waiting stops being recommended as the deadline
approaches, that a depleted propellant budget makes the system more reluctant
to burn, that a burn the solver certifies actually clears the threshold when
the probability is recomputed independently.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from kavach.astro.relative import (
    along_track_displacement,
    delta_v_for_displacement,
)
from kavach.decision import budget
from kavach.decision.abstention import AbstentionGate
from kavach.decision.costs import CostModel, SpacecraftProfile
from kavach.decision.mdp import (
    Action,
    RiskGrid,
    TransitionModel,
    required_delta_v_m_s,
    solve,
)
from kavach.decision.value_of_waiting import analyse
from kavach.solver.maneuver import solve_manoeuvre

EPOCH = datetime(2026, 8, 11, 12, 0, 0, tzinfo=timezone.utc)


def synthetic_corpus(n_events: int = 400, seed: int = 3) -> pd.DataFrame:
    """A small corpus with realistic risk-sequence structure.

    Most events decay toward the floor; a minority escalate. That is the shape
    the transition kernel has to capture.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for event_id in range(n_events):
        n_cdms = rng.integers(4, 14)
        risk = rng.uniform(-12.0, -5.0)
        escalating = rng.random() < 0.15
        for i in range(n_cdms):
            ttc = 7.0 - i * (7.0 / n_cdms)
            drift = rng.normal(0.35 if escalating else -0.45, 0.6)
            risk = float(np.clip(risk + drift, -30.0, -3.0))
            rows.append(
                {"event_id": event_id, "time_to_tca": ttc, "risk": risk}
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def transition() -> TransitionModel:
    return TransitionModel.fit(synthetic_corpus())


@pytest.fixture
def profile() -> SpacecraftProfile:
    return SpacecraftProfile(
        norad_id=99999,
        name="TEST-SAT",
        hard_body_radius_m=5.0,
        delta_v_budget_m_s=30.0,
        risk_threshold=1e-4,
    )


class TestRiskGrid:
    def test_floor_is_the_first_bin(self):
        grid = RiskGrid.default()
        assert grid.edges[0] == pytest.approx(-30.0)

    def test_digitise_maps_to_nearest_centre(self):
        grid = RiskGrid.default()
        indices = grid.digitise(np.array([-30.0, -6.0, -3.0]))
        assert grid.edges[indices[0]] == pytest.approx(-30.0)
        assert grid.edges[indices[2]] == pytest.approx(-3.0)

    def test_probabilities_are_ten_to_the_risk(self):
        grid = RiskGrid.default()
        np.testing.assert_allclose(grid.probabilities(), 10.0**grid.edges)


class TestTransitionModel:
    def test_rows_are_probability_distributions(self, transition):
        np.testing.assert_allclose(transition.matrix.sum(axis=1), 1.0, rtol=1e-10)

    def test_no_transition_is_impossible(self, transition):
        """Smoothing must leave every transition strictly positive."""
        assert np.all(transition.matrix > 0.0)

    def test_stepping_preserves_total_probability(self, transition):
        belief = np.zeros(transition.grid.n)
        belief[10] = 1.0
        assert transition.step(belief).sum() == pytest.approx(1.0)


class TestDeltaVEconomics:
    def test_burning_later_costs_more(self):
        """The central economic fact the whole system turns on."""
        early = required_delta_v_m_s(1.0, lead_time_days=5.0)
        late = required_delta_v_m_s(1.0, lead_time_days=0.5)
        assert late > early
        # Ten times less lead time costs ten times more delta-v.
        assert late / early == pytest.approx(10.0, rel=1e-6)

    def test_cw_displacement_is_linear_in_delta_v(self):
        a = 6795.0
        one = along_track_displacement(1.0, 86400.0, a)
        five = along_track_displacement(5.0, 86400.0, a)
        assert five == pytest.approx(5.0 * one, rel=1e-12)

    def test_cw_matches_the_secular_asymptote(self):
        """Over many orbits the exact CW result approaches 3*dv*t."""
        a = 6795.0
        lead_s = 3 * 86400.0
        exact = abs(along_track_displacement(1.0, lead_s, a))
        asymptote = 3.0 * (1.0 / 1000.0) * lead_s
        assert exact == pytest.approx(asymptote, rel=0.02)

    def test_delta_v_inversion_round_trips(self):
        a = 6795.0
        lead_s = 2 * 86400.0
        required = delta_v_for_displacement(2.0, lead_s, a)
        achieved = abs(along_track_displacement(required, lead_s, a))
        assert achieved == pytest.approx(2.0, rel=1e-9)


class TestBudgetCoupling:
    def test_shadow_price_rises_as_propellant_depletes(self, profile):
        cost_model = CostModel()
        full = budget.shadow_price(budget.build_state(profile), cost_model)

        depleted = SpacecraftProfile(
            norad_id=profile.norad_id,
            delta_v_budget_m_s=30.0,
            delta_v_remaining_m_s=8.0,
        )
        low = budget.shadow_price(budget.build_state(depleted), cost_model)
        assert low > full

    def test_disposal_reserve_is_ring_fenced(self, profile):
        state = budget.build_state(profile)
        assert state.available_m_s < state.remaining_m_s
        assert state.reserved_for_disposal_m_s > 0

    def test_depletion_projection_flags_an_unsustainable_policy(self):
        state = budget.BudgetState(
            remaining_m_s=20.0,
            reserved_for_disposal_m_s=7.5,
            expected_remaining_events=4.0,
            months_remaining=24.0,
        )
        projection = budget.project_depletion(
            state, mean_delta_v_per_manoeuvre_m_s=2.0, manoeuvres_per_year=6.0
        )
        assert not projection["survives_mission"]
        assert projection["months_until_depleted"] < 24.0
        assert projection["shortfall_months"] > 0

    def test_saved_delta_v_converts_to_mission_months(self, profile):
        months = budget.months_of_life_from_delta_v(
            2.0, profile, station_keeping_m_s_per_year=4.0
        )
        assert months == pytest.approx(6.0)


class TestMDP:
    def test_value_function_has_the_right_shape(self, transition, profile):
        solution = solve(transition, profile, CostModel(), n_stages=12)
        assert solution.values.shape == (12, transition.grid.n)
        assert solution.policy.shape == (12, transition.grid.n)

    def test_cost_to_go_increases_with_risk(self, transition, profile):
        """A worse belief must never be cheaper."""
        solution = solve(transition, profile, CostModel(), n_stages=12)
        terminal = solution.values[-1]
        assert np.all(np.diff(terminal) >= -1e-12)

    def test_manoeuvre_is_impossible_at_closest_approach(self, transition, profile):
        solution = solve(transition, profile, CostModel(), n_stages=12)
        assert np.all(~np.isfinite(solution.action_values[-1, :, Action.MANOEUVRE]))

    def test_high_risk_near_the_deadline_triggers_action(self, transition, profile):
        """Close to the deadline, waiting on a dangerous event must stop being optimal.

        Note this is deliberately asserted *near the deadline* and not early.
        Early on, waiting is usually correct even at high risk, because a burn
        deferred by one message costs barely more delta-v while the message
        may well resolve the event for free. A system that manoeuvred
        immediately on every high-risk belief would be the fixed-threshold
        policy this project exists to beat.
        """
        solution = solve(transition, profile, CostModel(), n_stages=16)
        worst_bin = transition.grid.n - 1
        late_stage = solution.values.shape[0] - 2
        assert solution.policy[late_stage, worst_bin] != Action.WAIT

    def test_decision_deadline_is_positive_and_within_horizon(self, transition, profile):
        solution = solve(transition, profile, CostModel(), horizon_days=7.0, n_stages=16)
        assert 0.0 <= solution.decision_deadline_days <= 7.0

    def test_electric_propulsion_moves_the_deadline_earlier(self, transition):
        chemical = SpacecraftProfile(norad_id=1, propulsion_type="chemical")
        electric = SpacecraftProfile(norad_id=2, propulsion_type="electric")
        cost_model = CostModel()

        chemical_solution = solve(transition, chemical, cost_model, n_stages=24)
        electric_solution = solve(transition, electric, cost_model, n_stages=24)
        assert (
            electric_solution.decision_deadline_days
            >= chemical_solution.decision_deadline_days
        )


class TestValueOfWaiting:
    def _belief(self, transition, risk: float, sigma: float | None = None) -> np.ndarray:
        """A point mass by default, or a Gaussian when a width is given.

        Width matters for value of information: a point mass concentrated well
        below the threshold cannot produce an observation that changes the
        action, so its EVSI is identically zero.
        """
        if sigma is None:
            belief = np.zeros(transition.grid.n)
            belief[transition.grid.digitise(np.array([risk]))[0]] = 1.0
            return belief
        centres = transition.grid.centres
        weights = np.exp(-0.5 * ((centres - risk) / sigma) ** 2)
        return weights / weights.sum()

    def test_low_risk_far_out_recommends_waiting(self, transition, profile):
        solution = solve(transition, profile, CostModel(), n_stages=24)
        result = analyse(
            self._belief(transition, -9.0),
            time_to_tca_days=5.0,
            solution=solution,
            transition=transition,
            profile=profile,
            cost_model=CostModel(),
            next_cdm_days=0.5,
        )
        assert result.recommendation == "wait"
        # Non-negative, not strictly positive. This belief sits at 1e-9 against
        # a 1e-4 threshold, so no report the next message could carry would
        # change the chosen action, and the information is therefore worth
        # exactly nothing. Both branches evaluate the same arithmetic and the
        # difference is at the last bit: positive on one platform, exactly zero
        # on another. Asserting `> 0` was asserting a floating-point accident,
        # and it passed on macOS while failing CI on Linux.
        assert result.value_of_waiting >= 0
        assert "Wait." in result.rationale

    def test_information_is_worth_something_when_it_could_change_the_action(
        self, transition, profile
    ):
        """The claim the previous test was supposed to be making.

        Value of information is only positive where some report the next
        message could carry would lead to a different action. A belief far
        below the threshold has no such report, so its EVSI is exactly zero and
        asserting otherwise tests the platform's rounding.

        This belief is wide and sits near the threshold, so the next message
        genuinely discriminates, and the EVSI comes out around 4e-5 -- nine
        orders of magnitude above the 1e-20 dust the old assertion was reading.
        """
        solution = solve(transition, profile, CostModel(), n_stages=24)
        result = analyse(
            self._belief(transition, -3.0, sigma=3.0),
            time_to_tca_days=2.0,
            solution=solution,
            transition=transition,
            profile=profile,
            cost_model=CostModel(),
            next_cdm_days=0.5,
        )
        assert result.value_of_waiting > 1e-9, (
            "a broad belief straddling the threshold should make the next "
            "message worth waiting for"
        )

    def test_waiting_is_refused_when_the_message_arrives_too_late(
        self, transition, profile
    ):
        solution = solve(transition, profile, CostModel(), n_stages=24)
        result = analyse(
            self._belief(transition, -4.0),
            time_to_tca_days=0.5,
            solution=solution,
            transition=transition,
            profile=profile,
            cost_model=CostModel(),
            next_cdm_days=3.0,
        )
        assert not result.next_cdm_arrives_before_deadline
        assert result.recommendation != "wait"

    def test_acting_later_costs_more_delta_v(self, transition, profile):
        solution = solve(transition, profile, CostModel(), n_stages=24)
        result = analyse(
            self._belief(transition, -5.0),
            time_to_tca_days=4.0,
            solution=solution,
            transition=transition,
            profile=profile,
            cost_model=CostModel(),
            next_cdm_days=1.0,
        )
        assert result.delta_v_if_act_later_m_s > result.delta_v_if_act_now_m_s

    def test_rationale_is_populated_and_human_readable(self, transition, profile):
        solution = solve(transition, profile, CostModel(), n_stages=24)
        result = analyse(
            self._belief(transition, -7.0),
            time_to_tca_days=3.0,
            solution=solution,
            transition=transition,
            profile=profile,
            cost_model=CostModel(),
            next_cdm_days=0.5,
        )
        assert len(result.rationale) > 80
        assert "probability" in result.rationale.lower()
        # No unrendered format specifiers or numpy repr leaking into the card.
        assert "{" not in result.rationale
        assert "array(" not in result.rationale

    def test_empty_belief_is_rejected(self, transition, profile):
        solution = solve(transition, profile, CostModel(), n_stages=12)
        with pytest.raises(ValueError, match="no mass"):
            analyse(
                np.zeros(transition.grid.n),
                time_to_tca_days=3.0,
                solution=solution,
                transition=transition,
                profile=profile,
                cost_model=CostModel(),
            )


class TestEscalationIsExplainedByItsActualCause:
    """The card must name the reason that bound, not a plausible-sounding one.

    Escalation has genuinely different causes that call for different operator
    responses. A cost-driven escalation says "your propellant budget cannot
    justify this burn" -- fix the budget, or accept the risk knowingly. An
    out-of-distribution escalation says "the model does not recognise this
    event" -- do not trust any number on the card. Printing the second
    explanation for the first, which is what this originally did, is a false
    statement on the one surface whose whole purpose is legibility.
    """

    def _belief(self, transition, risk: float) -> np.ndarray:
        belief = np.zeros(transition.grid.n)
        belief[transition.grid.digitise(np.array([risk]))[0]] = 1.0
        return belief

    def _analyse(self, transition, profile, **kwargs):
        cost_model = CostModel.from_profile(profile)
        solution = solve(transition, profile, cost_model, n_stages=24)
        return analyse(
            self._belief(transition, kwargs.pop("risk", -4.0)),
            time_to_tca_days=kwargs.pop("time_to_tca_days", 3.0),
            solution=solution,
            transition=transition,
            profile=profile,
            cost_model=cost_model,
            next_cdm_days=kwargs.pop("next_cdm_days", 0.5),
            chance_constraint_tau=kwargs.pop("chance_constraint_tau", 0.04),
            **kwargs,
        )

    def test_cost_driven_escalation_does_not_claim_the_model_is_out_of_its_depth(
        self, transition
    ):
        """The regression, on a configuration that genuinely escalates on cost.

        Close to closest approach a burn has to be large to achieve the same
        displacement, so it costs more than the risk it removes and the engine
        escalates on economics with the abstention gate entirely silent. The
        card used to explain that by saying the model was out of its depth.
        """
        poor = SpacecraftProfile(
            norad_id=1, delta_v_budget_m_s=3.0, risk_threshold=1e-6,
        )
        result = self._analyse(transition, poor, risk=-5.0, time_to_tca_days=0.4)

        assert result.recommendation == "escalate"
        assert result.escalation_reason == "burn_costs_more_than_the_risk"
        assert "outside the range the model was trained on" not in result.rationale
        assert "costs more than the risk" in result.rationale
        # And it should point at the lever that would change the answer.
        assert "propellant" in result.rationale

    def test_out_of_distribution_escalation_says_so_explicitly(self, transition, profile):
        result = self._analyse(transition, profile)
        result.escalate_because(
            "out_of_distribution", detail="ensemble members disagree substantially"
        )

        assert result.recommendation == "escalate"
        assert "outside the range the model was trained on" in result.rationale
        assert "ensemble members disagree" in result.rationale

    def test_the_two_causes_produce_different_text(self, transition, profile):
        """The point of the whole exercise: they must not read the same."""
        cost = self._analyse(transition, profile)
        cost.escalate_because("burn_costs_more_than_the_risk")
        ood = self._analyse(transition, profile)
        ood.escalate_because("out_of_distribution")

        assert cost.rationale != ood.rationale
        assert "costs more than the risk" in cost.rationale
        assert "outside the range" in ood.rationale
        # And neither may borrow the other's explanation.
        assert "outside the range" not in cost.rationale
        assert "costs more than the risk" not in ood.rationale

    def test_an_unaffordable_burn_is_named_as_such(self, transition, profile):
        result = self._analyse(transition, profile)
        result.escalate_because("unaffordable_burn", detail="budget exhausted")

        assert "propellant and the time remaining" in result.rationale
        assert "budget exhausted" in result.rationale
        assert "outside the range" not in result.rationale

    def test_overriding_also_replaces_the_previous_recommendation_text(
        self, transition, profile
    ):
        """A card headed 'Escalate' must not carry a paragraph beginning 'Wait.'"""
        result = self._analyse(transition, profile, risk=-9.0)
        if result.recommendation == "wait":
            assert result.rationale.startswith("Wait.")
        result.escalate_because("out_of_distribution")
        assert not result.rationale.startswith("Wait.")
        assert result.rationale.startswith("Escalate")

    def test_a_non_escalating_decision_carries_no_escalation_reason(
        self, transition, profile
    ):
        result = self._analyse(transition, profile, risk=-12.0, time_to_tca_days=5.0)
        if result.recommendation != "escalate":
            assert result.escalation_reason is None


class TestAbstentionGate:
    @pytest.fixture
    def gate(self) -> AbstentionGate:
        rng = np.random.default_rng(11)
        features = rng.normal(size=(600, 8))
        epistemic = np.abs(rng.normal(0.3, 0.1, size=600))
        return AbstentionGate.fit(features, epistemic)

    def test_typical_event_is_not_abstained_on(self, gate):
        verdict = gate.evaluate(np.zeros((1, 8)), epistemic_std=0.25)
        assert not verdict.abstain
        assert verdict.confidence == "high"

    def test_far_out_of_distribution_event_triggers_abstention(self, gate):
        verdict = gate.evaluate(np.full((1, 8), 12.0), epistemic_std=0.25)
        assert verdict.abstain
        assert any("training distribution" in r for r in verdict.reasons)

    def test_ensemble_disagreement_triggers_abstention(self, gate):
        verdict = gate.evaluate(np.zeros((1, 8)), epistemic_std=25.0)
        assert verdict.abstain
        assert any("disagree" in r for r in verdict.reasons)

    def test_unknown_object_class_triggers_abstention(self, gate):
        verdict = gate.evaluate(
            np.zeros((1, 8)), epistemic_std=0.2, object_type="ALIEN PROBE"
        )
        assert verdict.abstain

    def test_non_positive_definite_covariance_is_caught(self, gate):
        bad = np.diag([1.0, -1.0, 1.0])
        verdict = gate.evaluate(np.zeros((1, 8)), epistemic_std=0.2, covariance=bad)
        assert verdict.abstain
        assert any("positive semi-definite" in r for r in verdict.reasons)

    def test_slow_encounter_breaks_the_rectilinear_model(self, gate):
        verdict = gate.evaluate(
            np.zeros((1, 8)), epistemic_std=0.2, relative_speed_km_s=0.01
        )
        assert verdict.abstain
        assert any("rectilinear" in r for r in verdict.reasons)


class TestManoeuvreSolver:
    def _geometry(self):
        """A LEO primary with a secondary passing dangerously close."""
        r_primary = np.array([6795.0, 0.0, 0.0])
        speed = np.sqrt(398600.4418 / 6795.0)
        v_primary = np.array([0.0, speed, 0.0])
        # Secondary crossing nearly perpendicular, 150 m away.
        r_relative = np.array([0.0, 0.0, 0.15])
        v_relative = np.array([0.0, -2.0 * speed, 0.3])
        cov = np.diag([0.04, 0.09, 0.04])
        return r_primary, v_primary, r_relative, v_relative, cov

    def test_solver_finds_a_verified_burn(self):
        r_p, v_p, r_rel, v_rel, cov = self._geometry()
        plan = solve_manoeuvre(
            r_primary_km=r_p,
            v_primary_km_s=v_p,
            r_relative_km=r_rel,
            v_relative_km_s=v_rel,
            cov_combined_km2=cov,
            hard_body_radius_m=10.0,
            tca=EPOCH + timedelta(days=3),
            now=EPOCH,
            risk_threshold=1e-5,
            delta_v_budget_m_s=5.0,
        )
        assert plan.feasible, plan.reason
        assert plan.delta_v_m_s > 0
        assert plan.probability_after < 1e-5
        assert plan.probability_after < plan.probability_before
        assert plan.burn_epoch is not None
        assert plan.burn_epoch < EPOCH + timedelta(days=3)

    def test_verified_probability_is_recomputed_not_assumed(self):
        """The reported post-burn probability must survive an independent check."""
        r_p, v_p, r_rel, v_rel, cov = self._geometry()
        plan = solve_manoeuvre(
            r_primary_km=r_p,
            v_primary_km_s=v_p,
            r_relative_km=r_rel,
            v_relative_km_s=v_rel,
            cov_combined_km2=cov,
            hard_body_radius_m=10.0,
            tca=EPOCH + timedelta(days=3),
            now=EPOCH,
            risk_threshold=1e-5,
            delta_v_budget_m_s=5.0,
            verify_monte_carlo_samples=200_000,
        )
        assert plan.feasible
        assert plan.verification is not None
        assert plan.verification.agrees_with_monte_carlo(), (
            f"analytic {plan.verification.value:.3e} vs "
            f"monte carlo {plan.verification.monte_carlo:.3e}"
        )

    def test_past_the_deadline_is_infeasible_and_says_so(self):
        r_p, v_p, r_rel, v_rel, cov = self._geometry()
        plan = solve_manoeuvre(
            r_primary_km=r_p,
            v_primary_km_s=v_p,
            r_relative_km=r_rel,
            v_relative_km_s=v_rel,
            cov_combined_km2=cov,
            hard_body_radius_m=10.0,
            tca=EPOCH + timedelta(hours=2),
            now=EPOCH,
            risk_threshold=1e-5,
            delta_v_budget_m_s=5.0,
            minimum_lead_time_hours=6.0,
        )
        assert not plan.feasible
        assert "deadline" in plan.reason.lower()

    def test_insufficient_budget_is_infeasible_and_recommends_escalation(self):
        r_p, v_p, r_rel, v_rel, cov = self._geometry()
        plan = solve_manoeuvre(
            r_primary_km=r_p,
            v_primary_km_s=v_p,
            r_relative_km=r_rel,
            v_relative_km_s=v_rel,
            cov_combined_km2=cov,
            hard_body_radius_m=10.0,
            tca=EPOCH + timedelta(days=3),
            now=EPOCH,
            risk_threshold=1e-12,
            delta_v_budget_m_s=1e-6,
        )
        assert not plan.feasible
        assert "escalate" in plan.reason.lower()

    def test_earlier_burns_are_cheaper(self):
        """The solver should prefer an early epoch, because it costs less."""
        r_p, v_p, r_rel, v_rel, cov = self._geometry()
        early = solve_manoeuvre(
            r_primary_km=r_p, v_primary_km_s=v_p, r_relative_km=r_rel,
            v_relative_km_s=v_rel, cov_combined_km2=cov, hard_body_radius_m=10.0,
            tca=EPOCH + timedelta(days=5), now=EPOCH,
            risk_threshold=1e-5, delta_v_budget_m_s=5.0,
        )
        late = solve_manoeuvre(
            r_primary_km=r_p, v_primary_km_s=v_p, r_relative_km=r_rel,
            v_relative_km_s=v_rel, cov_combined_km2=cov, hard_body_radius_m=10.0,
            tca=EPOCH + timedelta(days=1), now=EPOCH,
            risk_threshold=1e-5, delta_v_budget_m_s=5.0,
        )
        assert early.feasible and late.feasible
        assert early.delta_v_m_s < late.delta_v_m_s

    def test_burn_actually_increases_miss_distance(self):
        r_p, v_p, r_rel, v_rel, cov = self._geometry()
        plan = solve_manoeuvre(
            r_primary_km=r_p, v_primary_km_s=v_p, r_relative_km=r_rel,
            v_relative_km_s=v_rel, cov_combined_km2=cov, hard_body_radius_m=10.0,
            tca=EPOCH + timedelta(days=3), now=EPOCH,
            risk_threshold=1e-5, delta_v_budget_m_s=5.0,
        )
        assert plan.feasible
        assert plan.miss_distance_after_km > plan.miss_distance_before_km
