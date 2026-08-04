"""The assessment engine: Layers A through E, wired together.

One entry point, :meth:`KavachEngine.assess`, takes a conjunction event and
returns everything the operator interface renders: the risk forecast with its
uncertainty band, the act-now-or-wait decision with its deadline, an executable
burn if one is warranted, the plain-language rationale, and a sealed audit
record.

The engine deliberately holds no database and does no I/O beyond the audit
log. That keeps it testable without infrastructure and makes the same code
path serve both the live screening pipeline and the historical replay used for
evaluation -- which matters, because a demo that runs different code from the
evaluation is not evidence of anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .astro.pc import collision_probability
from .audit.merkle import DecisionLog
from .audit.rationale import RationaleCard, build_card
from .data.features import FeatureSpec, add_derived_features
from .data.kelvins import FORECAST_HORIZON_DAYS
from .decision import budget
from .decision.abstention import AbstentionGate, AbstentionVerdict
from .decision.costs import CostModel, SpacecraftProfile
from .decision.mdp import MDPSolution, TransitionModel, solve
from .decision.value_of_waiting import WaitingAnalysis, analyse
from .ml.ensemble import ForecasterEnsemble
from .solver.maneuver import ManoeuvrePlan, solve_manoeuvre

__all__ = ["Assessment", "KavachEngine", "DEFAULT_CHANCE_CONSTRAINT_TAU"]

DEFAULT_CHANCE_CONSTRAINT_TAU = 0.04
"""Refuse to accept the risk once P(final risk >= threshold) reaches this.

Reading the operator's threshold as a chance constraint rather than a
constraint on the expectation is what lets the policy beat a fixed-threshold
rule on manoeuvre count, propellant *and* safety at once. Without it the
expectation is dominated by the floor mass of a bimodal forecast, and the
engine quietly declines to act on events whose most recent message already
reported elevated risk.

This level is **coupled to the operator's declared risk threshold**, because
the constraint is on ``P(final risk >= profile.risk_threshold)``. It was tuned
at a threshold of 1e-6; applying it unchanged to a spacecraft that declares
1e-4 constrains a far rarer event and will barely bind. Change one and revisit
the other.

Why 0.04 specifically. The project document makes missed high-risk events a
hard constraint -- "Zero. This is a hard constraint, not a metric to trade
against" -- and 0.04 is the *loosest* setting that delivers it. Measured over
historical replay: zero missed events at 0.04 and below, one at 0.05, three at
0.10 (``scripts/sweep_operating_point.py``, ``artifacts/zero_miss_sweep.json``).

The constraint is not free, and the price is analyst time rather than
propellant: escalation runs at 22% of events here against 7% at 0.10, and the
manoeuvre saving falls from 33% to 6%. An operator who is willing to trade the
constraint for a quieter queue can raise it; that is their call to make, not
ours, which is why it is a named constant rather than a buried literal.
"""


@dataclass
class Assessment:
    """The complete output for one conjunction event."""

    event_id: str
    spacecraft_id: int
    generated_at: datetime

    time_to_tca_days: float
    collision_probability: float
    miss_distance_km: float

    forecast_mean: float
    forecast_quantiles: dict[str, float]
    probability_high_risk: float
    epistemic_std: float
    aleatoric_std: float

    decision: WaitingAnalysis
    abstention: AbstentionVerdict
    card: RationaleCard
    manoeuvre: ManoeuvrePlan | None = None
    budget_summary: dict = field(default_factory=dict)
    audit_hash: str = ""
    risk_history: list[dict] = field(default_factory=list)
    geometry: dict = field(default_factory=dict)
    """Encounter-plane geometry for the interface: principal sigmas, the miss
    vector in those axes, and the same quantities after the burn when one was
    solved. This is what the covariance-ellipse inset draws."""

    @property
    def expected_cost(self) -> float:
        """Used to rank events on the fleet triage board.

        Ranking by expected cost rather than raw probability is what turns an
        unmanageable alert stream into a short ordered list: it folds together
        how likely the event is, how much the asset is worth, and whether
        anything can still be done about it.
        """
        return self.decision.cost_now

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "spacecraft_id": self.spacecraft_id,
            "generated_at": self.generated_at.isoformat(),
            "time_to_tca_days": self.time_to_tca_days,
            "collision_probability": self.collision_probability,
            "miss_distance_km": self.miss_distance_km,
            "forecast": {
                "mean": self.forecast_mean,
                "quantiles": self.forecast_quantiles,
                "probability_high_risk": self.probability_high_risk,
                "epistemic_std": self.epistemic_std,
                "aleatoric_std": self.aleatoric_std,
            },
            "decision": self.decision.to_dict(),
            "abstention": self.abstention.to_dict(),
            "card": self.card.to_dict(),
            "manoeuvre": self.manoeuvre.to_dict() if self.manoeuvre else None,
            "budget": self.budget_summary,
            "audit_hash": self.audit_hash,
            "risk_history": self.risk_history,
            "geometry": self.geometry,
            "expected_cost": self.expected_cost,
        }


class KavachEngine:
    """Wires the forecaster, decision engine, solver and audit log together."""

    def __init__(
        self,
        ensemble: ForecasterEnsemble,
        feature_spec: FeatureSpec,
        transition: TransitionModel,
        abstention_gate: AbstentionGate,
        *,
        cost_model: CostModel | None = None,
        decision_log: DecisionLog | None = None,
        mc_dropout_samples: int = 8,
        chance_constraint_tau: float | None = DEFAULT_CHANCE_CONSTRAINT_TAU,
    ):
        self.ensemble = ensemble
        self.feature_spec = feature_spec
        self.transition = transition
        self.abstention_gate = abstention_gate
        # None means "derive from each spacecraft profile at assess time".
        self.cost_model = cost_model
        # `decision_log or DecisionLog()` looks equivalent and is not.
        # DecisionLog defines __len__, so an empty log is falsy, and the `or`
        # silently threw away the caller's log -- the one carrying the path to
        # artifacts/decisions.jsonl -- replacing it with a pathless one. Every
        # decision the API sealed went to memory and nothing was ever written to
        # disk, so Layer E's persistence guarantee was not being kept and a
        # restart lost the entire chain. /audit/verify reported a valid log
        # throughout, because the in-memory chain really was valid.
        self.decision_log = decision_log if decision_log is not None else DecisionLog()
        self.mc_dropout_samples = mc_dropout_samples
        self.chance_constraint_tau = chance_constraint_tau
        self._policy_cache: dict[tuple, MDPSolution] = {}

    # -- policy -----------------------------------------------------------
    def policy_for(self, profile: SpacecraftProfile, cost_model: CostModel) -> MDPSolution:
        """Solve (and cache) the MDP for one spacecraft configuration.

        The policy depends only on the spacecraft's parameters and the cost
        model, not on the individual event, so it is solved once and reused
        across every conjunction for that spacecraft.
        """
        key = (
            profile.norad_id,
            profile.propulsion_type,
            round(profile.remaining, 3),
            round(profile.risk_threshold, 12),
            round(cost_model.delta_v_shadow_price_per_m_s, 12),
        )
        if key not in self._policy_cache:
            self._policy_cache[key] = solve(self.transition, profile, cost_model)
        return self._policy_cache[key]

    # -- belief -----------------------------------------------------------
    def _belief_from_forecast(self, mean: float, std: float) -> np.ndarray:
        """Project the forecaster's density onto the MDP's risk grid.

        A Gaussian summary of the pooled mixture is used rather than the full
        mixture because the MDP grid is coarse; carrying more shape than the
        grid can represent would be false precision.
        """
        centres = self.transition.grid.centres
        std = max(float(std), 0.2)
        weights = np.exp(-0.5 * ((centres - mean) / std) ** 2)
        total = weights.sum()
        if total <= 0:
            # Degenerate: put all mass on the nearest grid point.
            belief = np.zeros_like(centres)
            belief[np.abs(centres - mean).argmin()] = 1.0
            return belief
        return weights / total

    # -- main entry point -------------------------------------------------
    def assess(
        self,
        *,
        event_id: str,
        profile: SpacecraftProfile,
        cdm_history: pd.DataFrame,
        now: datetime | None = None,
        geometry: dict | None = None,
        chance_constraint_tau: float | None = None,
        record: bool = True,
    ) -> Assessment:
        """Assess one conjunction event end to end.

        ``chance_constraint_tau`` and ``record`` are per-call because the
        alternative -- callers assigning to ``self`` and restoring afterwards --
        is not safe here. FastAPI runs synchronous endpoints on a threadpool, so
        two overlapping requests interleave their save/restore pairs and one
        wins permanently. That is not hypothetical: the audit panel's
        re-execution swapped in a detached log to avoid growing the chain it was
        auditing, an assessment overlapped it, and the detached log was restored
        as the engine's own. The decision log then accepted records into memory
        and silently stopped writing them to disk, which is precisely the
        guarantee Layer E exists to make.

        Parameters
        ----------
        cdm_history:
            The CDM sequence for this event, in Kelvins column format. Only
            messages at or beyond the two-day horizon are used as input.
        geometry:
            Optional inertial geometry (``r_primary``, ``v_primary``,
            ``r_relative``, ``v_relative``, ``covariance``, ``tca``) for the
            live screening path. When absent, the geometry is reconstructed
            from the CDM's own relative state, which is what the replay path
            uses.
        """
        now = now or datetime.now(timezone.utc)

        history = add_derived_features(cdm_history)
        admissible = history[history["time_to_tca"] >= FORECAST_HORIZON_DAYS]
        if admissible.empty:
            raise ValueError(
                f"event {event_id} has no CDMs outside the {FORECAST_HORIZON_DAYS}-day "
                "horizon; there is nothing a forecast may legitimately use"
            )

        latest = admissible.loc[admissible["time_to_tca"].idxmin()]
        time_to_tca = float(latest["time_to_tca"])

        # --- Layer B: forecast ------------------------------------------
        sequence, mask = self._build_sequence(admissible)
        # The anchor is the most recent admissible risk: the baseline's own
        # prediction, which the forecaster corrects rather than replaces.
        anchor = np.array([float(latest["risk"])], dtype=np.float32)
        prediction = self.ensemble.predict(
            sequence,
            mask,
            anchor=anchor,
            mc_dropout_samples=self.mc_dropout_samples,
            risk_grid=self.transition.grid.centres,
        )

        forecast_mean = float(prediction.mean[0])
        forecast_std = float(prediction.std[0])
        quantiles = {f"q{int(q * 100):02d}": float(v[0]) for q, v in prediction.quantiles.items()}
        arrival_days = (
            float(prediction.arrival_days[0]) if prediction.arrival_days is not None else None
        )

        # --- Layer A: current probability and geometry -------------------
        geometry = geometry or self._geometry_from_cdm(latest, profile)
        pc = collision_probability(
            geometry["r_relative"],
            geometry["v_relative"],
            geometry["covariance"],
            profile.hard_body_radius_m / 1000.0,
        )

        # --- Layer C: budget, policy, decision ---------------------------
        # Derive the cost model from the operator's declared threshold, exactly
        # as the historical replay does. Using the bare CostModel() defaults
        # here instead -- which is what this did originally -- silently gives
        # the live system a different disruption cost (1e-4 against the
        # 1.25e-6 a 1e-6 threshold implies), so the interface would recommend
        # differently from the policy that was measured while claiming to be
        # the same code path.
        base_cost_model = self.cost_model or CostModel.from_profile(profile)
        budget_state = budget.build_state(profile)
        shadow = budget.shadow_price(budget_state, base_cost_model)
        cost_model = base_cost_model.with_shadow_price(shadow)

        policy = self.policy_for(profile, cost_model)
        belief = (
            prediction.grid_belief[0]
            if prediction.grid_belief is not None
            else self._belief_from_forecast(forecast_mean, forecast_std)
        )

        decision = analyse(
            belief,
            time_to_tca_days=time_to_tca,
            solution=policy,
            transition=self.transition,
            profile=profile,
            cost_model=cost_model,
            next_cdm_days=arrival_days,
            chance_constraint_tau=(
                chance_constraint_tau
                if chance_constraint_tau is not None
                else self.chance_constraint_tau
            ),
        )

        # --- Layer C: abstention gate ------------------------------------
        features = self.feature_spec.transform(admissible.tail(1))
        verdict = self.abstention_gate.evaluate(
            features,
            epistemic_std=float(prediction.epistemic_std[0]),
            object_type=str(latest.get("c_object_type", "UNKNOWN")),
            covariance=geometry["covariance"],
            relative_speed_km_s=float(np.linalg.norm(geometry["v_relative"])),
        )
        if verdict.abstain:
            # The gate overrides the policy. A system that knows it is out of
            # its depth must not issue a confident recommendation anyway.
            #
            # The rationale is rewritten along with the recommendation, not just
            # the recommendation: leaving the old text in place produced a card
            # headed "Escalate to a human analyst" above a paragraph beginning
            # "Wait.", and named the wrong cause on the one surface whose whole
            # job is to be legible.
            decision.escalate_because(
                "out_of_distribution",
                detail="; ".join(verdict.reasons) if verdict.reasons else None,
            )

        # --- Layer D: solve the burn if one is warranted ------------------
        plan: ManoeuvrePlan | None = None
        if decision.recommendation == "manoeuvre":
            plan = solve_manoeuvre(
                r_primary_km=geometry["r_primary"],
                v_primary_km_s=geometry["v_primary"],
                r_relative_km=geometry["r_relative"],
                v_relative_km_s=geometry["v_relative"],
                cov_combined_km2=geometry["covariance"],
                hard_body_radius_m=profile.hard_body_radius_m,
                tca=geometry["tca"],
                now=now,
                risk_threshold=profile.risk_threshold,
                delta_v_budget_m_s=budget_state.available_m_s,
                minimum_lead_time_hours=profile.minimum_lead_time_hours,
            )
            if not plan.feasible:
                # No affordable burn exists. Escalating is the honest answer,
                # and the card must say *that* rather than inheriting the
                # manoeuvre rationale it was about to print.
                decision.escalate_because("unaffordable_burn", detail=plan.reason)

        # --- Layer E: rationale and audit --------------------------------
        card = build_card(
            action=decision.recommendation,
            collision_probability=pc.value,
            miss_distance_km=pc.miss_distance_km,
            hard_body_radius_m=profile.hard_body_radius_m,
            risk_threshold=profile.risk_threshold,
            evidence_count=len(admissible),
            confidence=verdict.confidence,
            waiting_rationale=decision.rationale,
            abstention_reasons=verdict.reasons,
            delta_v_m_s=plan.delta_v_m_s if plan and plan.feasible else None,
            hours_until_deadline=decision.hours_until_deadline,
        )

        risk_history = [
            {
                "time_to_tca": float(row["time_to_tca"]),
                "risk": float(row["risk"]),
                "miss_distance_km": float(row["miss_distance"]) / 1000.0,
            }
            for _, row in admissible.iterrows()
        ]

        # --- Encounter-plane geometry for the interface -------------------
        geometry_out = {
            "hard_body_radius_m": profile.hard_body_radius_m,
            "relative_speed_km_s": float(np.linalg.norm(geometry["v_relative"])),
            "tca": geometry["tca"].isoformat(),
            "before": {
                "sigma_x_km": pc.sigma_x_km,
                "sigma_y_km": pc.sigma_y_km,
                "miss_x_km": pc.miss_x_km,
                "miss_y_km": pc.miss_y_km,
                "miss_distance_km": pc.miss_distance_km,
                "mahalanobis": pc.mahalanobis,
                "probability": pc.value,
            },
        }
        if plan is not None and plan.feasible and plan.verification is not None:
            verified = plan.verification
            geometry_out["after"] = {
                "sigma_x_km": verified.sigma_x_km,
                "sigma_y_km": verified.sigma_y_km,
                "miss_x_km": verified.miss_x_km,
                "miss_y_km": verified.miss_y_km,
                "miss_distance_km": verified.miss_distance_km,
                "mahalanobis": verified.mahalanobis,
                "probability": verified.value,
            }

        # A re-execution audits the chain; appending to it would grow the very
        # log under audit every time a judge pressed the button.
        sealed = None
        if record:
            sealed = self.decision_log.append(
                event_id=event_id,
                spacecraft_id=profile.norad_id,
                action=decision.recommendation,
                rationale=card.rationale,
                payload={
                    "collision_probability": pc.value,
                    "forecast_mean": forecast_mean,
                    "value_of_waiting": decision.value_of_waiting,
                    "delta_v_m_s": plan.delta_v_m_s if plan else None,
                    "abstained": verdict.abstain,
                    # Everything needed to re-execute this decision. A hash chain
                    # proves a record has not been edited since it was sealed; it
                    # says nothing about whether the record was ever true. Carrying
                    # the inputs makes the stronger claim checkable: an auditor can
                    # re-run the engine and confirm the sealed answer is the answer
                    # those inputs actually produce. That is only worth storing
                    # because inference is deterministic -- before the RNG was
                    # pinned, a re-execution would not have reproduced.
                    "inputs": {
                        "n_messages": int(len(cdm_history)),
                        # The message count alone does not identify the selection.
                        # Callers hand this method different views of the same
                        # event -- the scrubber a filtered prefix, the triage board
                        # the raw history -- and "the first 15" means different
                        # rows in each. Recording which messages were actually seen
                        # makes the record reconstructible without the auditor
                        # having to know which caller wrote it.
                        "cdm_time_to_tca": [
                            float(v) for v in cdm_history["time_to_tca"].tolist()
                        ],
                        "chance_constraint_tau": float(
                            chance_constraint_tau
                            if chance_constraint_tau is not None
                            else self.chance_constraint_tau
                        ),
                        "profile": {
                            "norad_id": profile.norad_id,
                            "name": profile.name,
                            "hard_body_radius_m": profile.hard_body_radius_m,
                            "delta_v_budget_m_s": profile.delta_v_budget_m_s,
                            "delta_v_remaining_m_s": profile.delta_v_remaining_m_s,
                            "propulsion_type": profile.propulsion_type,
                            "risk_threshold": profile.risk_threshold,
                            "mission_months_remaining": profile.mission_months_remaining,
                            "expected_events_per_year": profile.expected_events_per_year,
                        },
                    },
                },
                timestamp=now,
            )

        return Assessment(
            event_id=event_id,
            spacecraft_id=profile.norad_id,
            generated_at=now,
            time_to_tca_days=time_to_tca,
            collision_probability=pc.value,
            miss_distance_km=pc.miss_distance_km,
            forecast_mean=forecast_mean,
            forecast_quantiles=quantiles,
            probability_high_risk=float(prediction.probability_high_risk[0]),
            epistemic_std=float(prediction.epistemic_std[0]),
            aleatoric_std=float(prediction.aleatoric_std[0]),
            decision=decision,
            abstention=verdict,
            card=card,
            manoeuvre=plan,
            budget_summary=budget.summarise(profile, cost_model),
            audit_hash=sealed.record_hash if sealed else "",
            risk_history=risk_history,
            geometry=geometry_out,
        )

    # -- helpers ----------------------------------------------------------
    def _build_sequence(self, admissible: pd.DataFrame, max_length: int = 23):
        """Left-pad one event's admissible history into a model input tensor."""
        features = self.feature_spec.transform(admissible)[-max_length:]
        n_features = features.shape[1]

        sequence = np.zeros((1, max_length, n_features), dtype=np.float32)
        mask = np.zeros((1, max_length), dtype=np.float32)
        n = len(features)
        sequence[0, max_length - n :] = features
        mask[0, max_length - n :] = 1.0
        return sequence, mask

    def _geometry_from_cdm(self, latest: pd.Series, profile: SpacecraftProfile) -> dict:
        """Reconstruct an inertial geometry from a CDM row.

        The Kelvins corpus is anonymised: it publishes the relative state and
        the per-object covariances in the RTN frame, but not absolute
        positions. For replay we therefore place the primary on a
        representative circular orbit consistent with the published apogee and
        perigee, and treat the RTN frame as inertial for the encounter. That is
        sound because every quantity the probability integral needs -- relative
        position, relative velocity and combined covariance -- is frame
        agnostic as long as all three are expressed consistently.

        The live screening path does not use this function; it has real
        inertial states from SGP4.
        """
        from .astro.propagation import EARTH_RADIUS_KM, MU_EARTH

        r_relative = np.array(
            [
                float(latest.get("relative_position_r", 0.0)),
                float(latest.get("relative_position_t", 0.0)),
                float(latest.get("relative_position_n", 0.0)),
            ]
        ) / 1000.0  # metres -> km

        v_relative = np.array(
            [
                float(latest.get("relative_velocity_r", 0.0)),
                float(latest.get("relative_velocity_t", 0.0)),
                float(latest.get("relative_velocity_n", 1.0)),
            ]
        ) / 1000.0

        if np.linalg.norm(v_relative) < 1e-9:
            v_relative = np.array([0.0, 0.0, 7.0])

        # Combined covariance: the two objects' errors are independent, so the
        # covariance of their difference is the sum.
        def sigma(prefix: str, axis: str) -> float:
            value = latest.get(f"{prefix}_sigma_{axis}")
            return float(value) / 1000.0 if pd.notna(value) else 0.1

        combined = np.diag(
            [
                sigma("t", "r") ** 2 + sigma("c", "r") ** 2,
                sigma("t", "t") ** 2 + sigma("c", "t") ** 2,
                sigma("t", "n") ** 2 + sigma("c", "n") ** 2,
            ]
        )

        apogee = float(latest.get("t_h_apo", 500.0))
        perigee = float(latest.get("t_h_per", 500.0))
        semi_major = EARTH_RADIUS_KM + 0.5 * (apogee + perigee)

        r_primary = np.array([semi_major, 0.0, 0.0])
        speed = float(np.sqrt(MU_EARTH / semi_major))
        v_primary = np.array([0.0, speed, 0.0])

        tca = datetime.now(timezone.utc) + timedelta(
            days=float(latest.get("time_to_tca", 2.0))
        )

        return {
            "r_primary": r_primary,
            "v_primary": v_primary,
            "r_relative": r_relative,
            "v_relative": v_relative,
            "covariance": combined,
            "tca": tca,
        }
