"""Request and response models for the KAVACH API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

__all__ = [
    "SpacecraftRegistration",
    "SpacecraftOut",
    "AssessmentOut",
    "FleetEventOut",
    "AuditVerification",
    "ScreeningRequest",
]


class SpacecraftRegistration(BaseModel):
    """The four mission parameters an operator supplies at registration.

    Deliberately the minimum a university cubesat team can actually answer.
    """

    norad_id: int = Field(..., description="Catalogue number of the spacecraft")
    name: str = Field("Registered spacecraft", max_length=120)
    hard_body_radius_m: float = Field(5.0, gt=0, le=1000)
    delta_v_budget_m_s: float = Field(30.0, ge=0, le=10_000)
    delta_v_remaining_m_s: float | None = Field(None, ge=0)
    propulsion_type: str = Field("chemical", pattern="^(chemical|electric)$")
    risk_threshold: float = Field(1e-4, gt=0, lt=1)
    mission_months_remaining: float = Field(24.0, ge=0, le=600)
    expected_events_per_year: float = Field(2.0, ge=0, le=1000)


class SpacecraftOut(SpacecraftRegistration):
    registered_at: datetime
    budget: dict


class ForecastOut(BaseModel):
    mean: float
    quantiles: dict[str, float]
    probability_high_risk: float
    epistemic_std: float
    aleatoric_std: float


class AssessmentOut(BaseModel):
    """Everything the decision card and timeline render."""

    event_id: str
    spacecraft_id: int
    generated_at: datetime
    time_to_tca_days: float
    collision_probability: float
    miss_distance_km: float
    forecast: ForecastOut
    decision: dict
    abstention: dict
    card: dict
    manoeuvre: dict | None
    budget: dict
    audit_hash: str
    risk_history: list[dict]
    expected_cost: float
    geometry: dict = Field(
        default_factory=dict,
        description="Encounter-plane geometry before and after the burn.",
    )


class FleetEventOut(BaseModel):
    """One row of the fleet triage board."""

    event_id: str
    spacecraft_id: int
    spacecraft_name: str
    secondary_name: str
    time_to_tca_days: float
    collision_probability: float
    expected_cost: float
    recommendation: str
    confidence: str
    hours_until_deadline: float


class AssessRequest(BaseModel):
    """Assess one event under an operator-supplied profile.

    Everything the Mission Control panel can change lives here, so the
    interface exercises the same engine path the evaluation did rather than a
    demonstration mode with its own defaults.
    """

    event_id: int
    profile: SpacecraftRegistration
    chance_constraint_tau: float | None = Field(
        0.04,
        ge=0.0,
        le=1.0,
        description=(
            "Refuse to accept the risk once P(final risk >= risk_threshold) "
            "reaches this. Tuned at a 1e-6 threshold; it is coupled to "
            "risk_threshold and changing one should prompt revisiting the other."
        ),
    )
    n_messages: int | None = Field(
        None,
        ge=1,
        description=(
            "Assess using only the first N admissible CDMs, which is what the "
            "time scrubber walks through. None uses the whole admissible history."
        ),
    )


class AbstentionProbeRequest(BaseModel):
    """A hand-built geometry to push at the abstention gate."""

    miss_distance_m: float = Field(1200.0, gt=0, le=1e7)
    covariance_scale: float = Field(
        1.0, gt=0, le=1e6,
        description="Multiplier on the secondary's published covariance.",
    )
    relative_speed_km_s: float = Field(13.0, ge=0.0, le=30.0)
    object_class: str = Field("DEBRIS", max_length=60)
    epistemic_std: float = Field(0.3, ge=0.0, le=50.0)
    event_id: int = Field(8583, description="Event supplying the base geometry.")
    hard_body_radius_m: float = Field(
        3.55,
        gt=0,
        le=1000,
        description=(
            "Matches the demonstration profile by default so the probability "
            "shown here agrees with the main decision card."
        ),
    )


class AbstentionProbeOut(BaseModel):
    abstain: bool
    confidence: str
    reasons: list[str]
    mahalanobis: float
    mahalanobis_threshold: float
    epistemic_threshold: float
    collision_probability: float
    recommendation: str


class AuditVerification(BaseModel):
    valid: bool
    n_records: int
    head_hash: str
    merkle_root: str
    problems: list[str]


class AuditReexecution(BaseModel):
    """The result of re-running a sealed decision through the live engine."""

    index: int
    event_id: str
    sealed_hash: str
    recomputed_hash: str
    reproduced: bool
    sealed_action: str
    recomputed_action: str
    sealed_collision_probability: float | None
    recomputed_collision_probability: float
    n_messages: int
    chance_constraint_tau: float


class TamperDrillRequest(BaseModel):
    index: int = Field(0, ge=0)
    field: str = Field("action", pattern="^(action|rationale)$")
    replacement_rationale: str = "A more flattering explanation."


class AuditTamperDrill(BaseModel):
    """What happened when one record was edited in a detached copy."""

    index: int
    edit: str
    chain_valid_before: bool
    chain_valid_after_edit: bool
    problems: list[str]
    live_log_untouched: bool
    merkle_root_sealed: str
    """Root over the stored hashes: unchanged, because the tamperer did not
    touch them. Shown precisely so it is visible that this alone proves
    nothing."""
    merkle_root_from_content: str
    """Root rebuilt from what the records now say. Divergence from the sealed
    root is the tampering, reduced to a single comparison."""


class FleetRequest(BaseModel):
    """Rank the triage board under a caller-supplied profile."""

    profile: SpacecraftRegistration
    chance_constraint_tau: float = Field(0.04, ge=0.0, le=1.0)
    limit: int = Field(10, ge=1, le=40)


class ScreeningRequest(BaseModel):
    norad_id: int
    threshold_km: float = Field(25.0, gt=0, le=500)
    span_days: float = Field(7.0, gt=0, le=30)
    max_secondaries: int = Field(2000, gt=0, le=20000)
