"""KAVACH HTTP API (Layer F's backend).

Serves the operator interface: spacecraft registration, event assessment,
fleet triage, live catalogue screening and audit verification.

The API is a thin layer over :class:`kavach.engine.KavachEngine`. The same
engine call serves the interface and the historical replay evaluation, so the
demonstration is running the code that was measured.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ..astro.pc import collision_probability
from ..audit.merkle import DecisionLog, DecisionRecord
from ..data.features import add_derived_features
from ..data.kelvins import FORECAST_HORIZON_DAYS
from ..decision import budget
from ..decision.costs import CostModel, SpacecraftProfile
from .schemas import (
    AbstentionProbeOut,
    AbstentionProbeRequest,
    AssessmentOut,
    AssessRequest,
    AuditReexecution,
    AuditTamperDrill,
    AuditVerification,
    FleetEventOut,
    FleetRequest,
    ScreeningRequest,
    SpacecraftOut,
    SpacecraftRegistration,
    TamperDrillRequest,
)
from .state import ModelNotTrainedError, get_state

router = APIRouter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup so the first request is not the slow one."""
    state = get_state()
    try:
        state.load()
        app.state.ready = True
        app.state.error = None
    except (ModelNotTrainedError, FileNotFoundError) as exc:
        # Start anyway so /health can explain what is missing rather than the
        # container simply crash-looping with no diagnosis.
        app.state.ready = False
        app.state.error = str(exc)
    yield


app = FastAPI(
    title="KAVACH",
    description=(
        "A decision-support system for collision avoidance in the "
        "small-satellite long tail."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

# The local development and demonstration origins, plus whatever a deployment
# adds. A hosted frontend calls this API cross-origin, so its origin has to be
# allowed explicitly -- but hard-coding a wildcard to make that work would let
# any page on the internet drive someone's spacecraft registration, so the
# deployed origin is supplied by configuration instead.
_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:4173",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:4173",
]
_extra = os.environ.get("KAVACH_ALLOWED_ORIGINS", "").strip()
if _extra:
    _ALLOWED_ORIGINS += [o.strip() for o in _extra.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    # Vercel gives every deployment its own preview subdomain, so the stable
    # production origin is listed above and previews are matched by pattern.
    allow_origin_regex=os.environ.get("KAVACH_ALLOWED_ORIGIN_REGEX") or None,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@router.get("/health")
def health() -> dict:
    """Readiness, and if not ready, exactly what is missing."""
    return {
        "status": "ok" if getattr(app.state, "ready", False) else "degraded",
        "models_loaded": getattr(app.state, "ready", False),
        "error": getattr(app.state, "error", None),
        "time": datetime.now(timezone.utc).isoformat(),
    }


def _require_engine():
    state = get_state()
    if state.engine is None:
        try:
            state.load()
        except (ModelNotTrainedError, FileNotFoundError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return state


# --------------------------------------------------------------------------
# Spacecraft registration
# --------------------------------------------------------------------------
@router.post("/spacecraft", response_model=SpacecraftOut, status_code=201)
def register_spacecraft(registration: SpacecraftRegistration) -> SpacecraftOut:
    """Register a spacecraft by catalogue number and mission parameters."""
    state = get_state()
    profile = SpacecraftProfile(
        norad_id=registration.norad_id,
        name=registration.name,
        hard_body_radius_m=registration.hard_body_radius_m,
        delta_v_budget_m_s=registration.delta_v_budget_m_s,
        delta_v_remaining_m_s=registration.delta_v_remaining_m_s,
        propulsion_type=registration.propulsion_type,
        risk_threshold=registration.risk_threshold,
        mission_months_remaining=registration.mission_months_remaining,
        expected_events_per_year=registration.expected_events_per_year,
    )
    state.register(profile)
    return SpacecraftOut(
        **registration.model_dump(),
        registered_at=state.registered_at[profile.norad_id],
        budget=budget.summarise(profile, CostModel()),
    )


@router.get("/spacecraft", response_model=list[SpacecraftOut])
def list_spacecraft() -> list[SpacecraftOut]:
    state = get_state()
    return [
        SpacecraftOut(
            norad_id=p.norad_id,
            name=p.name,
            hard_body_radius_m=p.hard_body_radius_m,
            delta_v_budget_m_s=p.delta_v_budget_m_s,
            delta_v_remaining_m_s=p.delta_v_remaining_m_s,
            propulsion_type=p.propulsion_type,
            risk_threshold=p.risk_threshold,
            mission_months_remaining=p.mission_months_remaining,
            expected_events_per_year=p.expected_events_per_year,
            registered_at=state.registered_at[p.norad_id],
            budget=budget.summarise(p, CostModel()),
        )
        for p in state.spacecraft.values()
    ]


@router.delete("/spacecraft/{norad_id}", status_code=204)
def deregister_spacecraft(norad_id: int) -> None:
    state = get_state()
    if norad_id not in state.spacecraft:
        raise HTTPException(status_code=404, detail=f"spacecraft {norad_id} not registered")
    del state.spacecraft[norad_id]
    state.registered_at.pop(norad_id, None)


# --------------------------------------------------------------------------
# Events and assessment
# --------------------------------------------------------------------------
@router.get("/events")
def list_events(limit: int = 40) -> dict:
    """Events available for assessment, ranked so the interesting ones lead."""
    state = _require_engine()
    return {"event_ids": state.interesting_event_ids(limit)}


@router.get("/events/{event_id}/assess", response_model=AssessmentOut)
def assess_event(event_id: int, norad_id: int | None = None) -> AssessmentOut:
    """Assess one conjunction event end to end."""
    state = _require_engine()

    history = state.event_history(event_id)
    if history is None:
        raise HTTPException(status_code=404, detail=f"event {event_id} not found")

    profile = state.get_profile(norad_id) if norad_id else None
    if profile is None:
        profile = _default_profile(norad_id or 99999)

    try:
        assessment = state.engine.assess(
            event_id=str(event_id), profile=profile, cdm_history=history
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return AssessmentOut(**assessment.to_dict())


def _profile_from(registration: SpacecraftRegistration) -> SpacecraftProfile:
    return SpacecraftProfile(
        norad_id=registration.norad_id,
        name=registration.name,
        hard_body_radius_m=registration.hard_body_radius_m,
        delta_v_budget_m_s=registration.delta_v_budget_m_s,
        delta_v_remaining_m_s=registration.delta_v_remaining_m_s,
        propulsion_type=registration.propulsion_type,
        risk_threshold=registration.risk_threshold,
        mission_months_remaining=registration.mission_months_remaining,
        expected_events_per_year=registration.expected_events_per_year,
    )


@router.post("/assess", response_model=AssessmentOut)
def assess_with_profile(request: AssessRequest) -> AssessmentOut:
    """Assess an event under a caller-supplied operator profile.

    This is what the Mission Control panel and the time scrubber both call.
    ``n_messages`` truncates the CDM history so the scrubber can replay the
    event message by message exactly as an operator lived through it -- the
    engine sees only what had arrived by then, so the recommendation it
    returns is the one that would genuinely have been made at that point.
    """
    state = _require_engine()

    history = state.event_history(request.event_id)
    if history is None:
        raise HTTPException(status_code=404, detail=f"event {request.event_id} not found")

    if request.n_messages is not None:
        admissible = history[history["time_to_tca"] >= FORECAST_HORIZON_DAYS]
        admissible = admissible.sort_values("time_to_tca", ascending=False)
        if request.n_messages > len(admissible):
            raise HTTPException(
                status_code=422,
                detail=f"event has {len(admissible)} admissible messages, "
                f"{request.n_messages} requested",
            )
        history = admissible.head(request.n_messages)

    profile = _profile_from(request.profile)
    try:
        assessment = state.engine.assess(
            event_id=str(request.event_id),
            profile=profile,
            cdm_history=history,
            chance_constraint_tau=request.chance_constraint_tau,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return AssessmentOut(**assessment.to_dict())


@router.get("/events/{event_id}/messages")
def event_messages(event_id: int) -> dict:
    """The admissible CDM sequence, for the scrubber to index into."""
    state = _require_engine()
    history = state.event_history(event_id)
    if history is None:
        raise HTTPException(status_code=404, detail=f"event {event_id} not found")

    admissible = history[history["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    admissible = admissible.sort_values("time_to_tca", ascending=False)
    return {
        "event_id": event_id,
        "n_messages": len(admissible),
        "messages": [
            {
                "index": i,
                "time_to_tca": float(row["time_to_tca"]),
                "risk": float(row["risk"]),
                "miss_distance_km": float(row["miss_distance"]) / 1000.0,
                "secondary_sigma_t_m": (
                    float(row["c_sigma_t"]) if row["c_sigma_t"] == row["c_sigma_t"] else None
                ),
                "object_type": str(row.get("c_object_type", "UNKNOWN")),
            }
            for i, (_, row) in enumerate(admissible.iterrows())
        ],
    }


@router.post("/abstention/probe", response_model=AbstentionProbeOut)
def abstention_probe(request: AbstentionProbeRequest) -> AbstentionProbeOut:
    """Push a hand-built geometry at the abstention gate (novelty N4).

    The adversarial panel drives this. It takes a real event's CDM row, applies
    the caller's distortions to the geometry, and asks the *same* gate the
    engine uses whether it is still willing to answer. Nothing is simulated:
    the Mahalanobis distance is computed against the fitted training manifold
    and the thresholds are the ones in force.
    """
    import numpy as np

    state = _require_engine()
    history = state.event_history(request.event_id)
    if history is None:
        raise HTTPException(status_code=404, detail=f"event {request.event_id} not found")

    admissible = history[history["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    if admissible.empty:
        raise HTTPException(status_code=422, detail="event has no admissible messages")

    row = admissible.loc[admissible["time_to_tca"].idxmin()].copy()

    # Apply the caller's distortions to a genuine geometry.
    direction = np.array(
        [
            float(row.get("relative_position_r", 1.0) or 1.0),
            float(row.get("relative_position_t", 0.0) or 0.0),
            float(row.get("relative_position_n", 0.0) or 0.0),
        ]
    )
    norm = np.linalg.norm(direction) or 1.0
    direction = direction / norm

    frame = admissible.copy()
    scale = request.covariance_scale
    for axis in "rtn":
        for prefix in ("t", "c"):
            column = f"{prefix}_sigma_{axis}"
            if column in frame.columns:
                frame[column] = frame[column] * scale
    frame["miss_distance"] = request.miss_distance_m
    frame["relative_position_r"] = request.miss_distance_m * direction[0]
    frame["relative_position_t"] = request.miss_distance_m * direction[1]
    frame["relative_position_n"] = request.miss_distance_m * direction[2]
    frame["c_object_type"] = request.object_class

    engine = state.engine
    featured = add_derived_features(frame)
    features = engine.feature_spec.transform(featured.tail(1))

    def sigma(prefix: str, axis: str) -> float:
        value = row.get(f"{prefix}_sigma_{axis}")
        return (float(value) if value == value else 100.0) * scale / 1000.0

    covariance = np.diag(
        [
            sigma("t", axis) ** 2 + sigma("c", axis) ** 2
            for axis in "rtn"
        ]
    )

    verdict = engine.abstention_gate.evaluate(
        features,
        epistemic_std=request.epistemic_std,
        object_type=request.object_class,
        covariance=covariance,
        relative_speed_km_s=request.relative_speed_km_s,
    )

    speed = max(request.relative_speed_km_s, 1e-6)
    pc = collision_probability(
        direction * request.miss_distance_m / 1000.0,
        np.array([0.0, speed, 0.0]),
        covariance,
        request.hard_body_radius_m / 1000.0,
    )

    return AbstentionProbeOut(
        abstain=verdict.abstain,
        confidence=verdict.confidence,
        reasons=verdict.reasons,
        mahalanobis=verdict.mahalanobis,
        mahalanobis_threshold=engine.abstention_gate.mahalanobis_threshold,
        epistemic_threshold=engine.abstention_gate.epistemic_threshold,
        collision_probability=pc.value,
        recommendation="escalate" if verdict.abstain else "assess normally",
    )


@router.get("/fleet", response_model=list[FleetEventOut])
def fleet_board(limit: int = 12, norad_id: int | None = None) -> list[FleetEventOut]:
    """The triage board: events ranked by expected cost, not raw probability.

    This ordering is the point. Probability alone does not tell an analyst
    which of two hundred alerts to open first, because a moderate probability
    against an asset with no propellant left and six hours to its deadline
    matters more than a higher probability that can still be dealt with next
    week.
    """
    state = _require_engine()
    profile = state.get_profile(norad_id) if norad_id else None
    if profile is None:
        profile = _default_profile(norad_id or 99999)

    rows: list[FleetEventOut] = []
    for event_id in state.interesting_event_ids(limit * 3):
        history = state.event_history(event_id)
        if history is None:
            continue
        try:
            assessment = state.engine.assess(
                event_id=str(event_id), profile=profile, cdm_history=history
            )
        except ValueError:
            continue

        latest = history.loc[history["time_to_tca"].idxmin()]
        rows.append(
            FleetEventOut(
                event_id=str(event_id),
                spacecraft_id=profile.norad_id,
                spacecraft_name=profile.name,
                secondary_name=str(latest.get("c_object_type", "UNKNOWN")),
                time_to_tca_days=assessment.time_to_tca_days,
                collision_probability=assessment.collision_probability,
                expected_cost=assessment.expected_cost,
                recommendation=assessment.decision.recommendation,
                confidence=assessment.abstention.confidence,
                hours_until_deadline=assessment.decision.hours_until_deadline,
            )
        )
        if len(rows) >= limit * 2:
            break

    rows.sort(key=lambda r: r.expected_cost, reverse=True)
    return rows[:limit]


@router.post("/fleet", response_model=list[FleetEventOut])
def fleet_board_with_profile(request: FleetRequest) -> list[FleetEventOut]:
    """The triage board under a caller-supplied profile.

    Ranking by expected cost rather than probability is the claim, and it is
    only demonstrable if the ranking moves: the same events reorder when the
    operator's propellant or threshold changes, because expected cost depends
    on the spacecraft and raw probability does not. A static table cannot show
    that, so the panel re-ranks live and the reordering is the argument.
    """
    state = _require_engine()
    profile = _profile_from(request.profile)
    engine = state.engine

    rows: list[FleetEventOut] = []
    for event_id in state.interesting_event_ids(request.limit * 3):
        history = state.event_history(event_id)
        if history is None:
            continue
        try:
            assessment = engine.assess(
                event_id=str(event_id),
                profile=profile,
                cdm_history=history,
                chance_constraint_tau=request.chance_constraint_tau,
            )
        except ValueError:
            continue

        latest = history.loc[history["time_to_tca"].idxmin()]
        rows.append(
            FleetEventOut(
                event_id=str(event_id),
                spacecraft_id=profile.norad_id,
                spacecraft_name=profile.name,
                secondary_name=str(latest.get("c_object_type", "UNKNOWN")),
                time_to_tca_days=assessment.time_to_tca_days,
                collision_probability=assessment.collision_probability,
                expected_cost=assessment.expected_cost,
                recommendation=assessment.decision.recommendation,
                confidence=assessment.abstention.confidence,
                hours_until_deadline=assessment.decision.hours_until_deadline,
            )
        )
        if len(rows) >= request.limit * 2:
            break

    rows.sort(key=lambda r: r.expected_cost, reverse=True)
    return rows[: request.limit]


# --------------------------------------------------------------------------
# Live screening
# --------------------------------------------------------------------------
@router.post("/screen")
def screen_catalogue(request: ScreeningRequest) -> dict:
    """Screen a registered spacecraft against the public catalogue."""
    from datetime import datetime as _dt

    from ..astro.propagation import parse_tle_catalogue
    from ..astro.screening import ScreeningConfig, screen

    state = get_state()
    catalogue_path = state.root / "data" / "catalogue" / "active_latest.tle"
    if not catalogue_path.exists():
        raise HTTPException(
            status_code=503,
            detail="No catalogue on disk. Run scripts/fetch_catalogue.py first.",
        )

    elements = parse_tle_catalogue(catalogue_path.read_text())
    by_id = {e.norad_id: e for e in elements}
    primary = by_id.get(request.norad_id)
    if primary is None:
        raise HTTPException(
            status_code=404,
            detail=f"NORAD {request.norad_id} is not in the current catalogue",
        )

    secondaries = [e for e in elements if e.norad_id != request.norad_id]
    secondaries = secondaries[: request.max_secondaries]

    approaches = screen(
        primary,
        secondaries,
        _dt.now(timezone.utc),
        ScreeningConfig(threshold_km=request.threshold_km, span_days=request.span_days),
    )

    return {
        "primary": {"norad_id": primary.norad_id, "name": primary.name},
        "screened_against": len(secondaries),
        "n_close_approaches": len(approaches),
        "close_approaches": [
            {
                "secondary_id": a.secondary_id,
                "secondary_name": a.secondary_name,
                "tca": a.tca.isoformat(),
                "miss_distance_km": a.miss_distance_km,
                "relative_speed_km_s": a.relative_speed_km_s,
                "r_primary": a.r_primary.tolist(),
                "v_primary": a.v_primary.tolist(),
                "r_secondary": a.r_secondary.tolist(),
                "v_secondary": a.v_secondary.tolist(),
            }
            for a in approaches[:50]
        ],
    }


@router.get("/catalogue/{norad_id}/orbit")
def orbit_track(norad_id: int, minutes: int = 100, step_s: float = 30.0) -> dict:
    """Propagated ground track for the 3D globe."""
    from datetime import datetime as _dt

    from ..astro.propagation import parse_tle_catalogue, propagate, time_grid

    state = get_state()
    catalogue_path = state.root / "data" / "catalogue" / "active_latest.tle"
    if not catalogue_path.exists():
        raise HTTPException(status_code=503, detail="No catalogue on disk.")

    by_id = {e.norad_id: e for e in parse_tle_catalogue(catalogue_path.read_text())}
    element = by_id.get(norad_id)
    if element is None:
        raise HTTPException(status_code=404, detail=f"NORAD {norad_id} not in catalogue")

    grid = time_grid(_dt.now(timezone.utc), minutes / 60.0, step_s)
    ephemeris = propagate(element, grid)
    return {
        "norad_id": norad_id,
        "name": element.name,
        "apogee_km": element.apogee_km,
        "perigee_km": element.perigee_km,
        "positions": ephemeris.positions.tolist(),
        "epochs": [e.isoformat() for e in ephemeris.epochs],
    }


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------
@router.get("/audit/verify", response_model=AuditVerification)
def verify_audit() -> AuditVerification:
    """Verify the tamper-evident decision log."""
    state = _require_engine()
    log = state.engine.decision_log
    valid, problems = log.verify()
    return AuditVerification(
        valid=valid,
        n_records=len(log),
        head_hash=log.head,
        merkle_root=log.merkle_root(),
        problems=problems,
    )


@router.get("/audit/records")
def audit_records(limit: int = 50) -> dict:
    state = _require_engine()
    records = state.engine.decision_log.records[-limit:]
    return {"records": [r.to_dict() for r in records]}


@router.post("/audit/records/{index}/reexecute", response_model=AuditReexecution)
def reexecute_record(index: int) -> AuditReexecution:
    """Re-run a sealed decision and check it reproduces its own hash.

    A hash chain proves nobody edited the log. It cannot prove the log was
    ever true -- a system that sealed a fabricated answer would verify just as
    happily. This closes that gap: the record carries its own inputs, so the
    engine can be run again on them and the result hashed under the record's
    original index, timestamp and predecessor. If the hashes match, the sealed
    answer is demonstrably the answer those inputs produce.

    This check is only meaningful because inference is deterministic. While
    Monte Carlo dropout drew from the global RNG, re-execution returned a
    slightly different probability and the hashes would never have matched.
    """
    state = _require_engine()
    log = state.engine.decision_log
    if not -len(log) <= index < len(log):
        raise HTTPException(status_code=404, detail=f"no record at index {index}")
    record = log.records[index]

    inputs = record.payload.get("inputs")
    if not inputs:
        raise HTTPException(
            status_code=409,
            detail="this record predates input capture and cannot be re-executed",
        )

    history = state.event_history(int(record.event_id))
    if history is None:
        raise HTTPException(
            status_code=404, detail=f"event {record.event_id} is no longer in the corpus"
        )
    # Rebuild the exact view the engine saw. Selecting by recorded
    # time_to_tca rather than by "the first N rows" is deliberate: different
    # callers pass different views of an event, so a count alone identifies
    # different messages depending on who wrote the record.
    seen = inputs.get("cdm_time_to_tca")
    if seen is None:
        raise HTTPException(
            status_code=409,
            detail="this record predates message capture and cannot be re-executed",
        )
    wanted = np.asarray(seen, dtype=float)
    values = history["time_to_tca"].to_numpy(dtype=float)
    # Rebuilt in the recorded order, not merely the recorded set: the encoder
    # reads these as a sequence, so the same rows in a different order are a
    # different input. Float equality would be at the mercy of JSON
    # round-tripping, hence the tolerance.
    positions = []
    for target in wanted:
        hits = np.flatnonzero(np.isclose(values, target, rtol=0, atol=1e-9))
        if not len(hits):
            raise HTTPException(
                status_code=409,
                detail=(
                    "the corpus no longer contains the messages this record was "
                    f"made from (missing time_to_tca {target:.6f})"
                ),
            )
        positions.append(int(hits[0]))
    history = history.iloc[positions]

    profile = SpacecraftProfile(**inputs["profile"])
    # Nothing here mutates the engine. An earlier version swapped in a detached
    # log and a different tau and restored them in a `finally`; because FastAPI
    # runs sync endpoints on a threadpool, an overlapping assessment restored
    # the detached log as the engine's own and the decision log silently stopped
    # persisting to disk. Per-call arguments cannot interleave.
    try:
        assessment = state.engine.assess(
            event_id=record.event_id,
            profile=profile,
            cdm_history=history,
            now=datetime.fromisoformat(record.timestamp),
            chance_constraint_tau=float(inputs["chance_constraint_tau"]),
            record=False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    fresh = DecisionRecord(
        index=record.index,
        timestamp=record.timestamp,
        event_id=record.event_id,
        spacecraft_id=profile.norad_id,
        action=assessment.decision.recommendation,
        rationale=assessment.card.rationale,
        payload=dict(record.payload),
        previous_hash=record.previous_hash,
    )
    # Recompute the payload from the fresh run rather than trusting the sealed
    # one; otherwise the hash would match even if the numbers had changed.
    fresh.payload = {
        **record.payload,
        "collision_probability": assessment.collision_probability,
        "forecast_mean": assessment.forecast_mean,
        "value_of_waiting": assessment.decision.value_of_waiting,
        "delta_v_m_s": (
            assessment.manoeuvre.delta_v_m_s
            if assessment.manoeuvre and assessment.manoeuvre.feasible
            else None
        ),
        "abstained": assessment.abstention.abstain,
    }
    recomputed = fresh.compute_hash()

    return AuditReexecution(
        index=record.index,
        event_id=record.event_id,
        sealed_hash=record.record_hash,
        recomputed_hash=recomputed,
        reproduced=recomputed == record.record_hash,
        sealed_action=record.action,
        recomputed_action=assessment.decision.recommendation,
        sealed_collision_probability=record.payload.get("collision_probability"),
        recomputed_collision_probability=assessment.collision_probability,
        n_messages=int(inputs["n_messages"]),
        chance_constraint_tau=float(inputs["chance_constraint_tau"]),
    )


@router.post("/audit/tamper-drill", response_model=AuditTamperDrill)
def tamper_drill(request: TamperDrillRequest) -> AuditTamperDrill:
    """Edit one record *in a throwaway copy* and show verification failing.

    The point of a tamper-evident log is that tampering is detected, which is
    unverifiable by inspection -- a judge has to watch it break. This performs
    the edit on a detached copy so the real log is never touched, and reports
    which link the chain lost, so what fails is legible rather than a bare
    "invalid".
    """
    state = _require_engine()
    log = state.engine.decision_log
    if not len(log):
        raise HTTPException(status_code=409, detail="the decision log is empty")
    if not 0 <= request.index < len(log):
        raise HTTPException(status_code=404, detail=f"no record at index {request.index}")

    before_valid, _ = log.verify()

    # A detached deep copy. The live log must survive the drill untouched.
    shadow = DecisionLog()
    shadow.records = [DecisionRecord(**r.to_dict()) for r in log.records]

    target = shadow.records[request.index]
    original = target.action
    if request.field == "action":
        target.action = "wait" if original != "wait" else "manoeuvre"
        described = f"action {original!r} -> {target.action!r}"
    else:
        target.rationale = request.replacement_rationale
        described = "rationale rewritten"

    valid, problems = shadow.verify()
    after_valid, _ = log.verify()

    return AuditTamperDrill(
        index=request.index,
        edit=described,
        chain_valid_before=before_valid,
        chain_valid_after_edit=valid,
        problems=problems,
        live_log_untouched=after_valid and before_valid,
        merkle_root_sealed=shadow.merkle_root(),
        merkle_root_from_content=shadow.merkle_root(from_content=True),
    )


# --------------------------------------------------------------------------
# Measured artefacts, served rather than transcribed
# --------------------------------------------------------------------------
@router.get("/artifacts/{name}")
def read_artifact(name: str) -> dict:
    """Serve a measured artefact to the interface.

    The interface renders figures from these directly. Copying numbers into
    the frontend is how the demonstration guidance went stale once already;
    serving the artefact means there is only ever one copy of a result.
    """
    allowed = {"calibration", "replay", "replay_trace", "information_ceiling",
               "demo_narrative", "zero_miss_sweep", "forecaster", "baseline"}
    if name not in allowed:
        raise HTTPException(status_code=404, detail=f"unknown artefact {name!r}")
    state = get_state()
    path = state.root / "artifacts" / f"{name}.json"
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"{name}.json has not been generated -- run `make all`",
        )
    return json.loads(path.read_text())


def _default_profile(norad_id: int) -> SpacecraftProfile:
    """A representative university cubesat, used when nothing is registered.

    Chosen so the demonstration works out of the box, and stated explicitly so
    nobody mistakes it for a real registration.
    """
    return SpacecraftProfile(
        norad_id=norad_id,
        name="Demonstration cubesat (3U, chemical)",
        hard_body_radius_m=1.5,
        delta_v_budget_m_s=15.0,
        propulsion_type="chemical",
        # 1e-6, not the 1e-4 an operator might more typically declare, because
        # the chance-constraint level shipped in the engine is tuned *against a
        # threshold*: it constrains P(final risk >= profile.risk_threshold).
        # DEFAULT_CHANCE_CONSTRAINT_TAU was selected and validated at 1e-6, so
        # a demo declaring 1e-4 would apply that level to a far rarer event and
        # the constraint would essentially never bind -- the demonstration
        # would quietly not be running the policy that was measured.
        risk_threshold=1e-6,
        mission_months_remaining=24.0,
        expected_events_per_year=2.0,
    )


app.include_router(router, prefix="/api")
