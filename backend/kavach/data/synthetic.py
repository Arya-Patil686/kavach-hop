"""Synthetic CDM sequence generation (dataset D4).

Built on the Kessler library, ESA's open tooling for spacecraft collision
avoidance, which supplies a CCSDS-conformant Conjunction Data Message object
and instrument models whose measurement covariances are calibrated against the
Kelvins distributions.

Why this is needed
------------------
The corpus is brutally imbalanced. Of 8,892 scoreable events, 93 are high risk
and 6 reach 1e-4. Two things follow, and this module addresses both:

**Class augmentation.** Ninety-three examples is not many to learn a tail from.
Synthetic high-risk sequences add training signal in the region where the real
data is thinnest.

**Abstention stress-testing.** Novelty N4 claims the system escalates rather
than guessing when an event lies outside what it has seen. That claim is
untestable on the historical record, because the historical record *is* the
training distribution. Geometries absent from it have to be constructed.

How the sequences are built
---------------------------
Conditional generation from a real template. A genuine event is drawn from the
corpus and its physics-bearing fields are overwritten with a synthetic
trajectory, while ancillary columns -- space weather indices, observation
counts, orbit-determination spans -- are kept from the template.

That choice is deliberate. Generating all 103 columns from scratch would mean
inventing a joint distribution over fields we have no model for, and the
resulting rows would be detectably synthetic in ways that have nothing to do
with the physics we actually want to vary. Conditioning on a real row keeps
every nuisance field on its true manifold.

The synthetic trajectory itself is closed on Layer A: at each step the
covariance and miss distance are set, and the reported risk is computed by the
same :func:`collision_probability` the rest of the system uses. So a synthetic
event is internally consistent with our own physics by construction, rather
than carrying a risk number pasted on from a separate model.

Honesty boundary
----------------
Synthetic events are for **training augmentation and stress-testing only**.
They never enter an evaluation split. Every function here stamps its output
with ``is_synthetic = 1`` so that a mix-up is detectable rather than silent,
and :func:`assert_no_synthetic_leakage` exists to be called before scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..astro.pc import collision_probability

__all__ = [
    "SyntheticConfig",
    "generate_high_risk_events",
    "generate_out_of_distribution_cases",
    "assert_no_synthetic_leakage",
    "KESSLER_RADAR_COVARIANCE_RTN",
    "KESSLER_GNSS_COVARIANCE_RTN",
]

# Instrument covariances from Kessler's observation models, in RTN, as
# variances of (r, t, n, rdot, tdot, ndot). Imported lazily below so the module
# still works if Kessler is absent, but these are the calibrated numbers the
# library ships and the values are recorded here so the provenance of the noise
# floor is visible without reading Kessler's source.
KESSLER_RADAR_COVARIANCE_RTN = (4.0e2, 2.5e5, 1.0e0, 1e-8, 1e-8, 1e-8)
KESSLER_GNSS_COVARIANCE_RTN = (1e-18, 1.342107e-06, 3.517657e-09, 1e-18, 1e-18, 1e-18)


def _kessler_instrument(kind: str) -> tuple[float, ...]:
    """Fetch instrument covariance from Kessler, falling back to the constants.

    Reading it from the installed library rather than hard-coding it means the
    generator tracks Kessler if its calibration is ever updated. The fallback
    exists so a contributor without Kessler installed can still run the tests.
    """
    try:
        from kessler.observation_model import GNSS, Radar

        instrument = Radar() if kind == "radar" else GNSS()
        covariance = instrument._instrument_characteristics["covariance_rtn"]
        return tuple(float(v) for v in np.asarray(covariance).ravel())
    except Exception:
        return (
            KESSLER_RADAR_COVARIANCE_RTN if kind == "radar" else KESSLER_GNSS_COVARIANCE_RTN
        )


@dataclass
class SyntheticConfig:
    """Generator settings, calibrated against the real high-risk population.

    Defaults are the measured statistics of the 93 genuinely high-risk events
    in the Kelvins corpus, not guesses:

    ==========================  ========  ==========  =========
    quantity                    p10       median      p90
    ==========================  ========  ==========  =========
    CDMs per event              1         9           15
    miss distance (m)           292       1,929       14,419
    relative speed (m/s)        3,694     12,872      14,872
    primary sigma_r (m)         1.7       5.3         8.7
    secondary sigma_t (m)       1,433     8,424       81,356
    Mahalanobis distance        1.8       11.3        63.3
    covariance shrink (last/first)  0.12  0.85        1.01
    ==========================  ========  ==========  =========

    The Mahalanobis figure is the discriminating one: high-risk events sit at a
    median of 11.3 against 62.4 for events that decay to the floor.
    """

    n_cdms_range: tuple[int, int] = (6, 16)
    miss_distance_m_range: tuple[float, float] = (300.0, 12_000.0)
    relative_speed_m_s_range: tuple[float, float] = (3_500.0, 15_000.0)
    primary_sigma_r_m_range: tuple[float, float] = (1.5, 9.0)
    secondary_sigma_t_m_range: tuple[float, float] = (1_400.0, 80_000.0)

    covariance_shrink_range: tuple[float, float] = (0.12, 1.0)
    """How much the secondary's covariance contracts across the sequence as the
    orbit determination improves."""

    hard_body_radius_m: float = 10.0
    """Fallback only. When the template publishes object spans the hard-body
    radius is taken from them instead; see ``span_scale``."""

    span_scale: float = 0.5
    """Combined hard-body radius as a multiple of ``t_span + c_span``.

    0.5 -- the mean of the two spans -- is the convention recovered by fitting
    against ESA's own published collision probabilities in
    ``scripts/validate_pc.py``, and it is what you get if a published span is a
    diameter and the combined hard-body radius is the sum of the two radii.
    """

    target_final_risk_range: tuple[float, float] = (-6.0, -3.5)
    object_type_weights: dict[str, float] = field(
        default_factory=lambda: {"DEBRIS": 0.49, "UNKNOWN": 0.40, "PAYLOAD": 0.10, "ROCKET BODY": 0.01}
    )
    instrument: str = "radar"

    def sample_log_uniform(self, rng: np.random.Generator, bounds: tuple[float, float]) -> float:
        low, high = bounds
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _covariance_from_sigmas(sigma_r: float, sigma_t: float, sigma_n: float) -> np.ndarray:
    """Diagonal RTN position covariance in km^2 from metre standard deviations."""
    return np.diag([(sigma_r / 1000.0) ** 2, (sigma_t / 1000.0) ** 2, (sigma_n / 1000.0) ** 2])


def _synthesise_sequence(
    template: pd.DataFrame,
    config: SyntheticConfig,
    rng: np.random.Generator,
    event_id: int,
    target_final_risk: float,
) -> pd.DataFrame:
    """Overwrite a template event's physics with a synthetic trajectory.

    The encounter *geometry* -- the direction of the relative velocity and the
    shape of the covariance -- is inherited from the template rather than
    invented, and only the scale of the miss distance and the contraction of
    the covariance are synthesised.

    That is not a shortcut, it is the whole correctness argument. An earlier
    version sampled a miss purely radial and a relative velocity purely
    along-track, which sounds harmless and is not: it projects the secondary's
    enormous along-track uncertainty entirely *out* of the encounter plane,
    leaving in-plane sigmas of a few metres. Real conjunctions look nothing
    like that. Measured on the corpus, a genuine high-risk encounter plane has
    sigma of order 17 km by 230 m with an in-plane Mahalanobis distance around
    0.4 -- the miss sits well inside one sigma, which is exactly why the
    probability is high. The invented geometry produced miss distances two
    orders of magnitude too small and could never reach the target risk at all.
    """
    n_cdms = int(rng.integers(*config.n_cdms_range))
    rows = template.iloc[: min(n_cdms, len(template))].copy()
    if len(rows) < n_cdms:
        extra = rows.iloc[[-1]].copy()
        rows = pd.concat([rows] + [extra] * (n_cdms - len(rows)), ignore_index=True)
    rows = rows.reset_index(drop=True)
    n = len(rows)

    seed_row = template.iloc[-1]

    # --- Inherit the real encounter geometry ---------------------------
    direction = np.array(
        [
            float(seed_row.get("relative_position_r", 1.0) or 1.0),
            float(seed_row.get("relative_position_t", 0.0) or 0.0),
            float(seed_row.get("relative_position_n", 0.0) or 0.0),
        ]
    )
    norm = np.linalg.norm(direction)
    direction = direction / norm if norm > 0 else np.array([1.0, 0.0, 0.0])

    velocity = np.array(
        [
            float(seed_row.get("relative_velocity_r", 0.0) or 0.0),
            float(seed_row.get("relative_velocity_t", 1.0) or 1.0),
            float(seed_row.get("relative_velocity_n", 0.0) or 0.0),
        ]
    )
    speed = np.linalg.norm(velocity)
    if speed <= 0:
        velocity, speed = np.array([0.0, 1.0, 0.0]), 1.0
    velocity_unit = velocity / speed
    # Inherit the template's encounter speed with modest jitter. Sampling
    # log-uniformly over the observed range instead put the synthetic median at
    # 7.3 km/s against a real median of 13.2, because the real distribution is
    # strongly left-skewed towards head-on encounters rather than flat in log.
    relative_speed = float(
        np.clip(speed * rng.lognormal(0.0, 0.18), *config.relative_speed_m_s_range)
    )

    def sigma_of(prefix: str, axis: str, fallback: float) -> float:
        value = seed_row.get(f"{prefix}_sigma_{axis}")
        return float(value) if pd.notna(value) and float(value) > 0 else fallback

    base_sigmas = np.array(
        [
            np.hypot(sigma_of("t", "r", 5.0), sigma_of("c", "r", 250.0)),
            np.hypot(sigma_of("t", "t", 15.0), sigma_of("c", "t", 25_000.0)),
            np.hypot(sigma_of("t", "n", 5.0), sigma_of("c", "n", 3_000.0)),
        ]
    )
    # Vary the scale without distorting the shape.
    base_sigmas = base_sigmas * rng.uniform(0.5, 2.0)

    shrink = rng.uniform(*config.covariance_shrink_range)
    sigma_scale = np.geomspace(1.0 / max(shrink, 1e-3), 1.0, n)

    instrument_covariance = _kessler_instrument(config.instrument)
    # Kessler's instrument model floors how well a state can be known; a
    # synthetic covariance tighter than the sensor could deliver is unphysical.
    sigma_floor = np.sqrt(np.array(instrument_covariance[:3], dtype=float))

    # Hard-body radius from the template's published spans where available.
    # A fixed radius is not merely imprecise here, it silently breaks the
    # generator: the maximum reachable probability is hbr^2 / (2 sigma_x
    # sigma_y), so with a covariance of 17 km by 250 m a 10 m radius caps the
    # achievable risk near 1e-5. Targets above that cap cannot be met at any
    # miss distance, and the solver used to answer by collapsing the miss to
    # its lower bound, emitting events with a 20 m miss that no real
    # conjunction resembles.
    t_span = float(seed_row.get("t_span", 0.0) or 0.0)
    c_span = float(seed_row.get("c_span", 0.0) or 0.0)
    hbr_m = (
        config.span_scale * (t_span + c_span)
        if (t_span + c_span) > 0
        else config.hard_body_radius_m
    )
    hbr_km = hbr_m / 1000.0
    v_rel_final = velocity_unit * relative_speed / 1000.0
    final_sigmas = np.maximum(base_sigmas, sigma_floor)

    # Clamp the target to what this geometry can actually reach, rather than
    # asking for the impossible and accepting a degenerate answer.
    reachable = _max_reachable_log_risk(direction, v_rel_final, final_sigmas, hbr_km)
    target_final_risk = min(target_final_risk, reachable - 0.05)

    miss_final = _solve_miss_for_risk(
        target_final_risk, direction, v_rel_final, final_sigmas, hbr_km
    )

    # Earlier messages are noisier and generally further out, converging on the
    # final estimate as the orbit determination settles.
    jitter = rng.normal(0.0, 0.30, size=n) * np.linspace(1.0, 0.05, n)
    approach = np.linspace(rng.uniform(1.0, 2.5), 1.0, n)
    miss = np.clip(miss_final * approach * (1.0 + jitter), 20.0, None)

    time_to_tca = np.linspace(rng.uniform(5.5, 7.0), rng.uniform(2.0, 2.4), n)

    risks, mahalanobis, sigma_rows = [], [], []
    for i in range(n):
        sigmas = np.maximum(base_sigmas * sigma_scale[i], sigma_floor)
        covariance = np.diag((sigmas / 1000.0) ** 2)
        r_rel = direction * miss[i] / 1000.0

        result = collision_probability(r_rel, v_rel_final, covariance, hbr_km)
        risks.append(float(np.log10(max(result.value, 1e-30))))
        # The corpus's own `mahalanobis_distance` is computed by ESA from the
        # full covariance including off-diagonal terms, and its exact
        # definition is not published. We write the 3D diagonal reconstruction
        # instead -- the same quantity, recomputed the same way for real and
        # synthetic rows whenever the two are compared, so the comparison is
        # like for like rather than against a column we cannot reproduce.
        mahalanobis.append(
            float(np.sqrt(np.sum((direction * miss[i] / sigmas) ** 2)))
        )
        sigma_rows.append(sigmas)

    sigma_rows = np.asarray(sigma_rows)

    rows["event_id"] = event_id
    rows["time_to_tca"] = time_to_tca
    rows["risk"] = risks
    rows["miss_distance"] = miss
    rows["relative_speed"] = relative_speed
    rows["relative_position_r"] = miss * direction[0]
    rows["relative_position_t"] = miss * direction[1]
    rows["relative_position_n"] = miss * direction[2]
    rows["relative_velocity_r"] = relative_speed * velocity_unit[0]
    rows["relative_velocity_t"] = relative_speed * velocity_unit[1]
    rows["relative_velocity_n"] = relative_speed * velocity_unit[2]
    # Split the combined sigma back into the two objects in the template's
    # proportion, so the per-object columns stay mutually consistent.
    for axis_index, axis in enumerate("rtn"):
        primary = sigma_of("t", axis, 5.0)
        secondary = sigma_of("c", axis, 1000.0)
        total = np.hypot(primary, secondary) or 1.0
        rows[f"t_sigma_{axis}"] = sigma_rows[:, axis_index] * primary / total
        rows[f"c_sigma_{axis}"] = sigma_rows[:, axis_index] * secondary / total
    rows["mahalanobis_distance"] = mahalanobis
    rows["c_object_type"] = rng.choice(
        list(config.object_type_weights),
        p=np.array(list(config.object_type_weights.values()))
        / sum(config.object_type_weights.values()),
    )
    rows["is_synthetic"] = 1

    return rows


def _max_reachable_log_risk(
    direction: np.ndarray,
    v_rel_km_s: np.ndarray,
    sigmas_m: np.ndarray,
    hbr_km: float,
) -> float:
    """Highest log10 probability this geometry can reach, at zero miss distance.

    Probability is monotone decreasing in miss distance, so evaluating at
    (essentially) zero gives the ceiling. Knowing the ceiling is what lets the
    generator ask for a target it can actually hit.
    """
    covariance = np.diag((np.asarray(sigmas_m, dtype=float) / 1000.0) ** 2)
    result = collision_probability(
        direction * 1e-9, v_rel_km_s, covariance, hbr_km
    )
    return float(np.log10(max(result.value, 1e-30)))


def _solve_miss_for_risk(
    target_log_risk: float,
    direction: np.ndarray,
    v_rel_km_s: np.ndarray,
    sigmas_m: np.ndarray,
    hbr_km: float,
) -> float:
    """Miss distance along ``direction`` whose collision probability hits the target.

    Geometric bisection on the monotone relationship between miss distance and
    probability, evaluated with the project's own Foster integral. Closing the
    loop this way means a synthetic event labelled ``1e-5`` genuinely *is*
    ``1e-5`` under the same physics the decision engine uses, rather than
    carrying a label from a different model than the one being trained.
    """
    covariance = np.diag((np.asarray(sigmas_m, dtype=float) / 1000.0) ** 2)

    def log_risk_at(miss_m: float) -> float:
        result = collision_probability(
            direction * miss_m / 1000.0, v_rel_km_s, covariance, hbr_km
        )
        return float(np.log10(max(result.value, 1e-30)))

    lo, hi = 1.0, 500_000.0
    if log_risk_at(lo) < target_log_risk:
        # Even a head-on geometry cannot reach the target with this covariance;
        # return the closest achievable rather than silently pretending.
        return lo
    if log_risk_at(hi) > target_log_risk:
        return hi

    for _ in range(80):
        mid = float(np.sqrt(lo * hi))
        if log_risk_at(mid) > target_log_risk:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1.0001:
            break
    return float(np.sqrt(lo * hi))


def generate_high_risk_events(
    template_frame: pd.DataFrame,
    n_events: int,
    *,
    config: SyntheticConfig | None = None,
    seed: int = 0,
    first_event_id: int = 1_000_000,
) -> pd.DataFrame:
    """Generate synthetic high-risk CDM sequences for class augmentation.

    ``template_frame`` supplies the real events whose ancillary columns are
    reused. Event ids start at ``first_event_id`` so synthetic events can never
    collide with real ones in a concatenated frame.
    """
    config = config or SyntheticConfig()
    rng = np.random.default_rng(seed)

    template_ids = template_frame["event_id"].unique()
    if len(template_ids) == 0:
        raise ValueError("template frame contains no events")

    generated = []
    for i in range(n_events):
        template_id = rng.choice(template_ids)
        template = template_frame[template_frame["event_id"] == template_id]
        template = template.sort_values("time_to_tca", ascending=False)

        target = rng.uniform(*config.target_final_risk_range)
        generated.append(
            _synthesise_sequence(template, config, rng, first_event_id + i, target)
        )

    return pd.concat(generated, ignore_index=True)


@dataclass
class OutOfDistributionCase:
    """One constructed geometry the abstention gate ought to refuse."""

    name: str
    description: str
    expected_reason: str
    frame: pd.DataFrame
    covariance: np.ndarray
    relative_speed_km_s: float
    object_type: str


def generate_out_of_distribution_cases(
    template_frame: pd.DataFrame,
    *,
    seed: int = 0,
) -> list[OutOfDistributionCase]:
    """Construct geometries absent from the historical record.

    Each case targets one specific failure the abstention gate claims to
    catch. They are deliberately physical situations rather than random noise:
    a gate that only rejects garbage is not evidence that it would reject a
    real event it has no business judging.
    """
    rng = np.random.default_rng(seed)
    config = SyntheticConfig()
    template_id = template_frame["event_id"].unique()[0]
    template = template_frame[template_frame["event_id"] == template_id].sort_values(
        "time_to_tca", ascending=False
    )

    base = _synthesise_sequence(template, config, rng, 2_000_000, -5.0)
    cases: list[OutOfDistributionCase] = []

    # 1. A loitering encounter. The rectilinear model underpinning the Foster
    #    integral assumes the objects sweep past each other; at metres per
    #    second they linger and orbital curvature matters.
    cases.append(
        OutOfDistributionCase(
            name="loitering_encounter",
            description="Relative speed of 10 m/s, as in a rendezvous or a co-orbiting pair",
            expected_reason="rectilinear",
            frame=base.copy(),
            covariance=np.diag([1e-4, 4e-4, 1e-4]),
            relative_speed_km_s=0.01,
            object_type="PAYLOAD",
        )
    )

    # 2. A covariance that is not positive semi-definite. Real CDMs occasionally
    #    carry these through arithmetic or transcription faults, and the
    #    encounter-plane projection is meaningless for them.
    bad = base.copy()
    cases.append(
        OutOfDistributionCase(
            name="non_psd_covariance",
            description="Combined covariance with a negative eigenvalue",
            expected_reason="positive semi-definite",
            frame=bad,
            covariance=np.diag([1e-4, -2e-4, 1e-4]),
            relative_speed_km_s=12.0,
            object_type="DEBRIS",
        )
    )

    # 3. A numerically singular covariance: one axis known to millimetres and
    #    another to kilometres, which makes the projection ill-conditioned.
    cases.append(
        OutOfDistributionCase(
            name="ill_conditioned_covariance",
            description="Condition number beyond 1e12 across the covariance axes",
            expected_reason="ill-conditioned",
            frame=base.copy(),
            covariance=np.diag([1e-16, 1e2, 1e-16]),
            relative_speed_km_s=12.0,
            object_type="DEBRIS",
        )
    )

    # 4. An object class the model never saw.
    cases.append(
        OutOfDistributionCase(
            name="unknown_object_class",
            description="Secondary of a class absent from the training corpus",
            expected_reason="object class",
            frame=base.copy(),
            covariance=np.diag([1e-4, 4e-4, 1e-4]),
            relative_speed_km_s=12.0,
            object_type="ACTIVE DEBRIS REMOVAL VEHICLE",
        )
    )

    # 5. A geometry far outside the feature manifold: a covariance three orders
    #    of magnitude tighter than anything in the corpus, which is what a
    #    GNSS-equipped cooperative secondary would actually deliver.
    tight = base.copy()
    for column, factor in (
        ("c_sigma_r", 1e-3), ("c_sigma_t", 1e-3), ("c_sigma_n", 1e-3),
        ("t_sigma_r", 1e-2), ("t_sigma_t", 1e-2), ("t_sigma_n", 1e-2),
    ):
        tight[column] = tight[column] * factor
    tight["mahalanobis_distance"] = tight["mahalanobis_distance"] * 1e3
    cases.append(
        OutOfDistributionCase(
            name="gnss_grade_covariance",
            description="Cooperative secondary with GNSS-grade state knowledge",
            expected_reason="training distribution",
            frame=tight,
            covariance=np.diag([1e-10, 4e-10, 1e-10]),
            relative_speed_km_s=12.0,
            object_type="PAYLOAD",
        )
    )

    return cases


def assert_no_synthetic_leakage(frame: pd.DataFrame, context: str = "evaluation") -> None:
    """Raise if synthetic rows have reached a frame that must be real.

    Called before any scoring path. Augmented data improving a score it also
    contaminated is the single most embarrassing way to lose an argument with a
    judge, so the check is an assertion rather than a warning.
    """
    if "is_synthetic" not in frame.columns:
        return
    n = int(pd.to_numeric(frame["is_synthetic"], errors="coerce").fillna(0).sum())
    if n:
        raise AssertionError(
            f"{n} synthetic CDM rows reached {context}; synthetic data is for "
            "training augmentation and stress-testing only"
        )
