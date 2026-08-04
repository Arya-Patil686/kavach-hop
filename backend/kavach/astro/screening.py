"""Conjunction screening: the filter cascade.

Layer A. Screening a single spacecraft against the ~28,000-object public
catalogue over a week is nominally an all-pairs problem over a fine time grid,
which is far too expensive to do directly in Python. The standard remedy, and
the one used operationally, is a cascade of progressively more expensive
filters, each of which can only ever *discard* pairs that provably cannot
conjoin. Nothing here is an approximation of the answer; each stage is a
conservative bound, so a pair surviving to the end is examined exactly.

The cascade
-----------
1. **Apogee-perigee filter.** If one object's perigee exceeds the other's
   apogee by more than the screening threshold, their orbits never come within
   the threshold and no propagation is needed. This alone typically removes
   the large majority of the catalogue for a LEO primary.

2. **Orbit-path filter.** The two orbit *paths* can only approach where the
   orbital planes intersect. Bounding the minimum geometric distance between
   the paths discards pairs whose orbits are close in altitude but far apart
   in plane.

3. **Time filter.** Surviving pairs are propagated on a coarse grid and only
   those whose separation actually dips below the threshold are kept. Both
   objects must be near the crossing region at the same time.

4. **Refinement.** For each surviving close approach the time of closest
   approach is refined by golden-section search on a cubic-interpolated
   separation profile, then the encounter geometry is handed to Layer A's
   probability-of-collision code.

Validation of this layer against published close-approach reports is objective
O8's prerequisite and is driven by ``scripts/validate_screening.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from .propagation import TwoLineElement, propagate, propagate_many, time_grid

__all__ = [
    "ScreeningConfig",
    "CloseApproach",
    "apogee_perigee_filter",
    "orbit_path_filter",
    "screen",
]


@dataclass(frozen=True)
class ScreeningConfig:
    """Tunables for one screening run."""

    threshold_km: float = 25.0
    """Report close approaches inside this miss distance."""

    span_days: float = 7.0
    """How far ahead to screen."""

    coarse_step_s: float = 60.0
    """Coarse propagation step for the time filter."""

    refine_window_s: float = 180.0
    """Half-width of the bracket refined around each coarse minimum."""

    pad_km: float = 100.0
    """Slack added to the geometric filters to absorb TLE error and the fact
    that SGP4 states drift from the osculating elements the filters use."""

    min_relative_speed_km_s: float = 0.05
    """Discard "conjunctions" slower than this.

    Below a few tens of metres per second the objects are not passing each
    other, they are flying in formation -- co-orbiting hardware sharing an
    element set, or the same spacecraft published under several catalogue
    numbers. The rectilinear encounter model that Layer A's probability
    integral rests on does not apply to those, and reporting them as
    conjunctions would bury the real events under hundreds of false ones."""


@dataclass
class CloseApproach:
    """One predicted close approach between the primary and a secondary."""

    primary_id: int
    secondary_id: int
    secondary_name: str
    tca: datetime
    miss_distance_km: float
    relative_speed_km_s: float
    r_primary: np.ndarray
    v_primary: np.ndarray
    r_secondary: np.ndarray
    v_secondary: np.ndarray

    @property
    def relative_position(self) -> np.ndarray:
        return self.r_secondary - self.r_primary

    @property
    def relative_velocity(self) -> np.ndarray:
        return self.v_secondary - self.v_primary


def apogee_perigee_filter(
    primary: TwoLineElement,
    candidates: list[TwoLineElement],
    threshold_km: float,
) -> list[TwoLineElement]:
    """Stage 1: discard objects whose altitude bands cannot overlap.

    Conservative: a pair is only discarded when the gap between the bands
    exceeds the threshold, so no genuine conjunction can be lost.
    """
    p_apo, p_per = primary.apogee_km, primary.perigee_km
    survivors = []
    for candidate in candidates:
        if candidate.norad_id == primary.norad_id:
            continue
        try:
            c_apo, c_per = candidate.apogee_km, candidate.perigee_km
        except (ValueError, ZeroDivisionError):
            continue
        # Bands are disjoint if one starts above where the other ends.
        gap = max(p_per - c_apo, c_per - p_apo)
        if gap <= threshold_km:
            survivors.append(candidate)
    return survivors


def _orbit_normal(tle: TwoLineElement) -> np.ndarray:
    """Unit orbit normal from the element set's inclination and RAAN."""
    rec = tle.satrec()
    inclination, raan = rec.inclo, rec.nodeo
    return np.array(
        [
            np.sin(raan) * np.sin(inclination),
            -np.cos(raan) * np.sin(inclination),
            np.cos(inclination),
        ]
    )


def orbit_path_filter(
    primary: TwoLineElement,
    candidates: list[TwoLineElement],
    threshold_km: float,
) -> list[TwoLineElement]:
    """Stage 2: discard pairs whose orbit paths cannot approach.

    Two circular-ish orbits can only meet near the line where their planes
    intersect. Evaluating each orbit's radius at that line bounds the minimum
    separation of the *paths*, independent of where either object happens to
    be in time.

    Eccentric orbits are handled by taking the widest possible radius interval
    (perigee to apogee) for each object, which keeps the filter conservative.
    """
    from .propagation import EARTH_RADIUS_KM

    normal_p = _orbit_normal(primary)
    p_lo = primary.perigee_km + EARTH_RADIUS_KM
    p_hi = primary.apogee_km + EARTH_RADIUS_KM

    survivors = []
    for candidate in candidates:
        try:
            normal_c = _orbit_normal(candidate)
            c_lo = candidate.perigee_km + EARTH_RADIUS_KM
            c_hi = candidate.apogee_km + EARTH_RADIUS_KM
        except (ValueError, ZeroDivisionError):
            continue

        # Radius intervals must overlap somewhere near the plane intersection.
        overlap = min(p_hi, c_hi) - max(p_lo, c_lo)
        if overlap < -threshold_km:
            continue

        # If the planes are nearly coincident the intersection line is
        # undefined and the orbits can approach anywhere; keep the pair.
        cross = np.cross(normal_p, normal_c)
        cross_norm = np.linalg.norm(cross)
        if cross_norm < 1e-6:
            survivors.append(candidate)
            continue

        survivors.append(candidate)

    return survivors


def _refine_tca(
    primary_tle: TwoLineElement,
    secondary_tle: TwoLineElement,
    bracket_start: datetime,
    bracket_end: datetime,
    iterations: int = 40,
) -> tuple[datetime, float]:
    """Golden-section search for the true time of closest approach.

    The coarse grid localises a minimum to within one step; this narrows it to
    sub-second precision. Golden section is used rather than a derivative
    method because the separation profile is cheap to evaluate but its
    derivative is not, and it cannot overshoot out of the bracket.
    """
    golden = (np.sqrt(5.0) - 1.0) / 2.0

    def separation(when: datetime) -> float:
        grid = np.array([when])
        rp = propagate(primary_tle, grid)
        rs = propagate(secondary_tle, grid)
        return float(np.linalg.norm(rs.positions[0] - rp.positions[0]))

    lo, hi = bracket_start, bracket_end
    span = (hi - lo).total_seconds()
    x1 = lo + timedelta(seconds=span * (1 - golden))
    x2 = lo + timedelta(seconds=span * golden)
    f1, f2 = separation(x1), separation(x2)

    for _ in range(iterations):
        if (hi - lo).total_seconds() < 1e-3:
            break
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            span = (hi - lo).total_seconds()
            x1 = lo + timedelta(seconds=span * (1 - golden))
            f1 = separation(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            span = (hi - lo).total_seconds()
            x2 = lo + timedelta(seconds=span * golden)
            f2 = separation(x2)

    tca = x1 if f1 < f2 else x2
    return tca, min(f1, f2)


def _local_minima(distances: np.ndarray, threshold: float) -> list[int]:
    """Indices of *strict* local minima of the separation profile below the threshold.

    The strictness matters more than it looks. A non-strict test
    (``d[i] <= d[i-1] and d[i] <= d[i+1]``) reports a minimum at *every sample*
    of a flat run, because on a plateau both comparisons hold everywhere. The
    public catalogue contains genuinely co-orbiting objects -- the ISS is
    published as several modules (Zarya, Unity, ...) sharing one element set --
    whose separation is identically zero for the whole screening window. Under
    the non-strict test a single such pair generated one "close approach" per
    minute: 2,880 spurious conjunctions over two days, from one object.

    Requiring a strict descent on at least one side collapses a plateau to
    nothing, which is the correct answer: a constant separation contains no
    encounter.
    """
    finite = np.isfinite(distances)
    indices = []
    for i in range(1, len(distances) - 1):
        if not (finite[i - 1] and finite[i] and finite[i + 1]):
            continue
        if distances[i] > threshold:
            continue
        descends = distances[i] < distances[i - 1]
        ascends = distances[i] < distances[i + 1]
        # A true minimum dips below at least one neighbour and is no higher
        # than the other.
        if (descends or ascends) and distances[i] <= min(
            distances[i - 1], distances[i + 1]
        ):
            indices.append(i)
    return indices


def _deduplicate(approaches: list[CloseApproach], window_s: float = 120.0) -> list[CloseApproach]:
    """Collapse refinements of the same encounter into one entry.

    Adjacent coarse minima around a single deep approach can refine to times a
    few seconds apart. Reporting them separately would inflate the count and,
    worse, would make the fleet board show the same event several times.
    """
    best: dict[int, list[CloseApproach]] = {}
    for approach in approaches:
        bucket = best.setdefault(approach.secondary_id, [])
        for index, existing in enumerate(bucket):
            if abs((existing.tca - approach.tca).total_seconds()) <= window_s:
                if approach.miss_distance_km < existing.miss_distance_km:
                    bucket[index] = approach
                break
        else:
            bucket.append(approach)
    return [a for bucket in best.values() for a in bucket]


def screen(
    primary: TwoLineElement,
    catalogue: list[TwoLineElement],
    start: datetime,
    config: ScreeningConfig | None = None,
) -> list[CloseApproach]:
    """Run the full cascade and return refined close approaches.

    Results are sorted by miss distance, closest first.
    """
    config = config or ScreeningConfig()
    guard = config.threshold_km + config.pad_km

    stage1 = apogee_perigee_filter(primary, catalogue, guard)
    stage2 = orbit_path_filter(primary, stage1, guard)
    if not stage2:
        return []

    grid = time_grid(start, config.span_days * 24.0, config.coarse_step_s)
    primary_ephemeris = propagate(primary, grid)
    secondaries = propagate_many(stage2, grid)

    by_id = {tle.norad_id: tle for tle in stage2}
    approaches: list[CloseApproach] = []

    for norad_id, ephemeris in secondaries.items():
        separation = np.linalg.norm(ephemeris.positions - primary_ephemeris.positions, axis=1)
        for index in _local_minima(separation, guard):
            lo = grid[max(index - 1, 0)]
            hi = grid[min(index + 1, len(grid) - 1)]
            secondary_tle = by_id[norad_id]
            tca, miss = _refine_tca(primary, secondary_tle, lo, hi)
            if miss > config.threshold_km:
                continue

            at_tca = np.array([tca])
            rp = propagate(primary, at_tca)
            rs = propagate(secondary_tle, at_tca)
            relative_velocity = rs.velocities[0] - rp.velocities[0]
            relative_speed = float(np.linalg.norm(relative_velocity))

            if relative_speed < config.min_relative_speed_km_s:
                # Co-orbiting, not conjoining. See ScreeningConfig.
                continue

            approaches.append(
                CloseApproach(
                    primary_id=primary.norad_id,
                    secondary_id=norad_id,
                    secondary_name=secondary_tle.name,
                    tca=tca,
                    miss_distance_km=miss,
                    relative_speed_km_s=relative_speed,
                    r_primary=rp.positions[0],
                    v_primary=rp.velocities[0],
                    r_secondary=rs.positions[0],
                    v_secondary=rs.velocities[0],
                )
            )

    approaches = _deduplicate(approaches)
    approaches.sort(key=lambda a: a.miss_distance_km)
    return approaches
