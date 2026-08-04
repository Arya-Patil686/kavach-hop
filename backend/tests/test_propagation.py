"""Tests for SGP4 propagation and the screening filter cascade.

The screening layer is only allowed to *discard* pairs that provably cannot
conjoin. The tests that matter here are therefore the ones asserting that a
filter never removes a true close approach, because a filter that is merely
fast is worthless and a filter that is silently over-aggressive produces a demo
that confidently reports nothing.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from kavach.astro.propagation import (
    EARTH_RADIUS_KM,
    TwoLineElement,
    parse_tle_catalogue,
    propagate,
    propagate_many,
    time_grid,
)
from kavach.astro.screening import (
    ScreeningConfig,
    apogee_perigee_filter,
    orbit_path_filter,
    screen,
)

# The ISS, a well-known element set with an unambiguous orbit.
ISS_TLE = TwoLineElement(
    name="ISS (ZARYA)",
    norad_id=25544,
    line1="1 25544U 98067A   24001.50000000  .00016717  00000-0  30777-3 0  9993",
    line2="2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49514467 10000",
)

# A second object at the *same altitude* as the primary but in a near-polar
# plane. The shared mean motion is deliberate: it puts the object in the same
# altitude shell so the apogee-perigee filter cannot discard it, which is what
# makes it a useful probe of the orbit-path stage.
POLAR_TLE = TwoLineElement(
    name="POLAR TEST",
    norad_id=99999,
    line1="1 99999U 20001A   24001.50000000  .00000000  00000-0  00000-0 0  9999",
    line2="2 99999  98.7000 100.0000 0001000  90.0000 270.0000 15.49514467 10000",
)

EPOCH = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class TestTleParsing:
    def test_parses_three_line_format(self):
        text = f"{ISS_TLE.name}\n{ISS_TLE.line1}\n{ISS_TLE.line2}\n"
        parsed = parse_tle_catalogue(text)
        assert len(parsed) == 1
        assert parsed[0].norad_id == 25544
        assert parsed[0].name == "ISS (ZARYA)"

    def test_parses_bare_two_line_format(self):
        parsed = parse_tle_catalogue(f"{ISS_TLE.line1}\n{ISS_TLE.line2}\n")
        assert len(parsed) == 1
        assert parsed[0].norad_id == 25544

    def test_skips_malformed_entries_without_failing(self):
        """One truncated record must not take down a whole screening run."""
        text = (
            "GARBAGE SATELLITE\n"
            "1 THIS IS NOT A VALID TLE LINE\n"
            "2 NEITHER IS THIS\n"
            f"{ISS_TLE.name}\n{ISS_TLE.line1}\n{ISS_TLE.line2}\n"
        )
        parsed = parse_tle_catalogue(text)
        assert [p.norad_id for p in parsed] == [25544]

    def test_empty_input_yields_no_elements(self):
        assert parse_tle_catalogue("") == []


class TestOrbitGeometry:
    def test_iss_semi_major_axis_is_physical(self):
        """The ISS orbits a few hundred km up; anything else means a unit error."""
        altitude = ISS_TLE.semi_major_axis_km - EARTH_RADIUS_KM
        assert 300.0 < altitude < 500.0

    def test_apogee_is_above_perigee(self):
        assert ISS_TLE.apogee_km > ISS_TLE.perigee_km

    def test_near_circular_orbit_has_small_apsis_spread(self):
        assert ISS_TLE.apogee_km - ISS_TLE.perigee_km < 50.0


class TestPropagation:
    def test_propagated_radius_is_consistent_with_the_element_set(self):
        grid = time_grid(EPOCH, 2.0, 60.0)
        ephemeris = propagate(ISS_TLE, grid)

        radii = ephemeris.radii
        assert np.all(np.isfinite(radii))
        assert radii.min() > EARTH_RADIUS_KM + ISS_TLE.perigee_km - 60.0
        assert radii.max() < EARTH_RADIUS_KM + ISS_TLE.apogee_km + 60.0

    def test_orbital_period_matches_the_mean_motion(self):
        """Radius should return to its starting value after one period."""
        rec = ISS_TLE.satrec()
        period_s = 2 * np.pi / (rec.no_kozai / 60.0)
        assert 5400.0 < period_s < 5800.0

        grid = np.array([EPOCH, EPOCH + timedelta(seconds=period_s)])
        ephemeris = propagate(ISS_TLE, grid)
        separation = np.linalg.norm(ephemeris.positions[1] - ephemeris.positions[0])
        assert separation < 50.0

    def test_speed_is_physically_plausible_for_leo(self):
        grid = time_grid(EPOCH, 1.0, 120.0)
        speeds = np.linalg.norm(propagate(ISS_TLE, grid).velocities, axis=1)
        assert np.all((speeds > 7.0) & (speeds < 8.5))

    def test_vectorised_propagation_matches_single_object(self):
        grid = time_grid(EPOCH, 1.0, 300.0)
        one = propagate(ISS_TLE, grid)
        many = propagate_many([ISS_TLE, POLAR_TLE], grid)

        assert set(many) == {25544, 99999}
        np.testing.assert_allclose(many[25544].positions, one.positions, rtol=1e-9, atol=1e-9)


class TestFilterCascade:
    def test_apogee_perigee_filter_keeps_objects_in_the_same_shell(self):
        survivors = apogee_perigee_filter(ISS_TLE, [POLAR_TLE], threshold_km=25.0)
        assert [s.norad_id for s in survivors] == [99999]

    def test_apogee_perigee_filter_discards_a_distant_shell(self):
        geo = TwoLineElement(
            name="GEO TEST",
            norad_id=88888,
            line1="1 88888U 20002A   24001.50000000  .00000000  00000-0  00000-0 0  9999",
            line2="2 88888   0.0500 100.0000 0001000  90.0000 270.0000  1.00270000 10000",
        )
        assert apogee_perigee_filter(ISS_TLE, [geo], threshold_km=25.0) == []

    def test_filter_never_returns_the_primary_itself(self):
        survivors = apogee_perigee_filter(ISS_TLE, [ISS_TLE, POLAR_TLE], threshold_km=25.0)
        assert 25544 not in [s.norad_id for s in survivors]

    def test_orbit_path_filter_is_conservative(self):
        """Whatever survives stage 1 in the same shell must survive stage 2."""
        stage1 = apogee_perigee_filter(ISS_TLE, [POLAR_TLE], threshold_km=125.0)
        stage2 = orbit_path_filter(ISS_TLE, stage1, threshold_km=125.0)
        assert [s.norad_id for s in stage2] == [99999]

    def test_a_known_close_approach_survives_the_whole_cascade(self):
        """A co-orbital trailing object is a real conjunction and must not be filtered out.

        This is the property that matters: the cascade exists to save time, and
        it is only allowed to do so by discarding pairs that cannot possibly
        conjoin. A leading-phase copy of the primary certainly can.
        """
        trailing = TwoLineElement(
            name="TRAILING COPY",
            norad_id=77777,
            line1=ISS_TLE.line1.replace("25544U 98067A", "77777U 98067Z"),
            # Same orbit, shifted slightly in mean anomaly.
            line2=ISS_TLE.line2.replace("325.0288", "325.5288").replace(
                "2 25544", "2 77777"
            ),
        )
        stage1 = apogee_perigee_filter(ISS_TLE, [trailing], threshold_km=25.0)
        assert [s.norad_id for s in stage1] == [77777]
        stage2 = orbit_path_filter(ISS_TLE, stage1, threshold_km=25.0)
        assert [s.norad_id for s in stage2] == [77777]


class TestScreening:
    def test_screening_finds_a_manufactured_close_approach(self):
        """A near-copy of the primary must be reported as a close approach."""
        trailing = TwoLineElement(
            name="TRAILING COPY",
            norad_id=77777,
            line1=ISS_TLE.line1.replace("25544U 98067A", "77777U 98067Z"),
            line2=ISS_TLE.line2.replace("325.0288", "325.0300").replace("2 25544", "2 77777"),
        )
        config = ScreeningConfig(
            threshold_km=50.0, span_days=0.5, coarse_step_s=60.0,
            min_relative_speed_km_s=0.0,
        )
        approaches = screen(ISS_TLE, [trailing], EPOCH, config)

        assert approaches, "screening found no conjunction with a near-copy of the primary"
        closest = approaches[0]
        assert closest.secondary_id == 77777
        assert closest.miss_distance_km <= 50.0
        assert closest.tca >= EPOCH

    def test_screening_reports_nothing_for_a_distant_object(self):
        geo = TwoLineElement(
            name="GEO TEST",
            norad_id=88888,
            line1="1 88888U 20002A   24001.50000000  .00000000  00000-0  00000-0 0  9999",
            line2="2 88888   0.0500 100.0000 0001000  90.0000 270.0000  1.00270000 10000",
        )
        config = ScreeningConfig(threshold_km=25.0, span_days=0.5)
        assert screen(ISS_TLE, [geo], EPOCH, config) == []

    def test_refined_tca_is_a_true_local_minimum(self):
        """The refinement must land on a minimum, not merely near one."""
        trailing = TwoLineElement(
            name="TRAILING COPY",
            norad_id=77777,
            line1=ISS_TLE.line1.replace("25544U 98067A", "77777U 98067Z"),
            line2=ISS_TLE.line2.replace("325.0288", "325.0300").replace("2 25544", "2 77777"),
        )
        config = ScreeningConfig(
            threshold_km=50.0, span_days=0.5, min_relative_speed_km_s=0.0,
        )
        approaches = screen(ISS_TLE, [trailing], EPOCH, config)
        assert approaches
        closest = approaches[0]

        for offset in (-5.0, -1.0, 1.0, 5.0):
            grid = np.array([closest.tca + timedelta(seconds=offset)])
            primary = propagate(ISS_TLE, grid)
            secondary = propagate(trailing, grid)
            nearby = float(np.linalg.norm(secondary.positions[0] - primary.positions[0]))
            assert nearby >= closest.miss_distance_km - 1e-6, f"offset {offset}s is closer"

    def test_results_are_sorted_by_miss_distance(self):
        config = ScreeningConfig(threshold_km=2000.0, span_days=0.3, coarse_step_s=120.0)
        approaches = screen(ISS_TLE, [POLAR_TLE], EPOCH, config)
        distances = [a.miss_distance_km for a in approaches]
        assert distances == sorted(distances)

    def test_relative_state_is_consistent_with_reported_miss_distance(self):
        """The reported scalars must match the vectors they were derived from."""
        trailing = TwoLineElement(
            name="TRAILING COPY",
            norad_id=77777,
            line1=ISS_TLE.line1.replace("25544U 98067A", "77777U 98067Z"),
            line2=ISS_TLE.line2.replace("325.0288", "325.0300").replace("2 25544", "2 77777"),
        )
        config = ScreeningConfig(
            threshold_km=50.0, span_days=0.5, coarse_step_s=60.0,
            min_relative_speed_km_s=0.0,
        )
        approaches = screen(ISS_TLE, [trailing], EPOCH, config)
        assert approaches, "expected a conjunction with a near-copy of the primary"
        for approach in approaches:
            assert float(np.linalg.norm(approach.relative_position)) == pytest.approx(
                approach.miss_distance_km, rel=1e-6
            )
            assert float(np.linalg.norm(approach.relative_velocity)) == pytest.approx(
                approach.relative_speed_km_s, rel=1e-6
            )


class TestCoOrbitingObjectsAreNotConjunctions:
    """Regression tests for two defects found screening the live catalogue.

    The public catalogue publishes the ISS as several modules (Zarya, Unity,
    ...) sharing one element set. Screened naively, that single pair produced
    2,880 "close approaches" over two days -- one per coarse sample -- because
    a flat separation profile satisfies a non-strict local-minimum test
    everywhere, and because a zero relative velocity was never rejected.
    """

    def _co_orbiting_copy(self) -> TwoLineElement:
        """A second catalogue entry for the same physical orbit."""
        return TwoLineElement(
            name="ISS (UNITY)",
            norad_id=25575,
            line1=ISS_TLE.line1.replace("25544U 98067A", "25575U 98069F"),
            line2=ISS_TLE.line2.replace("2 25544", "2 25575"),
        )

    def test_identical_orbit_yields_no_conjunctions(self):
        config = ScreeningConfig(threshold_km=25.0, span_days=1.0)
        assert screen(ISS_TLE, [self._co_orbiting_copy()], EPOCH, config) == []

    def test_flat_separation_profile_has_no_local_minima(self):
        """The plateau case, tested directly on the minimum finder."""
        from kavach.astro.screening import _local_minima

        assert _local_minima(np.zeros(200), threshold=25.0) == []
        assert _local_minima(np.full(200, 5.0), threshold=25.0) == []

    def test_a_genuine_dip_is_still_found(self):
        """The strict test must not throw away real minima."""
        from kavach.astro.screening import _local_minima

        profile = np.array([30.0, 20.0, 10.0, 4.0, 10.0, 20.0, 30.0])
        assert _local_minima(profile, threshold=25.0) == [3]

    def test_slow_encounters_are_rejected(self):
        config = ScreeningConfig(
            threshold_km=25.0, span_days=1.0, min_relative_speed_km_s=100.0
        )
        # With an absurd speed floor nothing can qualify.
        assert screen(ISS_TLE, [self._co_orbiting_copy()], EPOCH, config) == []

    def test_duplicate_refinements_are_collapsed(self):
        """Adjacent coarse minima around one encounter must report once."""
        from datetime import timedelta as _td

        from kavach.astro.screening import CloseApproach, _deduplicate

        def make(seconds: float, miss: float) -> CloseApproach:
            return CloseApproach(
                primary_id=1, secondary_id=2, secondary_name="X",
                tca=EPOCH + _td(seconds=seconds), miss_distance_km=miss,
                relative_speed_km_s=7.0,
                r_primary=np.zeros(3), v_primary=np.zeros(3),
                r_secondary=np.zeros(3), v_secondary=np.zeros(3),
            )

        collapsed = _deduplicate([make(0, 5.0), make(3, 4.0), make(4000, 9.0)])
        assert len(collapsed) == 2
        assert min(a.miss_distance_km for a in collapsed) == 4.0
