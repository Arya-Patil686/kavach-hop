"""Tests for external close-approach cross-validation (dataset D3).

The comparison machinery is testable without SOCRATES, and that is the point of
splitting it from the parser. Feeding it records whose right answer we already
know -- because we generated them ourselves -- proves the recomputation,
matching and reporting all work. Only the parser depends on a published layout
we cannot verify offline, and it is tested against fixtures with the failure
mode that matters made explicit.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from kavach.astro.crossvalidate import (
    ConjunctionRecord,
    cross_validate,
    parse_socrates,
    summarise,
)
from kavach.astro.propagation import TwoLineElement, propagate
from kavach.astro.screening import ScreeningConfig, screen

ISS = TwoLineElement(
    name="ISS (ZARYA)",
    norad_id=25544,
    line1="1 25544U 98067A   24001.50000000  .00016717  00000-0  30777-3 0  9993",
    line2="2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.49514467 10000",
)
TRAILING = TwoLineElement(
    name="TRAILING COPY",
    norad_id=77777,
    line1=ISS.line1.replace("25544U 98067A", "77777U 98067Z"),
    line2=ISS.line2.replace("325.0288", "325.4288").replace("2 25544", "2 77777"),
)
EPOCH = datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class TestParser:
    def test_refuses_to_return_nothing_silently(self):
        """The failure that matters: a layout change must crash, not pass."""
        with pytest.raises(ValueError, match="no close-approach records"):
            parse_socrates("<html><body>service temporarily unavailable</body></html>")

    def test_non_strict_mode_returns_empty_for_callers_that_want_it(self):
        assert parse_socrates("nothing here", strict=False) == []

    def test_extracts_a_plain_text_row(self):
        text = (
            "NORAD  Name          TCA                   Range(km)  Rel Vel\n"
            "25544  ISS (ZARYA)\n"
            "25544 77777 2024-01-02 03:04:05   1.234   14.567\n"
        )
        records = parse_socrates(text)
        assert len(records) == 1
        record = records[0]
        assert record.primary_id == 25544
        assert record.secondary_id == 77777
        assert record.tca == datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        assert record.min_range_km == pytest.approx(1.234)

    def test_extracts_a_row_wrapped_in_markup(self):
        text = (
            "<tr><td>25544</td><td>77777</td>"
            "<td>2024-01-02 03:04:05</td><td>0.987</td></tr>"
        )
        records = parse_socrates(text)
        assert len(records) == 1
        assert records[0].min_range_km == pytest.approx(0.987)

    def test_handles_an_alphabetic_month(self):
        text = "25544 77777 2024-Jan-02 03:04:05 2.500\n"
        records = parse_socrates(text)
        assert records[0].tca.month == 1

    def test_rows_without_two_catalogue_numbers_are_ignored(self):
        text = (
            "25544 only one object 2024-01-02 03:04:05 1.000\n"
            "25544 77777 2024-01-02 03:04:05 1.500\n"
        )
        assert len(parse_socrates(text)) == 1

    def test_rows_without_a_timestamp_are_ignored(self):
        text = (
            "25544 77777 no timestamp here 1.000\n"
            "25544 77777 2024-01-02 03:04:05 1.500\n"
        )
        assert len(parse_socrates(text)) == 1


class TestCrossValidationMachinery:
    """Validated by round-tripping our own screening output through it.

    If the machinery is right, feeding it a conjunction we found ourselves must
    recover that same conjunction with near-zero disagreement. Any systematic
    offset here would be a bug in the comparison, not in the propagator.
    """

    @pytest.fixture(scope="class")
    def known_approach(self):
        config = ScreeningConfig(
            threshold_km=200.0, span_days=0.5, coarse_step_s=60.0,
            min_relative_speed_km_s=0.0,
        )
        approaches = screen(ISS, [TRAILING], EPOCH, config)
        assert approaches, "fixture produced no conjunction to test against"
        return approaches[0]

    def test_round_trip_recovers_our_own_conjunction(self, known_approach):
        record = ConjunctionRecord(
            primary_id=25544, secondary_id=77777,
            tca=known_approach.tca,
            min_range_km=known_approach.miss_distance_km,
            source="self",
        )
        results = cross_validate(record and [record], {25544: ISS, 77777: TRAILING})

        assert len(results) == 1
        result = results[0]
        assert result.recovered
        assert abs(result.tca_difference_s) < 1.0
        assert abs(result.range_difference_km) < 0.05

    def test_a_deliberately_wrong_tca_is_reported_as_a_difference(self, known_approach):
        """The machinery must actually detect disagreement, not always agree."""
        record = ConjunctionRecord(
            primary_id=25544, secondary_id=77777,
            tca=known_approach.tca + timedelta(minutes=8),
            min_range_km=known_approach.miss_distance_km,
        )
        result = cross_validate([record], {25544: ISS, 77777: TRAILING})[0]
        assert result.recovered
        # Our recomputation should pull back towards the true TCA, so the
        # reported difference must be substantial and negative.
        assert abs(result.tca_difference_s) > 60.0

    def test_a_deliberately_wrong_range_is_reported(self, known_approach):
        record = ConjunctionRecord(
            primary_id=25544, secondary_id=77777,
            tca=known_approach.tca,
            min_range_km=known_approach.miss_distance_km + 500.0,
        )
        result = cross_validate([record], {25544: ISS, 77777: TRAILING})[0]
        assert result.range_difference_km == pytest.approx(-500.0, abs=1.0)

    def test_an_object_we_do_not_hold_is_not_counted_as_agreement(self):
        """'Could not check' must never be collapsed into 'checked and agreed'."""
        record = ConjunctionRecord(
            primary_id=25544, secondary_id=99999,
            tca=EPOCH, min_range_km=1.0,
        )
        result = cross_validate([record], {25544: ISS})[0]
        assert not result.recovered
        assert "absent from our catalogue" in result.note

    def test_summary_counts_only_what_was_actually_checked(self, known_approach):
        good = ConjunctionRecord(
            primary_id=25544, secondary_id=77777,
            tca=known_approach.tca, min_range_km=known_approach.miss_distance_km,
        )
        unknown = ConjunctionRecord(
            primary_id=25544, secondary_id=99999, tca=EPOCH, min_range_km=1.0,
        )
        results = cross_validate([good, unknown], {25544: ISS, 77777: TRAILING})
        summary = summarise(results)

        assert summary["n_records"] == 2
        assert summary["n_recovered"] == 1
        assert summary["recovery_rate"] == pytest.approx(0.5)
        assert summary["tca_difference_s"]["max"] < 1.0

    def test_recomputed_range_matches_direct_propagation(self, known_approach):
        """Guard against the comparison quietly using a different geometry."""
        record = ConjunctionRecord(
            primary_id=25544, secondary_id=77777,
            tca=known_approach.tca, min_range_km=known_approach.miss_distance_km,
        )
        result = cross_validate([record], {25544: ISS, 77777: TRAILING})[0]

        import numpy as np

        grid = np.array([result.our_tca])
        separation = float(
            np.linalg.norm(
                propagate(TRAILING, grid).positions[0] - propagate(ISS, grid).positions[0]
            )
        )
        assert result.our_min_range_km == pytest.approx(separation, rel=1e-6)
