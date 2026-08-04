"""Cross-validate our screening against an external close-approach report (D3).

CelesTrak's SOCRATES service publishes precomputed conjunction predictions
across the public catalogue. Comparing our screening against it is dataset D3.

The two halves of this module are deliberately separate, because they carry
very different levels of confidence.

:func:`parse_socrates` is **format-dependent and unverified**. SOCRATES's
published layout is not a documented machine interface and has changed over
the service's lifetime, so the parser here is tolerant by design and refuses
to return an empty result: a silent zero-record parse that lets a validation
"pass" is worse than a crash. It has not been exercised against a live
SOCRATES response, and says so.

:func:`cross_validate` is **format-independent and fully tested**. Given close
approach records from any source, it re-derives each one from first principles
with our own propagator and refinement, and reports the disagreement. This is
where the actual validation lives, and it can be tested end to end by feeding
it records whose right answer is already known.

What agreement can and cannot mean here
---------------------------------------
SOCRATES and KAVACH consume element sets published at different times. Two
correct implementations given different inputs will disagree on the time of
closest approach by seconds and on miss distance by hundreds of metres, purely
from element-set age. So agreement is evidence and disagreement at that scale
is not a defect. What this catches is the failure that matters: a pair
SOCRATES reports which our cascade cannot find at all, or a time of closest
approach out by minutes rather than seconds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from .propagation import TwoLineElement, propagate
from .screening import _refine_tca

__all__ = [
    "ConjunctionRecord",
    "CrossValidationResult",
    "parse_socrates",
    "cross_validate",
]


@dataclass(frozen=True)
class ConjunctionRecord:
    """One externally predicted close approach."""

    primary_id: int
    secondary_id: int
    tca: datetime
    min_range_km: float
    relative_speed_km_s: float | None = None
    source: str = "external"


@dataclass
class CrossValidationResult:
    """Our independent recomputation of one external record."""

    record: ConjunctionRecord
    recovered: bool
    """Whether our propagator found a close approach for this pair at all."""

    our_tca: datetime | None = None
    our_min_range_km: float | None = None
    tca_difference_s: float | None = None
    range_difference_km: float | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "primary_id": self.record.primary_id,
            "secondary_id": self.record.secondary_id,
            "external_tca": self.record.tca.isoformat(),
            "external_min_range_km": self.record.min_range_km,
            "recovered": self.recovered,
            "our_tca": self.our_tca.isoformat() if self.our_tca else None,
            "our_min_range_km": self.our_min_range_km,
            "tca_difference_s": self.tca_difference_s,
            "range_difference_km": self.range_difference_km,
            "note": self.note,
        }


# A SOCRATES row carries two catalogue numbers, a timestamp and a range. The
# surrounding markup and column order have varied over the service's life, so
# this matches on the *content* rather than on fixed columns.
_TIMESTAMP = re.compile(
    r"(\d{4})[-/ ]?(\w{3}|\d{2})[-/ ]?(\d{2})\s+(\d{2}):(\d{2}):(\d{2})"
)
_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
}


def _parse_timestamp(match: re.Match) -> datetime | None:
    year, month, day, hour, minute, second = match.groups()
    try:
        month_number = _MONTHS[month.title()] if month.isalpha() else int(month)
        return datetime(
            int(year), month_number, int(day), int(hour), int(minute), int(second),
            tzinfo=timezone.utc,
        )
    except (KeyError, ValueError):
        return None


def parse_socrates(text: str, *, strict: bool = True) -> list[ConjunctionRecord]:
    """Extract close-approach records from a SOCRATES response.

    Tolerant by construction: it looks for rows carrying two catalogue numbers,
    a timestamp and a range, rather than assuming a column layout.

    Raises ``ValueError`` when ``strict`` and nothing parses. That is
    deliberate. A parser that quietly returns an empty list turns "the format
    changed and we understood none of it" into "there was nothing to disagree
    with", and the validation reports success having checked nothing.
    """
    records: list[ConjunctionRecord] = []
    # Strip markup so rows read as text regardless of HTML or plain layout.
    plain = re.sub(r"<[^>]+>", " ", text)

    for line in plain.splitlines():
        if not line.strip():
            continue
        catalogue_numbers = re.findall(r"\b(\d{5,6})\b", line)
        if len(catalogue_numbers) < 2:
            continue
        timestamp = _TIMESTAMP.search(line)
        if timestamp is None:
            continue
        tca = _parse_timestamp(timestamp)
        if tca is None:
            continue
        # Ranges are the small decimals on the row; catalogue numbers are
        # integers, so a decimal point disambiguates them.
        decimals = [float(v) for v in re.findall(r"\b\d+\.\d+\b", line)]
        if not decimals:
            continue
        min_range = min(decimals)

        records.append(
            ConjunctionRecord(
                primary_id=int(catalogue_numbers[0]),
                secondary_id=int(catalogue_numbers[1]),
                tca=tca,
                min_range_km=min_range,
                source="socrates",
            )
        )

    if strict and not records:
        raise ValueError(
            "no close-approach records parsed from the SOCRATES response; the "
            "published layout has probably changed. Refusing to report a "
            "vacuous pass -- inspect the response and update parse_socrates()."
        )
    return records


def cross_validate(
    records: list[ConjunctionRecord],
    catalogue: dict[int, TwoLineElement],
    *,
    search_window_minutes: float = 30.0,
    step_seconds: float = 20.0,
) -> list[CrossValidationResult]:
    """Independently re-derive each external record with our own propagator.

    For every record, both objects are propagated across a window bracketing
    the externally reported time of closest approach, the minimum separation is
    located on that window and refined, and the result is compared.

    Records naming an object absent from our catalogue snapshot are reported as
    not recovered with a note, rather than dropped: "we could not check this"
    and "we checked this and disagreed" are different outcomes and collapsing
    them would flatter the result.
    """
    results: list[CrossValidationResult] = []

    for record in records:
        primary = catalogue.get(record.primary_id)
        secondary = catalogue.get(record.secondary_id)
        if primary is None or secondary is None:
            missing = record.primary_id if primary is None else record.secondary_id
            results.append(
                CrossValidationResult(
                    record=record, recovered=False,
                    note=f"NORAD {missing} absent from our catalogue snapshot",
                )
            )
            continue

        half = timedelta(minutes=search_window_minutes / 2.0)
        n_steps = int(search_window_minutes * 60.0 / step_seconds) + 1
        grid = np.array(
            [record.tca - half + timedelta(seconds=i * step_seconds) for i in range(n_steps)]
        )

        try:
            primary_ephemeris = propagate(primary, grid)
            secondary_ephemeris = propagate(secondary, grid)
        except RuntimeError as exc:
            results.append(
                CrossValidationResult(
                    record=record, recovered=False, note=f"propagation failed: {exc}"
                )
            )
            continue

        separation = np.linalg.norm(
            secondary_ephemeris.positions - primary_ephemeris.positions, axis=1
        )
        if not np.any(np.isfinite(separation)):
            results.append(
                CrossValidationResult(
                    record=record, recovered=False, note="propagation produced no finite states"
                )
            )
            continue

        index = int(np.nanargmin(separation))
        lo = grid[max(index - 1, 0)]
        hi = grid[min(index + 1, len(grid) - 1)]
        our_tca, our_range = _refine_tca(primary, secondary, lo, hi)

        results.append(
            CrossValidationResult(
                record=record,
                recovered=True,
                our_tca=our_tca,
                our_min_range_km=our_range,
                tca_difference_s=(our_tca - record.tca).total_seconds(),
                range_difference_km=our_range - record.min_range_km,
            )
        )

    return results


def summarise(results: list[CrossValidationResult]) -> dict:
    """Aggregate statistics over a cross-validation run."""
    recovered = [r for r in results if r.recovered]
    tca_errors = np.array([abs(r.tca_difference_s) for r in recovered], dtype=float)
    range_errors = np.array([abs(r.range_difference_km) for r in recovered], dtype=float)

    def quantiles(values: np.ndarray) -> dict:
        if not values.size:
            return {}
        return {
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.9)),
            "max": float(values.max()),
        }

    return {
        "n_records": len(results),
        "n_recovered": len(recovered),
        "recovery_rate": len(recovered) / len(results) if results else 0.0,
        "tca_difference_s": quantiles(tca_errors),
        "range_difference_km": quantiles(range_errors),
    }
