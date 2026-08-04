"""SGP4/SDP4 propagation of the public catalogue.

Layer A of the architecture. The public General Perturbations catalogue
distributes orbits as two-line element sets, and TLEs are only meaningful when
consumed by the SGP4/SDP4 analytic theory they were fitted with. Using a
numerical integrator on a TLE is a classic and silent error; we use the
``sgp4`` reference implementation of Vallado et al. [12] instead.

Positions come out in the TEME frame in km, velocities in km/s. For conjunction
screening the frame only has to be *consistent* between the two objects, which
TEME is, so no further rotation is needed before differencing states.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.api import SGP4_ERRORS, Satrec, SatrecArray, jday

__all__ = [
    "EARTH_RADIUS_KM",
    "MU_EARTH",
    "TwoLineElement",
    "Ephemeris",
    "parse_tle_catalogue",
    "propagate",
    "propagate_many",
]

EARTH_RADIUS_KM = 6378.137
"""WGS-84 equatorial radius."""

MU_EARTH = 398600.4418
"""Earth gravitational parameter, km^3/s^2."""


@dataclass(frozen=True)
class TwoLineElement:
    """One catalogue entry."""

    name: str
    norad_id: int
    line1: str
    line2: str

    def satrec(self) -> Satrec:
        return Satrec.twoline2rv(self.line1, self.line2)

    @property
    def semi_major_axis_km(self) -> float:
        """Semi-major axis from the Kozai mean motion.

        ``Satrec.no_kozai`` is in radians per minute, so it converts to radians
        per second by dividing by 60 before Kepler's third law is applied.
        """
        rec = self.satrec()
        mean_motion_rad_s = rec.no_kozai / 60.0
        return float((MU_EARTH / mean_motion_rad_s**2) ** (1.0 / 3.0))

    @property
    def eccentricity(self) -> float:
        return float(self.satrec().ecco)

    @property
    def apogee_km(self) -> float:
        """Apogee altitude above the WGS-84 equatorial radius."""
        return self.semi_major_axis_km * (1.0 + self.eccentricity) - EARTH_RADIUS_KM

    @property
    def perigee_km(self) -> float:
        """Perigee altitude above the WGS-84 equatorial radius."""
        return self.semi_major_axis_km * (1.0 - self.eccentricity) - EARTH_RADIUS_KM


@dataclass
class Ephemeris:
    """A propagated trajectory on a uniform time grid."""

    norad_id: int
    epochs: np.ndarray
    """Datetimes, shape ``(n,)``."""

    positions: np.ndarray
    """TEME positions in km, shape ``(n, 3)``."""

    velocities: np.ndarray
    """TEME velocities in km/s, shape ``(n, 3)``."""

    def __len__(self) -> int:
        return len(self.epochs)

    @property
    def radii(self) -> np.ndarray:
        return np.linalg.norm(self.positions, axis=1)


def parse_tle_catalogue(text: str) -> list[TwoLineElement]:
    """Parse a Celestrak/Space-Track TLE file.

    Accepts both the three-line format (name, line 1, line 2) and the bare
    two-line format. Malformed entries are skipped rather than raising, because
    the public catalogue occasionally carries a truncated record and dropping
    one object is preferable to failing the whole screening run.
    """
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    elements: list[TwoLineElement] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            name, line1, line2 = f"UNKNOWN-{line[2:7].strip()}", line, lines[i + 1]
            i += 2
        elif (
            i + 2 < len(lines)
            and lines[i + 1].startswith("1 ")
            and lines[i + 2].startswith("2 ")
        ):
            name, line1, line2 = line, lines[i + 1], lines[i + 2]
            i += 3
        else:
            i += 1
            continue

        try:
            norad_id = int(line1[2:7])
            Satrec.twoline2rv(line1, line2)
        except (ValueError, IndexError):
            continue
        elements.append(TwoLineElement(name.strip(), norad_id, line1, line2))

    return elements


def _to_julian(epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert an array of datetimes to SGP4 (jd, fr) pairs."""
    jd = np.empty(len(epochs), dtype=float)
    fr = np.empty(len(epochs), dtype=float)
    for i, epoch in enumerate(epochs):
        if epoch.tzinfo is None:
            epoch = epoch.replace(tzinfo=timezone.utc)
        epoch = epoch.astimezone(timezone.utc)
        jd[i], fr[i] = jday(
            epoch.year,
            epoch.month,
            epoch.day,
            epoch.hour,
            epoch.minute,
            epoch.second + epoch.microsecond * 1e-6,
        )
    return jd, fr


def time_grid(start: datetime, span_hours: float, step_seconds: float) -> np.ndarray:
    """Uniform datetime grid, inclusive of the start."""
    n = int(np.floor(span_hours * 3600.0 / step_seconds)) + 1
    return np.array([start + timedelta(seconds=i * step_seconds) for i in range(n)])


def propagate(tle: TwoLineElement, epochs: np.ndarray) -> Ephemeris:
    """Propagate one object onto a time grid.

    Raises ``RuntimeError`` if SGP4 reports an error for every requested epoch,
    which usually means a decayed object or an element set too old to be
    meaningful.
    """
    rec = tle.satrec()
    jd, fr = _to_julian(epochs)
    error, position, velocity = rec.sgp4_array(jd, fr)

    bad = error != 0
    if np.all(bad):
        code = int(error[0])
        raise RuntimeError(
            f"SGP4 failed for NORAD {tle.norad_id} at every epoch: "
            f"{SGP4_ERRORS.get(code, code)}"
        )
    if np.any(bad):
        # Isolated failures: mark them non-finite so downstream filters drop
        # the affected samples instead of silently using garbage coordinates.
        position = position.copy()
        velocity = velocity.copy()
        position[bad] = np.nan
        velocity[bad] = np.nan

    return Ephemeris(tle.norad_id, epochs, position, velocity)


def propagate_many(tles: list[TwoLineElement], epochs: np.ndarray) -> dict[int, Ephemeris]:
    """Vectorised propagation of a whole catalogue onto a shared time grid.

    ``SatrecArray`` propagates every object at every epoch in one call, which is
    what makes full-catalogue screening of ~28,000 objects tractable in Python.
    Objects that SGP4 cannot propagate at all are dropped from the result.
    """
    if not tles:
        return {}

    records = [tle.satrec() for tle in tles]
    array = SatrecArray(records)
    jd, fr = _to_julian(epochs)

    error, position, velocity = array.sgp4(jd, fr)

    ephemerides: dict[int, Ephemeris] = {}
    for index, tle in enumerate(tles):
        object_error = error[index]
        if np.all(object_error != 0):
            continue
        pos = position[index].copy()
        vel = velocity[index].copy()
        bad = object_error != 0
        if np.any(bad):
            pos[bad] = np.nan
            vel[bad] = np.nan
        ephemerides[tle.norad_id] = Ephemeris(tle.norad_id, epochs, pos, vel)

    return ephemerides
