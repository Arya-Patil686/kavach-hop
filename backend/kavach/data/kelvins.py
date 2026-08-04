"""Loading and splitting the ESA Kelvins Collision Avoidance Challenge corpus.

Dataset D1 in the project document. Real Conjunction Data Messages collected by
ESA's Space Debris Office between 2015 and 2019 for the Aeolus, Cryosat-2,
Swarm and Sentinel missions, anonymised for public release.

The shape of the problem
------------------------
Each *event* is a variable-length sequence of CDMs describing one predicted
close approach, ordered by ``time_to_tca`` (days until closest approach,
counting down). The quantity to forecast is the ``risk`` reported in the final
CDM of the event, where ``risk`` is the base-10 logarithm of the collision
probability and ``-30`` is the corpus floor meaning "negligible".

ESA's competition rule, which we keep because it is the whole point of the
benchmark, is that a forecast may only use CDMs issued at least **two days**
before closest approach. That mirrors the real planning horizon: inside two
days there is no longer time to plan, approve and uplink a manoeuvre.

A note on the official test split
---------------------------------
``test_data.csv`` is truncated at two days to closest approach and therefore
contains no final-CDM risk. ESA withheld those labels to run the competition
and never released them. Scoring against it is impossible offline.

Every number KAVACH reports is therefore produced on an **event-level split of
the labelled training corpus**: events are partitioned by ``event_id`` so no
CDM from a validation event is ever seen during training. The official test
file is still loaded and used, but only for inference-shape checks and for the
live demonstration replay, never for scoring. We state this explicitly rather
than quietly scoring on a file that cannot be scored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "RISK_FLOOR",
    "HIGH_RISK_THRESHOLD",
    "FORECAST_HORIZON_DAYS",
    "KelvinsSplit",
    "load_raw",
    "build_events",
    "split_events",
]

RISK_FLOOR = -30.0
"""Value the corpus uses for "no meaningful collision risk"."""

HIGH_RISK_THRESHOLD = -6.0
"""ESA's definition of a high-risk event: collision probability >= 1e-6."""

FORECAST_HORIZON_DAYS = 2.0
"""No CDM inside this many days of closest approach may be used as input."""

# Columns that identify or label a row rather than describing the geometry.
_NON_FEATURE_COLUMNS = ("event_id", "mission_id")


@dataclass
class KelvinsSplit:
    """One event-level partition of the labelled corpus.

    Attributes
    ----------
    frame:
        All CDM rows belonging to the events in this split, including the rows
        inside the two-day horizon. Those rows are needed to read the label but
        must never be used as model input.
    event_ids:
        The events in this split.
    labels:
        Final-CDM risk per event, indexed by ``event_id``.
    """

    name: str
    frame: pd.DataFrame
    event_ids: np.ndarray
    labels: pd.Series

    def __len__(self) -> int:
        return len(self.event_ids)

    @property
    def n_high_risk(self) -> int:
        return int((self.labels >= HIGH_RISK_THRESHOLD).sum())

    def describe(self) -> str:
        return (
            f"{self.name}: {len(self):,} events, {len(self.frame):,} CDMs, "
            f"{self.n_high_risk} high-risk (>= 1e-6)"
        )


def load_raw(data_dir: str | Path, which: str = "train") -> pd.DataFrame:
    """Read a raw Kelvins CSV into a DataFrame, sorted into event order.

    ``which`` is ``"train"`` or ``"test"``.
    """
    data_dir = Path(data_dir)
    path = data_dir / f"{which}_data.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/fetch_kelvins.sh to download the corpus."
        )
    frame = pd.read_csv(path)
    # Descending time_to_tca is chronological order: the countdown runs down.
    return frame.sort_values(["event_id", "time_to_tca"], ascending=[True, False]).reset_index(
        drop=True
    )


def build_events(frame: pd.DataFrame, *, require_label: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Extract per-event labels and drop events that cannot be scored.

    The label is the ``risk`` of the CDM closest to closest approach. An event
    is only usable if it has at least one CDM inside the two-day horizon (which
    supplies the label) and at least one outside it (which supplies the input).

    Returns ``(usable_frame, labels)``.
    """
    if "risk" not in frame.columns:
        raise ValueError("frame has no 'risk' column; is this the unlabelled test split?")

    inside = frame["time_to_tca"] < FORECAST_HORIZON_DAYS
    outside = ~inside

    has_label = frame.loc[inside].groupby("event_id").size()
    has_input = frame.loc[outside].groupby("event_id").size()

    if require_label:
        usable = np.intersect1d(has_label.index.to_numpy(), has_input.index.to_numpy())
    else:
        usable = has_input.index.to_numpy()

    usable_frame = frame[frame["event_id"].isin(usable)].reset_index(drop=True)

    # The final CDM is the one with the smallest time_to_tca.
    final_rows = usable_frame.loc[usable_frame.groupby("event_id")["time_to_tca"].idxmin()]
    labels = final_rows.set_index("event_id")["risk"].astype(float).sort_index()
    labels.name = "final_risk"

    return usable_frame, labels


def observable_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Restrict a frame to the CDMs a forecaster is allowed to see.

    This is the single most important guard in the data layer: everything
    inside two days of closest approach is the future, and touching it is
    leakage that would invalidate the comparison against ESA's baseline.
    """
    return frame[frame["time_to_tca"] >= FORECAST_HORIZON_DAYS].reset_index(drop=True)


def split_events(
    frame: pd.DataFrame,
    labels: pd.Series,
    *,
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 20260811,
    stratify_high_risk: bool = True,
) -> dict[str, KelvinsSplit]:
    """Partition events into train / validation / test splits.

    Splitting is by ``event_id``, never by CDM row, so no event straddles a
    boundary.

    With only a few hundred high-risk events in the whole corpus, an unlucky
    random split can leave a validation fold with almost none, which makes the
    F2 term of the ESA metric wildly unstable. ``stratify_high_risk`` therefore
    partitions the high-risk and low-risk events separately and interleaves
    them, so every split carries a representative share of the tail.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1.0, got {fractions}")

    rng = np.random.default_rng(seed)
    event_ids = labels.index.to_numpy()

    if stratify_high_risk:
        is_high = (labels >= HIGH_RISK_THRESHOLD).to_numpy()
        groups = [event_ids[is_high], event_ids[~is_high]]
    else:
        groups = [event_ids]

    buckets: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for group in groups:
        shuffled = rng.permutation(group)
        n = len(shuffled)
        n_train = int(round(fractions[0] * n))
        n_val = int(round(fractions[1] * n))
        buckets["train"].append(shuffled[:n_train])
        buckets["val"].append(shuffled[n_train : n_train + n_val])
        buckets["test"].append(shuffled[n_train + n_val :])

    splits: dict[str, KelvinsSplit] = {}
    for name, parts in buckets.items():
        ids = np.sort(np.concatenate(parts))
        splits[name] = KelvinsSplit(
            name=name,
            frame=frame[frame["event_id"].isin(ids)].reset_index(drop=True),
            event_ids=ids,
            labels=labels.loc[ids],
        )
    return splits


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric CDM columns usable as model input."""
    columns = []
    for name in frame.columns:
        if name in _NON_FEATURE_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(frame[name]):
            columns.append(name)
    return columns
