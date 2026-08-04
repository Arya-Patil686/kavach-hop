"""Feature engineering over the 103 CDM fields.

Layer B's input stage. Three things happen here.

**Derived features.** The raw fields describe a single message. What the risk
evolution actually depends on is how the sequence is *moving*: whether risk is
climbing, whether the covariance is shrinking as the orbit determination
improves, whether successive messages agree. Those deltas are computed here
rather than left for the network to rediscover from a few thousand events.

**Missingness as signal.** Fifty of the 103 columns carry NaNs, and a third of
all rows have no radar cross-section estimate for the secondary. That is not
random: a missing RCS means the object is small or poorly tracked, which is
itself informative. Every imputed column therefore gets a companion indicator
rather than being silently filled.

**Leakage discipline.** Only CDMs at or beyond the two-day horizon are ever
turned into features, and scaler statistics are fitted on training events only.
Both rules are enforced here so no downstream caller can accidentally violate
them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .kelvins import FORECAST_HORIZON_DAYS, RISK_FLOOR

__all__ = [
    "OBJECT_TYPES",
    "FeatureSpec",
    "add_derived_features",
    "build_sequences",
    "SequenceDataset",
]

OBJECT_TYPES = ("PAYLOAD", "ROCKET BODY", "DEBRIS", "UNKNOWN", "TBA")

# Fields whose scale spans many orders of magnitude and which are strictly
# positive; a log transform makes them usable by a neural network.
_LOG_SCALE_COLUMNS = (
    "miss_distance",
    "t_sigma_r",
    "t_sigma_t",
    "t_sigma_n",
    "c_sigma_r",
    "c_sigma_t",
    "c_sigma_n",
    "t_position_covariance_det",
    "c_position_covariance_det",
)


def add_derived_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add sequence-aware and physically motivated derived columns.

    Operates per event, so the caller may pass the whole corpus at once.
    """
    frame = frame.sort_values(["event_id", "time_to_tca"], ascending=[True, False]).copy()
    grouped = frame.groupby("event_id", sort=False)

    # --- How the sequence is moving ------------------------------------
    frame["risk_delta"] = grouped["risk"].diff().fillna(0.0)
    frame["time_delta"] = -grouped["time_to_tca"].diff().fillna(0.0)
    # Rate of change of risk per day. Guarded against the zero-gap case that
    # duplicate epochs would otherwise turn into an infinity.
    safe_gap = frame["time_delta"].where(frame["time_delta"] > 1e-6, np.nan)
    frame["risk_rate"] = (frame["risk_delta"] / safe_gap).fillna(0.0)

    frame["miss_distance_delta"] = grouped["miss_distance"].diff().fillna(0.0)
    frame["cdm_index"] = grouped.cumcount()
    frame["risk_cummax"] = grouped["risk"].cummax()
    frame["risk_cummin"] = grouped["risk"].cummin()

    # Is the orbit determination improving? Shrinking radial uncertainty is
    # the single clearest sign that the next message will be more trustworthy.
    for prefix in ("t", "c"):
        column = f"{prefix}_sigma_r"
        if column in frame.columns:
            frame[f"{prefix}_sigma_r_delta"] = grouped[column].diff().fillna(0.0)

    # --- Physically motivated combinations ------------------------------
    if {"t_sigma_r", "c_sigma_r"}.issubset(frame.columns):
        # Combined radial uncertainty: the objects' errors add in quadrature.
        frame["combined_sigma_r"] = np.sqrt(
            frame["t_sigma_r"].fillna(0.0) ** 2 + frame["c_sigma_r"].fillna(0.0) ** 2
        )
    if {"miss_distance", "combined_sigma_r"}.issubset(frame.columns):
        # Miss distance in units of its own uncertainty. This is the quantity
        # that actually drives collision probability, far more than either
        # miss distance or covariance alone.
        frame["miss_over_sigma"] = frame["miss_distance"] / (
            frame["combined_sigma_r"].replace(0.0, np.nan) * 1000.0
        )
        frame["miss_over_sigma"] = frame["miss_over_sigma"].replace([np.inf, -np.inf], np.nan)

    frame["is_risk_floored"] = (frame["risk"] <= RISK_FLOOR + 1e-9).astype(float)

    # --- Log-scaled magnitudes ------------------------------------------
    for column in _LOG_SCALE_COLUMNS:
        if column in frame.columns:
            values = frame[column].to_numpy(dtype=float)
            frame[f"log_{column}"] = np.log10(np.abs(values) + 1e-9)

    # --- Categorical object type ----------------------------------------
    if "c_object_type" in frame.columns:
        object_type = frame["c_object_type"].fillna("UNKNOWN")
        for name in OBJECT_TYPES:
            frame[f"object_type_{name.replace(' ', '_').lower()}"] = (
                object_type == name
            ).astype(float)

    return frame


@dataclass
class FeatureSpec:
    """The fitted feature transformation.

    Holds the column list, the imputation values and the standardisation
    statistics. Fitted on training events only and then applied unchanged to
    validation and test events, which is what keeps the comparison against the
    baseline honest.
    """

    columns: list[str]
    medians: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    missing_indicator_columns: list[str] = field(default_factory=list)

    @property
    def n_features(self) -> int:
        return len(self.columns) + len(self.missing_indicator_columns)

    @classmethod
    def fit(
        cls,
        frame: pd.DataFrame,
        *,
        exclude: tuple[str, ...] = ("event_id", "mission_id", "c_object_type"),
        missing_threshold: float = 0.01,
    ) -> FeatureSpec:
        """Fit imputation and scaling statistics on a training frame."""
        numeric = [
            column
            for column in frame.columns
            if column not in exclude and pd.api.types.is_numeric_dtype(frame[column])
        ]
        # 'risk' stays in as an input feature: the most recent risk value is
        # exactly what ESA's baseline uses, so withholding it would handicap
        # the model against the thing it is being compared to.

        values = frame[numeric].to_numpy(dtype=float)
        with np.errstate(all="ignore"):
            medians = np.nanmedian(np.where(np.isfinite(values), values, np.nan), axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)

        filled = np.where(np.isfinite(values), values, medians)
        means = filled.mean(axis=0)
        stds = filled.std(axis=0)
        # A constant column has zero variance; dividing by it would produce
        # NaNs that quietly poison every downstream gradient.
        stds = np.where(stds < 1e-9, 1.0, stds)

        missingness = frame[numeric].isna().mean()
        indicators = [c for c in numeric if missingness[c] >= missing_threshold]

        return cls(
            columns=numeric,
            medians=medians,
            means=means,
            stds=stds,
            missing_indicator_columns=indicators,
        )

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Apply the fitted transformation. Returns ``(n_rows, n_features)``."""
        values = frame[self.columns].to_numpy(dtype=float)
        finite = np.isfinite(values)
        filled = np.where(finite, values, self.medians)
        scaled = (filled - self.means) / self.stds
        # Clip to keep a handful of extreme outliers from dominating the first
        # few gradient steps. Ten standard deviations is far outside anything
        # physically meaningful in this corpus.
        scaled = np.clip(scaled, -10.0, 10.0)

        if self.missing_indicator_columns:
            indices = [self.columns.index(c) for c in self.missing_indicator_columns]
            indicators = (~finite[:, indices]).astype(float)
            scaled = np.hstack([scaled, indicators])

        return scaled.astype(np.float32)


@dataclass
class SequenceDataset:
    """Padded, masked CDM sequences ready for a recurrent encoder."""

    event_ids: np.ndarray
    sequences: np.ndarray
    """``(n_events, max_len, n_features)``, zero-padded at the front."""

    mask: np.ndarray
    """``(n_events, max_len)``, 1 where a real CDM sits."""

    lengths: np.ndarray
    targets: np.ndarray
    """Final-CDM risk per event."""

    last_risk: np.ndarray
    """Most recent admissible risk: the baseline's prediction, kept alongside
    so the model can be scored against it on identical events."""

    time_to_next: np.ndarray
    """Observed gap in days between the last admissible CDM and the next
    message. Supervises the arrival-time head that the value-of-waiting
    engine depends on."""

    def __len__(self) -> int:
        return len(self.event_ids)


def build_sequences(
    frame: pd.DataFrame,
    labels: pd.Series,
    spec: FeatureSpec,
    *,
    max_length: int = 23,
) -> SequenceDataset:
    """Turn a labelled event frame into padded sequences.

    Only CDMs at or beyond the two-day horizon become model input. Sequences
    are left-padded so the most recent message always sits at the final
    timestep, which is where a recurrent encoder's output is read from.
    """
    frame = frame.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    admissible = frame[frame["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    if admissible.empty:
        raise ValueError("no admissible CDMs; check the horizon filter")

    features = spec.transform(admissible)
    n_features = features.shape[1]

    # Rows are contiguous per event because the frame is sorted by event_id,
    # so a cumulative count of group sizes gives each event's slice directly.
    admissible_ids = admissible["event_id"].to_numpy()
    unique_ids, first_index, counts = np.unique(
        admissible_ids, return_index=True, return_counts=True
    )
    keep = np.isin(unique_ids, labels.index.to_numpy())
    event_ids = unique_ids[keep]
    first_index = first_index[keep]
    counts = counts[keep]

    sequences = np.zeros((len(event_ids), max_length, n_features), dtype=np.float32)
    mask = np.zeros((len(event_ids), max_length), dtype=np.float32)
    lengths = np.zeros(len(event_ids), dtype=np.int64)
    targets = np.zeros(len(event_ids), dtype=np.float32)
    last_risk = np.zeros(len(event_ids), dtype=np.float32)
    time_to_next = np.zeros(len(event_ids), dtype=np.float32)

    # Per-event views of the full history, used only to read the label-side
    # timing. The feature tensor itself never sees these rows.
    ttc_all = frame["time_to_tca"].to_numpy(dtype=float)
    ids_all = frame["event_id"].to_numpy()
    risk_admissible = admissible["risk"].to_numpy(dtype=float)
    ttc_admissible = admissible["time_to_tca"].to_numpy(dtype=float)

    for i, event_id in enumerate(event_ids):
        start = int(first_index[i])
        end = start + int(counts[i])

        rows = features[start:end][-max_length:]
        n = len(rows)
        sequences[i, max_length - n :] = rows
        mask[i, max_length - n :] = 1.0
        lengths[i] = n
        targets[i] = float(labels.loc[event_id])

        # Sorted descending in time_to_tca, so the last admissible row is the
        # most recent message the forecaster is permitted to see.
        last_risk[i] = risk_admissible[end - 1]
        last_admissible_ttc = ttc_admissible[end - 1]

        later = ttc_all[(ids_all == event_id) & (ttc_all < last_admissible_ttc)]
        time_to_next[i] = (
            last_admissible_ttc - float(later.max()) if later.size else np.nan
        )

    return SequenceDataset(
        event_ids=event_ids,
        sequences=sequences,
        mask=mask,
        lengths=lengths,
        targets=targets,
        last_risk=last_risk,
        time_to_next=time_to_next,
    )
