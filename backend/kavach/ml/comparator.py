"""The interpretable comparator: gradient-boosted trees with SHAP attribution.

Runs alongside the neural forecaster for two reasons, both of which are about
credibility rather than accuracy.

**It guards against the neural model being worse than a simple one.** Thirteen
thousand events is a small corpus and the features are tabular. Gradient
boosting is the method that ought to win on data shaped like this, and if it
does, that is a finding we report rather than bury. A project that claims a
GRU was necessary without ever checking is making an unsupported claim.

**It explains.** SHAP attributions over a tree ensemble are exact and cheap,
which turns "the model says 0.4" into "the model says 0.4 mostly because the
miss distance fell by 300 metres while the secondary's covariance barely
moved". That is what Layer E's rationale card is built from.

The comparator flattens each event's CDM history into a fixed-width row --
last values, deltas, and aggregates over the sequence -- because trees cannot
consume variable-length sequences directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data.kelvins import FORECAST_HORIZON_DAYS

__all__ = ["ComparatorModel", "flatten_events"]

# Columns whose last value, trend and spread carry most of the signal. Kept
# explicit rather than "every column" so the SHAP output stays readable by a
# human, which is the entire point of this model.
_SUMMARY_COLUMNS = (
    "risk",
    "miss_distance",
    "relative_speed",
    "mahalanobis_distance",
    "t_sigma_r",
    "t_sigma_t",
    "t_sigma_n",
    "c_sigma_r",
    "c_sigma_t",
    "c_sigma_n",
    "t_actual_od_span",
    "c_actual_od_span",
    "t_obs_used",
    "c_obs_used",
    "t_weighted_rms",
    "c_weighted_rms",
    "c_rcs_estimate",
    "t_h_apo",
    "t_h_per",
    "c_h_apo",
    "c_h_per",
    "geocentric_latitude",
    "F10",
    "AP",
    "SSN",
)


def flatten_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse each event's admissible CDM history into one feature row.

    For every summary column we take the most recent value, the change across
    the last two messages, the overall trend, and the spread. Those four
    numbers capture "where is it, where is it going, and how noisy is it",
    which is what an analyst reads off the sequence by eye.
    """
    admissible = frame[frame["time_to_tca"] >= FORECAST_HORIZON_DAYS]
    admissible = admissible.sort_values(["event_id", "time_to_tca"], ascending=[True, False])

    available = [c for c in _SUMMARY_COLUMNS if c in admissible.columns]
    grouped = admissible.groupby("event_id", sort=True)

    rows: dict[str, pd.Series] = {}

    for column in available:
        series = grouped[column]
        rows[f"{column}_last"] = series.last()
        rows[f"{column}_first"] = series.first()
        rows[f"{column}_mean"] = series.mean()
        rows[f"{column}_std"] = series.std().fillna(0.0)
        rows[f"{column}_min"] = series.min()
        rows[f"{column}_max"] = series.max()
        # Change across the whole observed history: the direction of travel.
        rows[f"{column}_trend"] = rows[f"{column}_last"] - rows[f"{column}_first"]

    rows["n_cdms"] = grouped.size()
    rows["last_time_to_tca"] = grouped["time_to_tca"].min()
    rows["first_time_to_tca"] = grouped["time_to_tca"].max()
    rows["observation_span_days"] = rows["first_time_to_tca"] - rows["last_time_to_tca"]

    if "c_object_type" in admissible.columns:
        # Most frequent object type across the sequence, as an integer code.
        codes = admissible["c_object_type"].astype("category").cat.codes
        rows["c_object_type_code"] = codes.groupby(admissible["event_id"]).agg(
            lambda x: x.value_counts().index[0]
        )

    flattened = pd.DataFrame(rows)
    flattened.index.name = "event_id"
    return flattened.replace([np.inf, -np.inf], np.nan)


@dataclass
class ComparatorModel:
    """A trained LightGBM regressor over flattened events."""

    booster: lgb.Booster
    feature_names: list[str]

    @classmethod
    def train(
        cls,
        train_features: pd.DataFrame,
        train_targets: np.ndarray,
        val_features: pd.DataFrame,
        val_targets: np.ndarray,
        *,
        high_risk_multiplier: float = 10.0,
        high_risk_threshold: float = -6.0,
        num_boost_round: int = 600,
        seed: int = 0,
        train_weight_labels: np.ndarray | None = None,
        val_weight_labels: np.ndarray | None = None,
    ) -> ComparatorModel:
        """Fit with the same cost-sensitive weighting as the neural model.

        Using identical weighting matters: if the two models were trained
        against different objectives, comparing their scores would not tell us
        which architecture is better, only which objective we preferred.
        """
        # When the model is fitted on a residual, the target is no longer the
        # risk, so the cost-sensitive weighting has to key off the true label
        # passed in separately rather than off the regression target.
        train_labels = train_weight_labels if train_weight_labels is not None else train_targets
        val_labels = val_weight_labels if val_weight_labels is not None else val_targets
        train_weights = np.where(train_labels >= high_risk_threshold, high_risk_multiplier, 1.0)
        val_weights = np.where(val_labels >= high_risk_threshold, high_risk_multiplier, 1.0)

        train_set = lgb.Dataset(train_features, label=train_targets, weight=train_weights)
        val_set = lgb.Dataset(val_features, label=val_targets, weight=val_weights, reference=train_set)

        params = {
            "objective": "regression",
            "metric": "l2",
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbosity": -1,
            "seed": seed,
        }

        booster = lgb.train(
            params,
            train_set,
            num_boost_round=num_boost_round,
            valid_sets=[val_set],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        return cls(booster=booster, feature_names=list(train_features.columns))

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(features[self.feature_names])

    def shap_values(self, features: pd.DataFrame) -> np.ndarray:
        """Exact SHAP contributions, shape ``(n_rows, n_features + 1)``.

        The trailing column is the base value. LightGBM computes these with
        TreeSHAP internally, so no sampling approximation is involved.
        """
        return self.booster.predict(features[self.feature_names], pred_contrib=True)

    def top_drivers(
        self, features: pd.DataFrame, row: int, k: int = 5
    ) -> list[tuple[str, float]]:
        """The ``k`` features that moved this prediction the most.

        Feeds the plain-language rationale card in Layer E.
        """
        contributions = self.shap_values(features.iloc[[row]])[0][:-1]
        order = np.argsort(np.abs(contributions))[::-1][:k]
        return [(self.feature_names[i], float(contributions[i])) for i in order]

    def global_importance(self, features: pd.DataFrame, k: int = 20) -> list[tuple[str, float]]:
        """Mean absolute SHAP value per feature across a dataset."""
        contributions = np.abs(self.shap_values(features)[:, :-1]).mean(axis=0)
        order = np.argsort(contributions)[::-1][:k]
        return [(self.feature_names[i], float(contributions[i])) for i in order]
