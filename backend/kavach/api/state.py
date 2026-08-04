"""Process-wide state for the API: the loaded engine and registered spacecraft.

Everything the API serves is derived from artefacts produced by the training
and screening scripts. Loading is lazy and failures are explicit: an API that
silently serves an untrained model would produce recommendations that look
identical to real ones and are worthless.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..audit.merkle import DecisionLog
from ..data.features import FeatureSpec, add_derived_features
from ..data.kelvins import build_events, load_raw, split_events
from ..decision.abstention import AbstentionGate
from ..decision.costs import SpacecraftProfile
from ..decision.mdp import TransitionModel
from ..engine import KavachEngine
from ..ml.ensemble import ForecasterEnsemble
from ..ml.forecaster import ForecasterConfig

__all__ = ["AppState", "get_state"]

ROOT = Path(__file__).resolve().parents[3]


class ModelNotTrainedError(RuntimeError):
    """Raised when the API is started before the models exist."""


class AppState:
    """Holds the engine, the replay corpus and the registered fleet."""

    def __init__(self, root: Path | None = None):
        self.root = root or ROOT
        self.engine: KavachEngine | None = None
        self.corpus: pd.DataFrame | None = None
        self.labels: pd.Series | None = None
        self.spacecraft: dict[int, SpacecraftProfile] = {}
        self.registered_at: dict[int, datetime] = {}
        self._lock = threading.Lock()
        self._loaded = False

    # -- loading ----------------------------------------------------------
    def load(self) -> None:
        """Load models and the replay corpus. Idempotent and thread-safe."""
        with self._lock:
            if self._loaded:
                return

            model_path = self.root / "data" / "models" / "forecaster.pt"
            if not model_path.exists():
                raise ModelNotTrainedError(
                    f"{model_path} not found. Run scripts/train_forecaster.py first."
                )

            checkpoint = torch.load(model_path, weights_only=False)
            config = ForecasterConfig(**checkpoint["config"])
            ensemble = ForecasterEnsemble.from_state_dicts(checkpoint["states"], config)

            spec_data = checkpoint["feature_spec"]
            spec = FeatureSpec(
                columns=spec_data["columns"],
                medians=np.asarray(spec_data["medians"]),
                means=np.asarray(spec_data["means"]),
                stds=np.asarray(spec_data["stds"]),
                missing_indicator_columns=spec_data["missing_indicator_columns"],
            )

            raw = load_raw(self.root / "data" / "raw", "train")
            frame, labels = build_events(raw)
            frame = add_derived_features(frame)
            splits = split_events(frame, labels)

            transition = TransitionModel.fit(splits["train"].frame)

            training_features = spec.transform(splits["train"].frame)
            gate = AbstentionGate.fit(training_features)

            self.engine = KavachEngine(
                ensemble=ensemble,
                feature_spec=spec,
                transition=transition,
                abstention_gate=gate,
                decision_log=DecisionLog(self.root / "artifacts" / "decisions.jsonl"),
            )
            self.corpus = frame
            self.labels = labels
            self._loaded = True

    # -- fleet ------------------------------------------------------------
    def register(self, profile: SpacecraftProfile) -> None:
        self.spacecraft[profile.norad_id] = profile
        self.registered_at[profile.norad_id] = datetime.now(timezone.utc)

    def get_profile(self, norad_id: int) -> SpacecraftProfile | None:
        return self.spacecraft.get(norad_id)

    # -- replay corpus ----------------------------------------------------
    def event_history(self, event_id: int) -> pd.DataFrame | None:
        if self.corpus is None:
            return None
        history = self.corpus[self.corpus["event_id"] == event_id]
        return history if len(history) else None

    def event_ids(self, limit: int = 200) -> list[int]:
        if self.corpus is None:
            return []
        return sorted(self.corpus["event_id"].unique())[:limit]

    def interesting_event_ids(self, limit: int = 40) -> list[int]:
        """Events worth showing in a demonstration.

        Ranked by the highest risk ever reported in the admissible history, so
        the fleet board opens on events that actually have something to decide
        rather than on the ~80% that sit at the floor throughout.
        """
        if self.corpus is None or self.labels is None:
            return []
        admissible = self.corpus[self.corpus["time_to_tca"] >= 2.0]
        peak = admissible.groupby("event_id")["risk"].max().sort_values(ascending=False)
        return [int(e) for e in peak.head(limit).index]


_STATE: AppState | None = None


def get_state() -> AppState:
    global _STATE
    if _STATE is None:
        _STATE = AppState()
    return _STATE
