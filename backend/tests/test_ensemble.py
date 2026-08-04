"""Tests for the ensemble's inference-time determinism.

Monte Carlo dropout is the one place in the pipeline that draws random numbers
at inference. If those draws come off the global stream, a prediction depends
on everything computed before it in the process, and the system stops being
reproducible in the specific way it claims to be: decisions are hash-chained
into an audit log on the promise that re-running a record returns that record.
These tests pin the property rather than the implementation, so a future change
that reintroduces the coupling fails here.
"""

from __future__ import annotations

import numpy as np
import torch

from kavach.ml.ensemble import ForecasterEnsemble
from kavach.ml.forecaster import ForecasterConfig, RiskForecaster


def build_ensemble(n_members: int = 2) -> tuple[ForecasterEnsemble, dict]:
    """A small ensemble with real dropout, and one batch of inputs for it."""
    torch.manual_seed(0)
    config = ForecasterConfig(n_features=12, hidden_size=32, n_layers=2, dropout=0.3)
    members = [RiskForecaster(config) for _ in range(n_members)]
    ensemble = ForecasterEnsemble(members, config)

    rng = np.random.default_rng(0)
    n_batch, n_steps = 3, 6
    batch = {
        "sequences": rng.normal(size=(n_batch, n_steps, config.n_features)).astype("float32"),
        "mask": np.ones((n_batch, n_steps), dtype="float32"),
        "anchor": rng.normal(size=(n_batch, 1)).astype("float32"),
    }
    return ensemble, batch


class TestMonteCarloDropoutIsReproducible:
    def test_the_same_input_gives_the_same_prediction(self):
        ensemble, batch = build_ensemble()
        first = ensemble.predict(**batch, mc_dropout_samples=8)
        second = ensemble.predict(**batch, mc_dropout_samples=8)
        np.testing.assert_allclose(first.mean, second.mean, rtol=1e-6)
        np.testing.assert_allclose(first.epistemic_std, second.epistemic_std, rtol=1e-6)

    def test_the_prediction_does_not_depend_on_what_ran_before_it(self):
        """The regression: call order changed a borderline decision.

        Assessing an event after a different warm-up moved its predictive law,
        because the dropout masks came off whatever state the global RNG
        happened to be in. On the demonstration event that was the difference
        between recommending a burn and escalating -- from call order alone.
        """
        ensemble, batch = build_ensemble()

        clean = ensemble.predict(**batch, mc_dropout_samples=8)

        # Burn the global stream the way any preceding assessment would.
        torch.manual_seed(12345)
        torch.randn(1000)
        ensemble.predict(**batch, mc_dropout_samples=8)
        torch.randn(37)

        after_warmup = ensemble.predict(**batch, mc_dropout_samples=8)
        np.testing.assert_allclose(clean.mean, after_warmup.mean, rtol=1e-6)

    def test_a_different_seed_gives_a_different_sample(self):
        """Determinism must come from seeding, not from dropout being inert."""
        ensemble, batch = build_ensemble()
        a = ensemble.predict(**batch, mc_dropout_samples=8, mc_dropout_seed=1)
        b = ensemble.predict(**batch, mc_dropout_samples=8, mc_dropout_seed=2)
        assert not np.allclose(a.mean, b.mean)

    def test_the_caller_s_random_stream_is_left_alone(self):
        """Seeding must not leak: training owns the global seed.

        Reseeding the global generator in place would silently make a training
        run's shuffling depend on how many predictions preceded it.
        """
        ensemble, batch = build_ensemble()

        torch.manual_seed(99)
        expected = torch.randn(5)

        torch.manual_seed(99)
        ensemble.predict(**batch, mc_dropout_samples=8)
        actual = torch.randn(5)

        torch.testing.assert_close(expected, actual)

    def test_a_deterministic_pass_is_unaffected(self):
        """With dropout off there is nothing to seed and nothing to fork."""
        ensemble, batch = build_ensemble()
        first = ensemble.predict(**batch, mc_dropout_samples=0)
        second = ensemble.predict(**batch, mc_dropout_samples=0)
        np.testing.assert_allclose(first.mean, second.mean, rtol=1e-6)
