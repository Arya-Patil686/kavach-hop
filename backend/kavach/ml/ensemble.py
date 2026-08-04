"""Deep ensembles and Monte Carlo dropout for calibrated uncertainty.

A single mixture-density network expresses *aleatoric* uncertainty: the
irreducible spread of outcomes given what the CDMs say. It cannot express
*epistemic* uncertainty, the model's own ignorance, because a single set of
weights is certain about itself by construction.

That distinction is not academic here. With fewer than a hundred high-risk
events in the whole corpus, the model is genuinely ignorant about the tail, and
a system that cannot tell "the physics is uncertain" from "I have never seen
anything like this" cannot implement the abstention gate that novelty N4
requires.

Two cheap, well-understood estimators are combined:

* **Deep ensemble** -- several networks trained from different initialisations.
  Their disagreement is the primary epistemic signal and is what the abstention
  gate thresholds on.
* **Monte Carlo dropout** -- dropout left active at inference, sampling a
  distribution over sub-networks within each member.

Neither requires a separate model or a second training pipeline, which is why
they were chosen over anything more elaborate.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import torch

from .forecaster import ForecasterConfig, MixtureDistribution, RiskForecaster

__all__ = ["EnsemblePrediction", "ForecasterEnsemble"]


@dataclass
class EnsemblePrediction:
    """Pooled predictive distribution and its uncertainty decomposition."""

    mean: np.ndarray
    """Predictive mean of final log-risk per event."""

    std: np.ndarray
    """Total predictive standard deviation."""

    aleatoric_std: np.ndarray
    """Average within-member spread: irreducible outcome uncertainty."""

    epistemic_std: np.ndarray
    """Spread *between* members: the model's uncertainty about itself.

    This is the abstention gate's primary input."""

    quantiles: dict[float, np.ndarray]
    """Pooled predictive quantiles, for the forecast band in the interface."""

    probability_high_risk: np.ndarray
    """Pooled probability that final risk lands at or above 1e-6."""

    conditional_mean_high_risk: np.ndarray
    """Pooled ``E[risk | risk >= 1e-6]``: the model's estimate of the case it
    is warning about, as opposed to its average over all outcomes."""

    cdf_at_truth: np.ndarray | None = None
    """Pooled CDF evaluated at the realised outcome, for calibration."""

    arrival_days: np.ndarray | None = None
    """Predicted time until the next CDM, in days."""

    member_means: np.ndarray | None = None
    """``(n_members, n_events)`` per-member means, kept for diagnostics."""

    grid_belief: np.ndarray | None = None
    """``(n_events, n_bins)`` mixture mass per risk-grid bin.

    This, not the mean/std pair, is what the decision engine should consume.
    See :meth:`MixtureDistribution.bin_probabilities` for why."""


class ForecasterEnsemble:
    """A trained deep ensemble of :class:`RiskForecaster` members."""

    def __init__(self, members: list[RiskForecaster], config: ForecasterConfig):
        if not members:
            raise ValueError("an ensemble needs at least one member")
        self.members = members
        self.config = config

    # -- persistence ------------------------------------------------------
    def state_dicts(self) -> list[dict]:
        return [m.state_dict() for m in self.members]

    @classmethod
    def from_state_dicts(
        cls, states: list[dict], config: ForecasterConfig
    ) -> ForecasterEnsemble:
        members = []
        for state in states:
            member = RiskForecaster(config)
            member.load_state_dict(state)
            member.eval()
            members.append(member)
        return cls(members, config)

    # -- inference --------------------------------------------------------
    @torch.no_grad()
    def predict(
        self,
        sequences: np.ndarray | torch.Tensor,
        mask: np.ndarray | torch.Tensor,
        *,
        anchor: np.ndarray | torch.Tensor | None = None,
        mc_dropout_samples: int = 0,
        mc_dropout_seed: int = 20240917,
        quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95),
        truth: np.ndarray | None = None,
        high_risk_threshold: float = -6.0,
        risk_grid: np.ndarray | None = None,
    ) -> EnsemblePrediction:
        """Pool every member (and dropout sample) into one predictive law.

        Pooling is done as a uniform mixture over members rather than by
        averaging their parameters. Averaging the means of two mixtures that
        disagree would invent a confident prediction sitting between two
        modes that neither member believes in.

        Monte Carlo dropout draws its masks under a forked, seeded RNG, so the
        prediction is a function of the inputs alone. Left on the global stream
        it is a function of everything computed earlier in the process: the same
        event assessed after a different warm-up got a different predictive law,
        and a borderline decision could flip on call order alone. That is fatal
        for a system whose decisions are hash-chained and expected to reproduce
        -- an auditor re-running one record must get the record back. Forking
        rather than seeding directly also leaves the caller's stream untouched,
        so this cannot perturb a training run that owns the global seed.
        """
        sequences = torch.as_tensor(sequences, dtype=torch.float32)
        mask = torch.as_tensor(mask, dtype=torch.float32)
        if anchor is not None:
            anchor = torch.as_tensor(anchor, dtype=torch.float32)

        component_weights: list[torch.Tensor] = []
        component_means: list[torch.Tensor] = []
        component_sigmas: list[torch.Tensor] = []
        member_means: list[np.ndarray] = []
        arrivals: list[torch.Tensor] = []

        n_passes = max(mc_dropout_samples, 1)

        # Only fork when dropout is actually sampling; a deterministic forward
        # pass touches no RNG and the context manager is not free.
        rng_scope = (
            torch.random.fork_rng(devices=[])
            if mc_dropout_samples > 0
            else contextlib.nullcontext()
        )
        with rng_scope:
            if mc_dropout_samples > 0:
                torch.manual_seed(mc_dropout_seed)

            for member in self.members:
                member.eval()
                if mc_dropout_samples > 0:
                    # Re-enable dropout only; batch norm and the like stay in eval.
                    for module in member.modules():
                        if isinstance(module, torch.nn.Dropout):
                            module.train()

                for _ in range(n_passes):
                    distribution, arrival = member(sequences, mask, anchor)
                    component_weights.append(distribution.weights)
                    component_means.append(distribution.means)
                    component_sigmas.append(distribution.sigmas)
                    arrivals.append(arrival[:, 0])
                member_means.append(distribution.mean().cpu().numpy())

        n_total = len(component_weights)
        pooled = MixtureDistribution(
            weights=torch.cat(component_weights, dim=-1) / n_total,
            means=torch.cat(component_means, dim=-1),
            sigmas=torch.cat(component_sigmas, dim=-1),
        )

        pooled_mean = pooled.mean()
        pooled_std = pooled.variance().clamp(min=1e-12).sqrt()

        # Decompose: the average within-member variance is aleatoric, the
        # spread of member means is epistemic.
        stacked_means = np.stack(member_means, axis=0)
        epistemic = stacked_means.std(axis=0) if len(self.members) > 1 else np.zeros_like(
            stacked_means[0]
        )
        aleatoric = np.sqrt(
            np.clip(pooled_std.cpu().numpy() ** 2 - epistemic**2, 0.0, None)
        )

        quantile_values = {q: pooled.quantile(q).cpu().numpy() for q in quantiles}

        grid_belief = None
        if risk_grid is not None:
            grid_belief = pooled.bin_probabilities(
                torch.as_tensor(risk_grid, dtype=torch.float32)
            ).cpu().numpy()

        cdf_at_truth = None
        if truth is not None:
            truth_tensor = torch.as_tensor(truth, dtype=torch.float32)
            cdf_at_truth = pooled.cdf(truth_tensor).cpu().numpy()

        arrival_days = None
        if arrivals:
            # The arrival head predicts log-days; exponentiate to recover days.
            arrival_days = torch.exp(torch.stack(arrivals, dim=0).mean(dim=0)).cpu().numpy()

        return EnsemblePrediction(
            mean=pooled_mean.cpu().numpy(),
            std=pooled_std.cpu().numpy(),
            aleatoric_std=aleatoric,
            epistemic_std=epistemic,
            quantiles=quantile_values,
            probability_high_risk=pooled.probability_above(high_risk_threshold)
            .cpu()
            .numpy(),
            conditional_mean_high_risk=pooled.conditional_mean_above(high_risk_threshold)
            .cpu()
            .numpy(),
            cdf_at_truth=cdf_at_truth,
            arrival_days=arrival_days,
            member_means=stacked_means,
            grid_belief=grid_belief,
        )
