"""The risk-evolution forecaster (Layer B, novelty N1).

What this predicts and why it is not a regressor
------------------------------------------------
Almost every prior attempt on this corpus regresses a point estimate of the
final collision risk. ESA's own post-competition analysis is that the signal
available for that task is thin, and 85 of 97 teams failed to beat a one-line
baseline. Building a marginally better point regressor is a documented dead
end.

KAVACH predicts a **distribution** over the final log-risk instead. That is not
a stylistic preference: the decision engine downstream computes an expected
cost, and an expectation over a point estimate is just the point estimate.
Everything that makes the value-of-waiting engine possible -- the probability
that risk climbs above threshold, the value of another message, the
irreducible spread -- requires a density, not a number.

Architecture
------------
``GRU encoder`` over the variable-length CDM history, then two heads:

* a **mixture density head** emitting the weights, means and standard
  deviations of a Gaussian mixture over final log-risk;
* an **arrival-time head** predicting when the next CDM will land, which the
  value-of-waiting engine needs in order to price the option of waiting.

A temporal convolution runs alongside the recurrence as a comparator over
short spans, which is what lets the model react to an abrupt jump between two
consecutive messages rather than smoothing it away.

Why a mixture rather than a single Gaussian: the target is genuinely bimodal.
A large fraction of events collapse to the ``-30`` floor while the remainder
settle somewhere continuous, and a unimodal density is forced to straddle the
two and be wrong about both.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ForecasterConfig",
    "RiskForecaster",
    "MixtureDistribution",
    "mixture_nll",
]

_LOG_2PI = math.log(2.0 * math.pi)


@dataclass
class ForecasterConfig:
    n_features: int
    hidden_size: int = 128
    n_layers: int = 2
    n_mixture: int = 5
    conv_channels: int = 64
    dropout: float = 0.15
    min_sigma: float = 0.05
    """Floor on mixture component width. Without it the likelihood is
    unbounded: a component can collapse onto a single training point and drive
    the loss to negative infinity."""


@dataclass
class MixtureDistribution:
    """A batch of Gaussian mixtures over final log-risk.

    All tensors are ``(batch, n_mixture)`` except where noted.
    """

    weights: torch.Tensor
    means: torch.Tensor
    sigmas: torch.Tensor

    def mean(self) -> torch.Tensor:
        """Expected value of the mixture, shape ``(batch,)``."""
        return (self.weights * self.means).sum(dim=-1)

    def variance(self) -> torch.Tensor:
        """Total variance, including the spread between components.

        The between-component term is what carries the model's structural
        uncertainty; dropping it would understate the spread badly on the
        bimodal events this mixture exists to represent.
        """
        mean = self.mean().unsqueeze(-1)
        within = (self.weights * self.sigmas.pow(2)).sum(dim=-1)
        between = (self.weights * (self.means - mean).pow(2)).sum(dim=-1)
        return within + between

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Log density at ``value``, shape ``(batch,)``."""
        value = value.unsqueeze(-1)
        component_log_prob = (
            -0.5 * _LOG_2PI
            - torch.log(self.sigmas)
            - 0.5 * ((value - self.means) / self.sigmas).pow(2)
        )
        return torch.logsumexp(torch.log(self.weights + 1e-12) + component_log_prob, dim=-1)

    def cdf(self, value: torch.Tensor) -> torch.Tensor:
        """Mixture CDF at ``value``. Used for calibration and threshold queries."""
        value = value.unsqueeze(-1)
        normal_cdf = 0.5 * (
            1.0 + torch.erf((value - self.means) / (self.sigmas * math.sqrt(2.0)))
        )
        return (self.weights * normal_cdf).sum(dim=-1)

    def probability_above(self, threshold: float) -> torch.Tensor:
        """Probability that final risk exceeds a threshold.

        This is the quantity the decision engine actually consumes.
        """
        thresholds = torch.full_like(self.mean(), threshold)
        return 1.0 - self.cdf(thresholds)

    def conditional_mean_above(self, threshold: float) -> torch.Tensor:
        """``E[X | X >= threshold]``, computed exactly per component.

        Each Gaussian component's truncated mean has a closed form, and the
        mixture's conditional mean is the component conditional means weighted
        by each component's share of the surviving probability mass.

        This exists because the *unconditional* mean is the wrong summary of a
        bimodal forecast. Roughly four events in five collapse to the ``-30``
        floor, so the mean of a distribution that puts 15% of its mass near
        ``-5`` and 85% at the floor sits around ``-26``: a number that
        describes neither outcome and is below any threshold anyone cares
        about. Conditioning on the branch that matters gives a value that is
        actually a statement about the dangerous case.
        """
        alpha = (threshold - self.means) / self.sigmas
        # Survival function and standard normal density at the truncation point.
        survival = 0.5 * torch.erfc(alpha / math.sqrt(2.0))
        density = torch.exp(-0.5 * alpha.pow(2)) / math.sqrt(2.0 * math.pi)

        # Inverse Mills ratio, guarded: for a component whose mass lies far
        # below the threshold both terms underflow and the ratio is
        # numerically 0/0, in which case the component contributes nothing.
        safe_survival = survival.clamp(min=1e-12)
        component_conditional = self.means + self.sigmas * (density / safe_survival)

        mass = self.weights * survival
        total_mass = mass.sum(dim=-1)
        weighted = (mass * component_conditional).sum(dim=-1)

        # Where essentially no mass sits above the threshold the conditional
        # mean is undefined; fall back to the threshold itself.
        return torch.where(
            total_mass > 1e-10,
            weighted / total_mass.clamp(min=1e-12),
            torch.full_like(total_mass, threshold),
        )

    def bin_probabilities(self, centres: torch.Tensor) -> torch.Tensor:
        """Mass the mixture assigns to each bin of a discrete risk grid.

        Returns ``(batch, n_bins)``. Bin boundaries are the midpoints between
        consecutive centres, with the outermost bins running to infinity, so
        the returned rows sum to one.

        This exists so the decision engine can consume the forecast *as a
        distribution*. Summarising the mixture by its mean and standard
        deviation and rebuilding a Gaussian from those two numbers looks
        harmless and is not: the target here is strongly bimodal, with most
        mass at the ``-30`` floor and the rest near ``-5``. The pooled standard
        deviation of that shape is enormous -- 8 in log10 is typical -- and a
        Gaussian that wide smears mass across twenty orders of magnitude,
        including a long tail above the action threshold that the mixture never
        put there.

        Because expected collision probability weights by ``10**risk``, that
        phantom tail dominates the expectation completely. A forecast that
        confidently says "this event has decayed to the floor" would come out
        of the Gaussian summary with an expected probability above 1e-5, and
        the decision engine would order a burn on it. Carrying the real mixture
        through is what makes the expectation mean what it says.
        """
        centres = torch.as_tensor(centres, dtype=self.means.dtype, device=self.means.device)
        midpoints = 0.5 * (centres[1:] + centres[:-1])
        # Finite stand-ins for the infinite outer edges; erf saturates long
        # before this, so the mass captured is exact to machine precision.
        bounds = torch.cat(
            [
                torch.tensor([-1e6], dtype=centres.dtype, device=centres.device),
                midpoints,
                torch.tensor([1e6], dtype=centres.dtype, device=centres.device),
            ]
        )

        batch = self.means.shape[0]
        cdfs = torch.stack(
            [self.cdf(bound.expand(batch)) for bound in bounds], dim=-1
        )
        mass = cdfs[:, 1:] - cdfs[:, :-1]
        mass = mass.clamp(min=0.0)
        return mass / mass.sum(dim=-1, keepdim=True).clamp(min=1e-30)

    def quantile(self, q: float, lo: float = -35.0, hi: float = 2.0, iters: int = 60) -> torch.Tensor:
        """Quantile by bisection on the CDF.

        The mixture CDF has no closed-form inverse. Bisection is used rather
        than a solver because it is trivially vectorised over the batch and
        cannot fail to converge on a monotone function.
        """
        low = torch.full_like(self.mean(), lo)
        high = torch.full_like(self.mean(), hi)
        for _ in range(iters):
            mid = 0.5 * (low + high)
            too_low = self.cdf(mid) < q
            low = torch.where(too_low, mid, low)
            high = torch.where(too_low, high, mid)
        return 0.5 * (low + high)

    def detach_numpy(self) -> dict[str, np.ndarray]:
        return {
            "weights": self.weights.detach().cpu().numpy(),
            "means": self.means.detach().cpu().numpy(),
            "sigmas": self.sigmas.detach().cpu().numpy(),
        }


class RiskForecaster(nn.Module):
    """GRU encoder with a mixture-density head and an arrival-time head."""

    def __init__(self, config: ForecasterConfig):
        super().__init__()
        self.config = config

        self.input_norm = nn.LayerNorm(config.n_features)

        self.gru = nn.GRU(
            input_size=config.n_features,
            hidden_size=config.hidden_size,
            num_layers=config.n_layers,
            batch_first=True,
            dropout=config.dropout if config.n_layers > 1 else 0.0,
        )

        # Temporal comparator: a short causal convolution that sees abrupt
        # message-to-message changes the recurrence tends to smooth over.
        self.conv = nn.Sequential(
            nn.Conv1d(config.n_features, config.conv_channels, kernel_size=3, padding=2),
            nn.GELU(),
            nn.Conv1d(config.conv_channels, config.conv_channels, kernel_size=3, padding=2),
            nn.GELU(),
        )

        fused_size = config.hidden_size + config.conv_channels
        self.dropout = nn.Dropout(config.dropout)
        self.trunk = nn.Sequential(
            nn.Linear(fused_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

        self.mixture_head = nn.Linear(config.hidden_size, 3 * config.n_mixture)
        self.arrival_head = nn.Linear(config.hidden_size, 2)

    def encode(self, sequences: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode padded sequences into a single vector per event."""
        x = self.input_norm(sequences)

        output, _ = self.gru(x)
        # Sequences are left-padded, so the final timestep is the most recent
        # real message for every event regardless of length.
        recurrent = output[:, -1, :]

        # Causal convolution: trim the right padding introduced by 'padding=2'
        # so no timestep can see its own future.
        conv_in = x.transpose(1, 2)
        conv_out = self.conv(conv_in)[:, :, : x.shape[1]]
        masked = conv_out * mask.unsqueeze(1)
        denominator = mask.sum(dim=1).clamp(min=1.0).unsqueeze(1)
        convolutional = masked.sum(dim=2) / denominator

        fused = torch.cat([recurrent, convolutional], dim=-1)
        return self.trunk(self.dropout(fused))

    def forward(
        self,
        sequences: torch.Tensor,
        mask: torch.Tensor,
        anchor: torch.Tensor | None = None,
    ) -> tuple[MixtureDistribution, torch.Tensor]:
        """Returns the risk distribution and the predicted next-CDM arrival.

        ``anchor`` is the most recent admissible risk value -- exactly what
        ESA's baseline submits. When supplied, the mixture means are predicted
        *relative* to it, so the network learns the correction to the baseline
        rather than having to rediscover the baseline itself.

        This is not a cosmetic change. Measured directly, the raw network
        ranked high-risk events worse than the one-line baseline (AUC 0.943
        against 0.983): with fewer than a hundred high-risk events to learn
        from, it could not recover a relationship that is essentially handed to
        it for free. Anchoring makes the baseline the model's prior, so the
        only thing it has to learn is where that prior is wrong -- which is the
        part there is actually signal for.

        The arrival head emits a log-normal: gaps between messages are
        strictly positive and heavily right-skewed, so predicting the log is
        both better behaved and incapable of producing a negative time.
        """
        latent = self.encode(sequences, mask)

        raw = self.mixture_head(latent)
        n = self.config.n_mixture
        logits, means, log_sigmas = raw[:, :n], raw[:, n : 2 * n], raw[:, 2 * n :]

        weights = F.softmax(logits, dim=-1)
        sigmas = F.softplus(log_sigmas) + self.config.min_sigma

        if anchor is not None:
            # Residual parameterisation: means are offsets from the baseline.
            means = means + anchor.unsqueeze(-1)

        arrival = self.arrival_head(latent)
        arrival_mu = arrival[:, 0]
        arrival_log_sigma = arrival[:, 1].clamp(-5.0, 3.0)

        distribution = MixtureDistribution(weights=weights, means=means, sigmas=sigmas)
        return distribution, torch.stack([arrival_mu, arrival_log_sigma], dim=-1)


def mixture_nll(
    distribution: MixtureDistribution,
    targets: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cost-sensitive negative log-likelihood.

    ``weights`` carries the importance weighting that handles the class
    imbalance. Of roughly nine thousand events fewer than a hundred are high
    risk, and an unweighted likelihood is optimised almost entirely by
    modelling the harmless majority well.

    Importance weighting is used rather than resampling because resampling
    would distort the very quantity we are trying to calibrate: if high-risk
    events are duplicated, the predicted density stops matching the observed
    frequency and the calibration numbers become meaningless.
    """
    log_prob = distribution.log_prob(targets)
    if weights is None:
        return -log_prob.mean()
    return -(log_prob * weights).sum() / weights.sum().clamp(min=1e-8)


def arrival_nll(
    arrival: torch.Tensor,
    time_to_next: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Log-normal negative log-likelihood for the next-CDM arrival time.

    Events whose next message never arrived within the corpus contribute
    nothing, hence the validity mask.
    """
    if valid.sum() == 0:
        return arrival.sum() * 0.0

    mu = arrival[:, 0][valid]
    log_sigma = arrival[:, 1][valid]
    sigma = log_sigma.exp()
    log_target = torch.log(time_to_next[valid].clamp(min=1e-3))

    nll = log_sigma + 0.5 * _LOG_2PI + 0.5 * ((log_target - mu) / sigma).pow(2)
    return nll.mean()
