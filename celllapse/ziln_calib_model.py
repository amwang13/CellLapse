"""
ZILN calibration head — post-hoc replacement for the DDIM decoder
sampling step. Input: z_sem (60-d). Output: 3 heads of (264,) each:
  - log_mu     : LogNormal location
  - log_sigma  : LogNormal scale (in log space, will exp)
  - logit_pi   : zero probability (will sigmoid)

Sampling: x = (1 - Bernoulli(π)) · LogNormal(μ, σ)

This generalises the zero gate: gate output `p_zero` ≈ this head's `π`,
but here we ALSO predict the non-zero distribution shape, instead of
relying on the (smooth, low-variance) DDIM output.
"""
import math
import numpy as np
import torch as th
import torch.nn as nn


class ZILNCalibHead(nn.Module):
    def __init__(self, latent_dim=60, gene_size=264, hidden=512, dropout=0.1):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),     nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),     nn.SiLU(),
        )
        self.head_logmu  = nn.Linear(hidden, gene_size)
        self.head_logsig = nn.Linear(hidden, gene_size)
        self.head_logitp = nn.Linear(hidden, gene_size)

    def forward(self, z):
        h = self.shared(z)
        return self.head_logmu(h), self.head_logsig(h), self.head_logitp(h)


def ziln_nll(x_observed, log_mu, log_sigma, logit_pi,
             zero_threshold=0.01, log_floor=1e-3, eps=1e-9,
             z_clamp=10.0, pi_clamp=0.01,
             log_sigma_min=-2.0, log_sigma_max=2.0,
             log_mu_min=-8.0, log_mu_max=8.0):
    """Zero-Inflated LogNormal negative log-likelihood.

    Numerical safety (5/10 update — fixes 8-tp BVO NaN at step 367-872):
      - z_clamp=10 (was 50): bounds gradient w.r.t. log_sigma to ~z² ≤ 100
        (was up to 2500 → blow-up at lr 1e-4)
      - pi_clamp=0.01 (was 1e-9): bounds log(1-pi) to log(0.01) = -4.6
        (was log(1e-9) = -20.7 → unbounded loss for non-zero in ~all-zero genes)
      - log_sigma ∈ [-2, 2] (was [-3, 3]): tighter to avoid exp(σ) blow-up
      - log_mu ∈ [-8, 8] (was [-10, 10])

    These tighter clamps are still wide enough to capture realistic
    sc-RNA expression distributions but prevent outlier-driven NaN
    in datasets with extreme zero-inflation patterns (e.g., 8-tp BVO
    with 95%+ zero genes for lineage-specific markers).

    P(x=0)  = π,  P(x>0) = (1-π) · LogNormal(x; μ, σ²)
    """
    pi = th.sigmoid(logit_pi).clamp(pi_clamp, 1 - pi_clamp)
    log_sigma_clamped = log_sigma.clamp(min=log_sigma_min, max=log_sigma_max)
    sigma = th.exp(log_sigma_clamped)
    log_mu_clamped = log_mu.clamp(min=log_mu_min, max=log_mu_max)

    is_zero = (x_observed < zero_threshold).float()
    is_nonzero = 1.0 - is_zero

    loss_zero = -th.log(pi) * is_zero

    x_nz = x_observed.clamp(min=log_floor)
    log_x = th.log(x_nz)
    z = (log_x - log_mu_clamped) / sigma
    z = z.clamp(min=-z_clamp, max=z_clamp)  # tightened
    log_lognormal_pdf = (-0.5 * z * z) - log_sigma_clamped - 0.5 * math.log(2 * math.pi) - log_x
    loss_nonzero = (-th.log(1 - pi) - log_lognormal_pdf) * is_nonzero

    return (loss_zero + loss_nonzero).mean()


@th.no_grad()
def sample_ziln(log_mu, log_sigma, logit_pi, eps=1e-9):
    """Sample cells from ZILN parameters.
    Returns x: (B, G) with zeros and lognormal positive values.
    """
    pi = th.sigmoid(logit_pi).clamp(eps, 1 - eps)
    log_sigma = log_sigma.clamp(min=-3.0, max=3.0)
    log_mu = log_mu.clamp(min=-10.0, max=10.0)
    sigma = th.exp(log_sigma)
    keep_mask = th.bernoulli(1.0 - pi)               # 1 = non-zero
    noise = th.randn_like(log_mu)
    log_x = log_mu + sigma * noise
    x = th.exp(log_x.clamp(max=15.0)) * keep_mask
    return x
