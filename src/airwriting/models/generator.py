"""Baseline generator: a conditional variational autoencoder (CVAE) over trajectories.

Each digit is a fixed-length sequence of (x, y) points. The encoder maps a sequence and
its label to a small latent vector; the decoder maps a latent vector and a label back to
a sequence. To generate a "7", sample the latent vector from a standard normal and decode
it with the label 7. Generated trajectories can be rasterized and scored by the
classifier as a sanity check.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TrajectoryCVAE(nn.Module):
    def __init__(self, n_points: int = 64, n_classes: int = 10, latent_dim: int = 8,
                 hidden: int = 256):
        super().__init__()
        self.n_points, self.n_classes, self.latent_dim = n_points, n_classes, latent_dim
        d_in = n_points * 2 + n_classes
        self.encoder = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU())
        self.to_mu = nn.Linear(hidden, latent_dim)
        self.to_logvar = nn.Linear(hidden, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim + n_classes, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU(),
                                     nn.Linear(hidden, n_points * 2), nn.Tanh())

    def _onehot(self, y):
        return F.one_hot(y, self.n_classes).float()

    def encode(self, x, y):
        h = self.encoder(torch.cat([x.flatten(1), self._onehot(y)], dim=1))
        return self.to_mu(h), self.to_logvar(h)

    def decode(self, z, y):
        out = self.decoder(torch.cat([z, self._onehot(y)], dim=1))
        return out.view(-1, self.n_points, 2)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, y), mu, logvar

    @staticmethod
    def loss(recon, x, mu, logvar, beta: float = 1.0):
        rec = F.mse_loss(recon, x, reduction="sum") / x.shape[0]
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.shape[0]
        return rec + beta * kl, rec, kl

    @torch.no_grad()
    def sample(self, labels: torch.Tensor) -> torch.Tensor:
        z = torch.randn(len(labels), self.latent_dim, device=labels.device)
        return self.decode(z, labels)
