"""2D toy datasets, DDPM diffusion schedule, and deterministic trajectory noise."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def make_swiss_roll(n: int, noise: float = 0.05, seed: int = 0) -> np.ndarray:
    """Return 2D Swiss Roll points roughly in [-1.5, 1.5], shape (n, 2), float32."""
    rng = np.random.default_rng(seed)
    t = 1.5 * math.pi * (1.0 + 2.0 * rng.random(n))
    pts = np.stack([t * np.cos(t), t * np.sin(t)], axis=-1) / 8.0
    if noise > 0.0:
        pts = pts + noise * rng.standard_normal(pts.shape)
    return pts.astype(np.float32)


def make_eight_gaussians(
    n: int, scale: float = 2.0, std: float = 0.1, seed: int = 0
) -> np.ndarray:
    """Return 2D points from 8 Gaussians on a circle, shape (n, 2), float32."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * math.pi, 9)[:-1]
    centers = np.stack([np.cos(angles), np.sin(angles)], axis=-1) * scale
    idx = rng.integers(0, 8, size=n)
    pts = centers[idx] + std * rng.standard_normal((n, 2))
    return pts.astype(np.float32)


@dataclass
class DDPMSchedule:
    """Precomputed discrete DDPM schedule for incremental Picard updates.

    Reverse sampling runs over step index k = 0, ..., num_steps - 1, corresponding
    to diffusion timestep t_k = num_steps - 1 - k:

        x_{k+1} = x_k + drift(x_k, k, eps_pred) + Z_k,   Z_k ~ N(0, noise_std[k]^2 I)
    """

    num_steps: int = 100
    beta_start: float = 1e-4
    beta_end: float = 0.08
    var_floor: float = 1e-6

    def __post_init__(self) -> None:
        betas = np.linspace(
            self.beta_start, self.beta_end, self.num_steps, dtype=np.float64
        )
        alphas = 1.0 - betas
        alpha_bar = np.cumprod(alphas)

        # Forward diffusion coefficients indexed by t in [0, T-1]
        self.sqrt_alpha_bar = np.sqrt(alpha_bar).astype(np.float32)
        self.sqrt_one_minus_alpha_bar = np.sqrt(1.0 - alpha_bar).astype(np.float32)

        # Reverse sampling arrays indexed by k = 0, ..., T-1 (t_k = T-1-k)
        self.t_schedule = np.arange(self.num_steps - 1, -1, -1, dtype=np.int32)

        x_coeff = np.empty(self.num_steps, dtype=np.float64)
        eps_coeff = np.empty(self.num_steps, dtype=np.float64)
        noise_std = np.zeros(self.num_steps, dtype=np.float64)
        variance = np.empty(self.num_steps, dtype=np.float64)

        for k, t in enumerate(self.t_schedule):
            ap_t = alpha_bar[t]
            ap_prev = alpha_bar[t - 1] if t > 0 else 1.0
            alpha_t = alphas[t]
            beta_t = betas[t]

            x_coeff[k] = (1.0 / math.sqrt(alpha_t)) - 1.0
            eps_coeff[k] = -beta_t / (math.sqrt(alpha_t) * math.sqrt(1.0 - ap_t))

            post_var = max(((1.0 - ap_prev) / (1.0 - ap_t)) * beta_t, 1e-20)
            noise_std[k] = math.sqrt(post_var) if t > 0 else 0.0
            variance[k] = max(post_var, self.var_floor)

        self.x_coeff = x_coeff.astype(np.float32)
        self.eps_coeff = eps_coeff.astype(np.float32)
        self.noise_std = noise_std.astype(np.float32)
        self.variance = variance.astype(np.float32)

    def add_noise(
        self, x_clean: np.ndarray, eps: np.ndarray, t: np.ndarray
    ) -> np.ndarray:
        """Forward noising q(x_t | x_0) for training."""
        s1 = self.sqrt_alpha_bar[t][:, None]
        s2 = self.sqrt_one_minus_alpha_bar[t][:, None]
        return s1 * x_clean + s2 * eps

    def drift(self, x: np.ndarray, k: int, eps_pred: np.ndarray) -> np.ndarray:
        """Deterministic increment d_k = x_{k+1}^{det} - x_k for a single step k."""
        return self.x_coeff[k] * x + self.eps_coeff[k] * eps_pred


def sample_initial_noise(
    batch_size: int,
    state_dim: int,
    schedule: DDPMSchedule,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic (x0, Z) shared across Sequential, Sync, and Async solvers.

    Returns:
        x0: shape (B, D), float32
        Z:  shape (T, B, D), float32, scaled by schedule.noise_std
    """
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal((batch_size, state_dim)).astype(np.float32)
    eps = rng.standard_normal((schedule.num_steps, batch_size, state_dim)).astype(
        np.float32
    )
    Z = eps * schedule.noise_std[:, None, None]
    return x0, Z
