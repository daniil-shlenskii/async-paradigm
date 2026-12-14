"""Pure-NumPy time-conditioned MLP for 2D diffusion (forward, backward/Adam, save/load)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from core.dynamics import DDPMSchedule


def _sinusoidal_embedding(t: np.ndarray, dim: int) -> np.ndarray:
    """Map 1D timestep array t (N,) to sinusoidal features (N, dim), float32."""
    half = dim // 2
    freqs = np.exp(
        -math.log(10_000.0)
        * np.arange(half, dtype=np.float32)
        / max(half - 1, 1)
    )
    args = t.astype(np.float32)[:, None] * freqs[None, :]
    return np.concatenate([np.sin(args), np.cos(args)], axis=-1).astype(np.float32)


def _silu(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (silu(z), sigmoid(z)) for reuse in backprop."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    return z * sig, sig


class DiffusionMLP:
    """Time-conditioned MLP predicting diffusion noise eps(x, t) in pure NumPy."""

    def __init__(
        self,
        state_dim: int = 2,
        hidden_dim: int = 256,
        num_layers: int = 3,
        time_dim: int = 32,
        seed: int = 0,
    ) -> None:
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.time_dim = int(time_dim)

        rng = np.random.default_rng(seed)
        dims = [state_dim + time_dim] + [hidden_dim] * num_layers + [state_dim]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []

        for d_in, d_out in zip(dims[:-1], dims[1:]):
            scale = math.sqrt(2.0 / d_in) if d_out != state_dim else math.sqrt(1.0 / d_in)
            self.weights.append(
                (rng.standard_normal((d_in, d_out)) * scale).astype(np.float32)
            )
            self.biases.append(np.zeros(d_out, dtype=np.float32))

    def forward(self, x: np.ndarray, t: int | np.ndarray) -> np.ndarray:
        """Evaluate eps_pred(x, t). x: (B, D), t: scalar int or (B,)."""
        if np.ndim(t) == 0:
            t_emb_1 = _sinusoidal_embedding(np.array([int(t)], dtype=np.float32), self.time_dim)
            t_emb = np.broadcast_to(t_emb_1, (x.shape[0], self.time_dim))
        else:
            t_emb = _sinusoidal_embedding(np.asarray(t, dtype=np.float32), self.time_dim)

        h = np.concatenate([x, t_emb], axis=-1)

        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            z = h @ W + b
            h, _ = _silu(z)
        return h @ self.weights[-1] + self.biases[-1]

    __call__ = forward

    def fit(
        self,
        data: np.ndarray,
        schedule: DDPMSchedule,
        *,
        steps: int = 3000,
        batch_size: int = 256,
        lr: float = 2e-3,
        seed: int = 0,
        log_every: int = 500,
    ) -> list[float]:
        """Train with MSE denoising loss and Adam optimizer in pure NumPy."""
        rng = np.random.default_rng(seed)
        n_data = data.shape[0]
        n_layers = len(self.weights)

        m_W = [np.zeros_like(W) for W in self.weights]
        v_W = [np.zeros_like(W) for W in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

        losses: list[float] = []
        for step in range(1, steps + 1):
            idx = rng.integers(0, n_data, size=batch_size)
            x_clean = data[idx]
            t = rng.integers(0, schedule.num_steps, size=batch_size, dtype=np.int32)
            noise = rng.standard_normal(x_clean.shape).astype(np.float32)
            x_noisy = schedule.add_noise(x_clean, noise, t)

            # Forward pass with activation cache
            t_emb = _sinusoidal_embedding(t, self.time_dim)
            h = np.concatenate([x_noisy, t_emb], axis=-1)
            hs = [h]
            zs = []
            sigs = []
            for W, b in zip(self.weights[:-1], self.biases[:-1]):
                z = h @ W + b
                h, sig = _silu(z)
                zs.append(z)
                sigs.append(sig)
                hs.append(h)
            pred = h @ self.weights[-1] + self.biases[-1]

            diff = pred - noise
            loss = float(np.mean(diff * diff))
            losses.append(loss)

            # Backward pass
            grad = (2.0 / diff.size) * diff
            g_W = [None] * n_layers
            g_b = [None] * n_layers

            for i in range(n_layers - 1, -1, -1):
                g_W[i] = hs[i].T @ grad
                g_b[i] = grad.sum(axis=0)
                if i > 0:
                    grad_h = grad @ self.weights[i].T
                    z_prev = zs[i - 1]
                    sig_prev = sigs[i - 1]
                    grad = grad_h * (sig_prev * (1.0 + z_prev * (1.0 - sig_prev)))

            # Cosine lr decay + Adam update
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / steps))
            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for i in range(n_layers):
                m_W[i] = beta1 * m_W[i] + (1.0 - beta1) * g_W[i]
                v_W[i] = beta2 * v_W[i] + (1.0 - beta2) * (g_W[i] * g_W[i])
                self.weights[i] -= cur_lr * (m_W[i] / bc1) / (np.sqrt(v_W[i] / bc2) + eps_adam)

                m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * g_b[i]
                v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (g_b[i] * g_b[i])
                self.biases[i] -= cur_lr * (m_b[i] / bc1) / (np.sqrt(v_b[i] / bc2) + eps_adam)

            if log_every and (step % log_every == 0 or step == steps):
                avg_loss = float(np.mean(losses[-min(100, len(losses)) :]))
                print(f"step {step:4d}/{steps} | loss={avg_loss:.4f} | lr={cur_lr:.2e}")

        return losses

    def save(self, path: str | Path, schedule: DDPMSchedule) -> None:
        """Save weights and schedule hyperparameters to a single .npz file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dim": np.int32(self.state_dim),
            "hidden_dim": np.int32(self.hidden_dim),
            "num_layers": np.int32(self.num_layers),
            "time_dim": np.int32(self.time_dim),
            "num_steps": np.int32(schedule.num_steps),
            "beta_start": np.float32(schedule.beta_start),
            "beta_end": np.float32(schedule.beta_end),
        }
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            payload[f"W{i}"] = W
            payload[f"b{i}"] = b
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> tuple["DiffusionMLP", DDPMSchedule]:
        """Load weights and matching DDPMSchedule from .npz."""
        data = np.load(path)
        model = cls(
            state_dim=int(data["state_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            num_layers=int(data["num_layers"]),
            time_dim=int(data["time_dim"]),
        )
        n_layers = len(model.weights)
        model.weights = [data[f"W{i}"].astype(np.float32) for i in range(n_layers)]
        model.biases = [data[f"b{i}"].astype(np.float32) for i in range(n_layers)]
        schedule = DDPMSchedule(
            num_steps=int(data["num_steps"]),
            beta_start=float(data["beta_start"]),
            beta_end=float(data["beta_end"]),
        )
        return model, schedule
