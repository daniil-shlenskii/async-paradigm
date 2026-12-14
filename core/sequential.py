"""Sequential ground-truth sampler and shared result / utility types."""

from __future__ import annotations

import resource
import sys
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from core.dynamics import DDPMSchedule


def get_peak_rss_mb() -> float:
    """Return process peak RSS in MB (portable across macOS and Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return float(rss) / divisor


def simulate_delay(
    rank: int,
    rng: np.random.Generator,
    mode: str = "none",
    delay_ms: float = 0.0,
    straggler_rank: int = 1,
) -> None:
    """Simulate realistic worker latency on top of neural network evaluation.

    Modes:
        - "none": no artificial delay (pure CPU compute)
        - "straggler": rank == straggler_rank sleeps for delay_ms on every step
        - "jitter": every worker sleeps for an Exponential(mean=delay_ms) delay
    """
    if mode == "none" or delay_ms <= 0.0:
        return
    if mode == "straggler":
        if rank == straggler_rank:
            time.sleep(delay_ms * 1e-3)
    elif mode == "jitter":
        dt = float(rng.exponential(delay_ms))
        time.sleep(dt * 1e-3)
    else:
        raise ValueError(f"Unknown delay mode: {mode}")


@dataclass
class SampleResult:
    """Unified output container for Sequential, Sync MPI, and Async MPI solvers."""

    samples: np.ndarray
    wall_time_ms: float
    passes: int
    nfe: int
    rss_worker_mb: float = 0.0
    rss_total_mb: float = 0.0
    strides: list[int] = field(default_factory=list)
    events: list[tuple[int, int, float, float]] = field(default_factory=list)


def sequential_sample(
    model: Callable[[np.ndarray, int], np.ndarray],
    schedule: DDPMSchedule,
    x0: np.ndarray,
    Z: np.ndarray,
    *,
    delay_mode: str = "none",
    delay_ms: float = 0.0,
    seed: int = 0,
) -> SampleResult:
    """Exact T-step sequential DDPM sampling oracle."""
    x = x0.copy()
    T = schedule.num_steps
    rng = np.random.default_rng(seed + 1000)

    t0 = time.perf_counter()
    for k in range(T):
        eps_pred = model(x, int(schedule.t_schedule[k]))
        simulate_delay(0, rng, mode=delay_mode, delay_ms=delay_ms, straggler_rank=0)
        x = x + schedule.drift(x, k, eps_pred) + Z[k]
    wall_ms = (time.perf_counter() - t0) * 1e3

    rss = get_peak_rss_mb()
    return SampleResult(
        samples=x,
        wall_time_ms=wall_ms,
        passes=T,
        nfe=T,
        rss_worker_mb=rss,
        rss_total_mb=rss,
        strides=[1] * T,
    )
