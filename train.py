"""Train a pure-NumPy 2D diffusion MLP and save weights to weights/swiss_roll_mlp.npz."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from core.dynamics import DDPMSchedule, make_eight_gaussians, make_swiss_roll, sample_initial_noise
from core.model import DiffusionMLP
from core.sequential import sequential_sample

DATASETS = {
    "swiss_roll": make_swiss_roll,
    "eight_gaussians": make_eight_gaussians,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pure-NumPy 2D diffusion MLP.")
    parser.add_argument("--dataset", choices=list(DATASETS), default="swiss_roll")
    parser.add_argument("--steps", type=int, default=4000, help="Adam training steps")
    parser.add_argument("--diffusion-steps", type=int, default=100, help="DDPM steps T")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="weights/swiss_roll_mlp.npz")
    args = parser.parse_args()

    data = DATASETS[args.dataset](8192, seed=args.seed)
    schedule = DDPMSchedule(num_steps=args.diffusion_steps)
    model = DiffusionMLP(
        state_dim=2,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        seed=args.seed,
    )

    t0 = time.perf_counter()
    model.fit(
        data,
        schedule,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        log_every=500,
    )
    elapsed = time.perf_counter() - t0
    model.save(args.out, schedule)
    print(f"Saved weights to {Path(args.out).resolve()} (trained in {elapsed:.2f}s)")

    # Quick sequential sanity check
    x0, Z = sample_initial_noise(2048, 2, schedule, seed=42)
    res = sequential_sample(model, schedule, x0, Z)
    print(
        f"Sequential check (B=2048, T={schedule.num_steps}): "
        f"{res.wall_time_ms:.1f} ms | mean={res.samples.mean(axis=0).round(3)} "
        f"| std={res.samples.std(axis=0).round(3)}"
    )


if __name__ == "__main__":
    main()
