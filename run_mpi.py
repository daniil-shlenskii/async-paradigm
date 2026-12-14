"""MPI CLI runner for Sequential, Sync ParaDiGMS, and Async ParaDiGMS sampling.

Example:
    VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \\
    mpiexec -n 5 python run_mpi.py --mode async --batch-size 2048 --W 8 --tol 0.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from mpi4py import MPI

from core.async_mpi import async_mpi_sample
from core.dynamics import sample_initial_noise
from core.model import DiffusionMLP
from core.sequential import sequential_sample
from core.sync_mpi import sync_mpi_sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ParaDiGMS MPI samplers.")
    parser.add_argument("--mode", choices=["seq", "sync", "async"], default="async")
    parser.add_argument("--weights", type=str, default="weights/swiss_roll_mlp.npz")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--W", type=int, default=8, help="Sliding window size")
    parser.add_argument("--tol", type=float, default=0.1, help="Picard error tolerance")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay-mode", choices=["none", "straggler", "jitter"], default="none")
    parser.add_argument("--delay-ms", type=float, default=0.0)
    parser.add_argument("--straggler-rank", type=int, default=1)
    parser.add_argument("--no-backup", action="store_true", help="Disable straggler backup in async")
    parser.add_argument("--record-events", action="store_true")
    parser.add_argument("--save-samples", type=str, default=None)
    parser.add_argument("--save-events", type=str, default=None)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    model, schedule = DiffusionMLP.load(args.weights)

    if rank == 0:
        x0, Z = sample_initial_noise(args.batch_size, model.state_dim, schedule, seed=args.seed)
    else:
        x0, Z = None, None

    if args.mode == "seq":
        res = (
            sequential_sample(
                model,
                schedule,
                x0,
                Z,
                delay_mode=args.delay_mode,
                delay_ms=args.delay_ms,
                seed=args.seed,
            )
            if rank == 0
            else None
        )
    elif args.mode == "sync":
        res = sync_mpi_sample(
            comm,
            model,
            schedule,
            x0,
            Z,
            window_size=args.W,
            tol=args.tol,
            delay_mode=args.delay_mode,
            delay_ms=args.delay_ms,
            straggler_rank=args.straggler_rank,
            seed=args.seed,
            record_events=args.record_events,
        )
    else:
        res = async_mpi_sample(
            comm,
            model,
            schedule,
            x0,
            Z,
            window_size=args.W,
            tol=args.tol,
            delay_mode=args.delay_mode,
            delay_ms=args.delay_ms,
            straggler_rank=args.straggler_rank,
            seed=args.seed,
            record_events=args.record_events,
            enable_backup=not args.no_backup,
        )

    if rank == 0 and res is not None:
        if args.save_samples:
            out = Path(args.save_samples)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, res.samples)
        if args.save_events and args.record_events:
            out_ev = Path(args.save_events)
            out_ev.parent.mkdir(parents=True, exist_ok=True)
            out_ev.write_text(json.dumps(res.events))

        summary = {
            "mode": args.mode,
            "nprocs": comm.Get_size(),
            "batch_size": args.batch_size,
            "W": args.W,
            "tol": args.tol,
            "delay_mode": args.delay_mode,
            "delay_ms": args.delay_ms,
            "wall_time_ms": round(res.wall_time_ms, 3),
            "passes": res.passes,
            "nfe": res.nfe,
            "rss_worker_mb": round(res.rss_worker_mb, 2),
            "rss_total_mb": round(res.rss_total_mb, 2),
        }
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
