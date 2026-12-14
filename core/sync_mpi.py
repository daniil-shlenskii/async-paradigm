"""Synchronous sliding-window ParaDiGMS sampler over MPI."""

from __future__ import annotations

from typing import Callable

import numpy as np
from mpi4py import MPI

from core.dynamics import DDPMSchedule
from core.sequential import SampleResult, get_peak_rss_mb, simulate_delay


def _split_steps(num_steps: int, nprocs: int) -> np.ndarray:
    """Distribute `num_steps` window tasks as evenly as possible across `nprocs` ranks."""
    sizes = np.full(nprocs, num_steps // nprocs, dtype=np.int32)
    sizes[: num_steps % nprocs] += 1
    return sizes


def sync_mpi_sample(
    comm: MPI.Comm,
    model: Callable[[np.ndarray, int], np.ndarray],
    schedule: DDPMSchedule,
    x0: np.ndarray | None,
    Z: np.ndarray | None,
    *,
    window_size: int = 8,
    tol: float = 0.1,
    delay_mode: str = "none",
    delay_ms: float = 0.0,
    straggler_rank: int = 1,
    seed: int = 0,
    record_events: bool = False,
) -> SampleResult | None:
    """Run synchronous ParaDiGMS where all P MPI ranks evaluate the active window in parallel.

    Works for any number of MPI processes P >= 1 regardless of window_size W
    (including P = 1, P not dividing W, and P > W).
    """
    rank = comm.Get_rank()
    nprocs = comm.Get_size()

    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if tol < 0.0:
        raise ValueError(f"tol must be >= 0, got {tol}")

    # Broadcast shapes and initial noise so every rank holds the trajectory buffer
    shape_info = (x0.shape, Z.shape) if rank == 0 else None
    x0_shape, z_shape = comm.bcast(shape_info, root=0)
    B, D = x0_shape
    T = schedule.num_steps
    if z_shape != (T, B, D):
        raise ValueError(f"Z shape {z_shape} does not match ({T}, {B}, {D})")

    if rank != 0:
        x0 = np.empty(x0_shape, dtype=np.float32)
        Z = np.empty(z_shape, dtype=np.float32)
    comm.Bcast(x0, root=0)
    comm.Bcast(Z, root=0)

    buf = np.empty((T + 1, B, D), dtype=np.float32)
    buf[0] = x0
    init_end = min(window_size, T)
    buf[1 : init_end + 1] = x0[None, :, :]

    inv_var_norm = (1.0 / (schedule.variance.astype(np.float64) * D)).astype(np.float64)
    scaled_tol = float(tol) ** 2

    rng = np.random.default_rng(seed + 1000 + rank * 97)
    local_events: list[tuple[int, int, float, float]] = []

    begin = 0
    end = init_end
    passes = 0
    nfe = 0
    strides: list[int] = []

    comm.Barrier()
    t_start = MPI.Wtime()

    while begin < T:
        p = end - begin
        sizes = _split_steps(p, nprocs)
        offsets = np.cumsum(sizes, dtype=np.int32) - sizes
        my_count = int(sizes[rank])
        my_offset = int(offsets[rank])

        # 1. Each rank evaluates its assigned window timesteps
        local_delta = np.empty((my_count, B, D), dtype=np.float32)
        for i in range(my_count):
            k = begin + my_offset + i
            ev0 = MPI.Wtime() - t_start if record_events else 0.0
            eps_pred = model(buf[k], int(schedule.t_schedule[k]))
            simulate_delay(
                rank, rng, mode=delay_mode, delay_ms=delay_ms, straggler_rank=straggler_rank
            )
            local_delta[i] = schedule.drift(buf[k], k, eps_pred)
            if record_events:
                ev1 = MPI.Wtime() - t_start
                local_events.append((rank, k, ev0 * 1e3, ev1 * 1e3))

        # 2. Barrier synchronization: gather all window drifts across all ranks
        if nprocs == 1:
            delta_win = local_delta
        else:
            delta_win = np.empty((p, B, D), dtype=np.float32)
            elem_per_step = B * D
            recv_counts = sizes * elem_per_step
            recv_displs = offsets * elem_per_step
            comm.Allgatherv(
                local_delta,
                [delta_win, (recv_counts, recv_displs)],
            )

        # 3. Prefix sum Picard update & shared stride calculation
        cum_delta = np.cumsum(delta_win, axis=0)
        cum_noise = np.cumsum(Z[begin:end], axis=0)
        x_new = buf[begin : begin + 1] + cum_delta + cum_noise

        diff = (x_new - buf[begin + 1 : end + 1]).astype(np.float64)
        err_sq = np.sum(diff * diff, axis=-1)  # (p, B)
        error_ratio = err_sq * inv_var_norm[begin:end, None]  # (p, B)
        any_bad = np.any(error_ratio > scaled_tol, axis=1)  # (p,)

        if np.any(any_bad):
            first_bad = int(np.argmax(any_bad))
            stride = min(1 + first_bad, p)
        else:
            stride = p

        # 4. Commit refined window, advance begin, initialize newly exposed tail
        new_begin = begin + stride
        new_end = min(new_begin + window_size, T)
        buf[begin + 1 : end + 1] = x_new
        if new_end > end:
            buf[end + 1 : new_end + 1] = buf[end : end + 1]

        begin, end = new_begin, new_end
        passes += 1
        nfe += p
        strides.append(stride)

    comm.Barrier()
    wall_ms = (MPI.Wtime() - t_start) * 1e3

    rss_all = comm.gather(get_peak_rss_mb(), root=0)
    all_events_nested = comm.gather(local_events, root=0) if record_events else None

    if rank != 0:
        return None

    events = (
        sorted(
            (ev for sub in all_events_nested for ev in sub),
            key=lambda e: (e[2], e[0]),
        )
        if all_events_nested is not None
        else []
    )
    rss_worker = float(np.mean(rss_all[1:])) if nprocs > 1 else float(rss_all[0])
    return SampleResult(
        samples=buf[T],
        wall_time_ms=wall_ms,
        passes=passes,
        nfe=nfe,
        rss_worker_mb=rss_worker,
        rss_total_mb=float(sum(rss_all)),
        strides=strides,
        events=events,
    )
