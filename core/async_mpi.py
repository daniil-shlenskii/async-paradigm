"""Asynchronous sliding-window ParaDiGMS sampler over MPI (Coordinator + Workers).

Rank 0 acts as a lightweight asynchronous coordinator maintaining the trajectory buffer
and dispatching individual timesteps to workers (ranks 1..P-1) using non-blocking
MPI (Isend / Irecv / Waitany). There is no window-level barrier: as soon as any worker
returns a drift update, the coordinator updates the prefix sums, commits converged steps,
and immediately dispatches the next needed (or straggler-backup) timestep.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from mpi4py import MPI

from core.dynamics import DDPMSchedule
from core.sequential import SampleResult, get_peak_rss_mb, simulate_delay
from core.sync_mpi import sync_mpi_sample

TAG_HEADER = 1
TAG_DATA = 2
TAG_RESULT = 3


def async_mpi_sample(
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
    enable_backup: bool = True,
) -> SampleResult | None:
    """Run asynchronous ParaDiGMS over MPI.

    For P == 1, falls back cleanly to single-process sliding-window ParaDiGMS.
    For P >= 2, rank 0 coordinates and ranks 1..P-1 evaluate timesteps asynchronously.
    """
    rank = comm.Get_rank()
    nprocs = comm.Get_size()

    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if tol < 0.0:
        raise ValueError(f"tol must be >= 0, got {tol}")

    if nprocs == 1:
        return sync_mpi_sample(
            comm,
            model,
            schedule,
            x0,
            Z,
            window_size=window_size,
            tol=tol,
            delay_mode=delay_mode,
            delay_ms=delay_ms,
            straggler_rank=0,
            seed=seed,
            record_events=record_events,
        )

    shape_info = (x0.shape, Z.shape) if rank == 0 else None
    x0_shape, z_shape = comm.bcast(shape_info, root=0)
    B, D = x0_shape
    T = schedule.num_steps
    if z_shape != (T, B, D):
        raise ValueError(f"Z shape {z_shape} does not match ({T}, {B}, {D})")

    comm.Barrier()
    t_start = MPI.Wtime()

    if rank != 0:
        local_events = _worker_loop(
            comm,
            rank,
            model,
            schedule,
            B,
            D,
            t_start=t_start,
            delay_mode=delay_mode,
            delay_ms=delay_ms,
            straggler_rank=straggler_rank,
            seed=seed,
            record_events=record_events,
        )
        comm.Barrier()
        comm.gather(get_peak_rss_mb(), root=0)
        if record_events:
            comm.gather(local_events, root=0)
        return None

    # ---- Coordinator (rank 0) ----
    num_workers = nprocs - 1
    buf = np.empty((T + 1, B, D), dtype=np.float32)
    buf[0] = x0
    init_end = min(window_size, T)
    buf[1 : init_end + 1] = x0[None, :, :]

    drift = np.zeros((T, B, D), dtype=np.float32)
    x_eval = np.empty((T, B, D), dtype=np.float32)
    evaluated = np.zeros(T, dtype=np.bool_)

    inv_var_norm = (1.0 / (schedule.variance.astype(np.float64) * D)).astype(np.float64)
    scaled_tol = float(tol) ** 2

    def max_err_sq(a: np.ndarray, b: np.ndarray) -> float:
        diff = (a - b).astype(np.float64)
        return float(np.max(np.sum(diff * diff, axis=-1)))

    def is_close_to_buf(k: int, x_ref: np.ndarray) -> bool:
        if k == 0:
            return True
        return max_err_sq(buf[k], x_ref) * inv_var_norm[k - 1] <= scaled_tol

    def is_fresh(k: int) -> bool:
        return bool(evaluated[k]) and is_close_to_buf(k, x_eval[k])

    # Pre-allocated buffers per worker (index 0 .. num_workers-1 -> rank 1 .. P-1)
    send_hdrs = [np.empty(1, dtype=np.int32) for _ in range(num_workers)]
    send_bufs = [np.empty((B, D), dtype=np.float32) for _ in range(num_workers)]
    recv_bufs = [np.empty((B, D), dtype=np.float32) for _ in range(num_workers)]
    active_reqs: list[MPI.Request] = [MPI.REQUEST_NULL] * num_workers
    # worker_meta[i] = (k, x_sent_view, dispatch_time) or None
    worker_meta: list[tuple[int, np.ndarray, float] | None] = [None] * num_workers

    begin = 0
    end = init_end
    updates = 0
    nfe = 0
    strides: list[int] = []
    task_times: list[float] = []

    def has_fresh_inflight(k: int) -> bool:
        return any(
            meta is not None and meta[0] == k and is_close_to_buf(k, meta[1])
            for meta in worker_meta
        )

    def count_inflight(k: int) -> int:
        return sum(1 for meta in worker_meta if meta is not None and meta[0] == k)

    def pick_next_step() -> int | None:
        # 1. Earliest step in active window that is stale and has no fresh worker on it
        for k in range(begin, end):
            if not is_fresh(k) and not has_fresh_inflight(k):
                return k

        # 2. Hedged backup: only duplicate an in-flight step if it has been running
        #    noticeably longer than typical tasks (> 1.5x median), avoiding wasted NFE
        #    when all workers are equally fast.
        if enable_backup and len(task_times) >= num_workers:
            now = MPI.Wtime()
            hedge_after = 1.5 * float(np.median(task_times[-32:]))
            candidates: list[tuple[float, int]] = []
            for k in range(begin, end):
                if not is_fresh(k) and count_inflight(k) == 1:
                    oldest_t = min(
                        meta[2] for meta in worker_meta if meta is not None and meta[0] == k
                    )
                    if (now - oldest_t) >= hedge_after:
                        candidates.append((oldest_t, k))
            if candidates:
                candidates.sort()
                return candidates[0][1]

        return None

    def dispatch(w_idx: int, k: int) -> None:
        w_rank = w_idx + 1
        send_hdrs[w_idx][0] = k
        np.copyto(send_bufs[w_idx], buf[k])
        # Post non-blocking receive first, then send task
        active_reqs[w_idx] = comm.Irecv(recv_bufs[w_idx], source=w_rank, tag=TAG_RESULT)
        comm.Send(send_hdrs[w_idx], dest=w_rank, tag=TAG_HEADER)
        comm.Send(send_bufs[w_idx], dest=w_rank, tag=TAG_DATA)
        # Safe without .copy(): send_bufs[w_idx] is untouched until worker w_idx finishes
        worker_meta[w_idx] = (k, send_bufs[w_idx], MPI.Wtime())

    # Initial dispatch to fill idle workers
    for w_idx in range(num_workers):
        k = pick_next_step()
        if k is not None:
            dispatch(w_idx, k)

    while begin < T:
        w_idx = MPI.Request.Waitany(active_reqs)
        meta = worker_meta[w_idx]
        assert meta is not None
        k, x_sent, t_dispatched = meta
        task_times.append(MPI.Wtime() - t_dispatched)
        worker_meta[w_idx] = None
        active_reqs[w_idx] = MPI.REQUEST_NULL
        nfe += 1

        # Accept result if still inside active window and at least as fresh as stored drift
        if begin <= k < end:
            accept = not evaluated[k] or max_err_sq(buf[k], x_sent) <= max_err_sq(buf[k], x_eval[k])
            if accept:
                np.copyto(drift[k], recv_bufs[w_idx])
                np.copyto(x_eval[k], x_sent)
                evaluated[k] = True

            # Commit contiguous prefix of fresh steps starting at begin
            stride = 0
            while begin < end and is_fresh(begin):
                buf[begin + 1] = buf[begin] + drift[begin] + Z[begin]
                begin += 1
                stride += 1

            old_end = end
            end = min(begin + window_size, T)
            if end > old_end:
                buf[old_end + 1 : end + 1] = buf[old_end : old_end + 1]

            # Propagate updated states through remaining window using latest evaluated drifts
            for j in range(begin, end):
                buf[j + 1] = buf[j] + drift[j] + Z[j] if evaluated[j] else buf[j]

            updates += 1
            if stride > 0:
                strides.append(stride)

        if begin >= T:
            break

        # Dispatch tasks to all currently idle workers
        for idx in range(num_workers):
            if worker_meta[idx] is None:
                next_k = pick_next_step()
                if next_k is not None:
                    dispatch(idx, next_k)

    # Record wall-clock completion as soon as final samples buf[T] are ready
    wall_ms = (MPI.Wtime() - t_start) * 1e3

    # Gracefully drain any still-in-flight tasks before shutting down workers
    for w_idx in range(num_workers):
        if active_reqs[w_idx] != MPI.REQUEST_NULL:
            active_reqs[w_idx].Wait()
            active_reqs[w_idx] = MPI.REQUEST_NULL
            worker_meta[w_idx] = None

    stop_hdr = np.array([-1], dtype=np.int32)
    for w_idx in range(num_workers):
        comm.Send(stop_hdr, dest=w_idx + 1, tag=TAG_HEADER)

    comm.Barrier()

    rss_all = comm.gather(get_peak_rss_mb(), root=0)
    all_events_nested = comm.gather([], root=0) if record_events else None

    events = (
        sorted(
            (ev for sub in all_events_nested for ev in sub),
            key=lambda e: (e[2], e[0]),
        )
        if all_events_nested is not None
        else []
    )
    rss_worker = float(np.mean(rss_all[1:]))
    return SampleResult(
        samples=buf[T],
        wall_time_ms=wall_ms,
        passes=updates,
        nfe=nfe,
        rss_worker_mb=rss_worker,
        rss_total_mb=float(sum(rss_all)),
        strides=strides,
        events=events,
    )


def _worker_loop(
    comm: MPI.Comm,
    rank: int,
    model: Callable[[np.ndarray, int], np.ndarray],
    schedule: DDPMSchedule,
    B: int,
    D: int,
    *,
    t_start: float,
    delay_mode: str,
    delay_ms: float,
    straggler_rank: int,
    seed: int,
    record_events: bool,
) -> list[tuple[int, int, float, float]]:
    """Worker loop: receive (k, x_k), compute drift + optional delay, return delta_k."""
    hdr = np.empty(1, dtype=np.int32)
    x_buf = np.empty((B, D), dtype=np.float32)
    rng = np.random.default_rng(seed + 1000 + rank * 97)
    events: list[tuple[int, int, float, float]] = []

    while True:
        comm.Recv(hdr, source=0, tag=TAG_HEADER)
        k = int(hdr[0])
        if k < 0:
            break
        comm.Recv(x_buf, source=0, tag=TAG_DATA)

        ev0 = MPI.Wtime() - t_start if record_events else 0.0
        eps_pred = model(x_buf, int(schedule.t_schedule[k]))
        simulate_delay(
            rank, rng, mode=delay_mode, delay_ms=delay_ms, straggler_rank=straggler_rank
        )
        delta = np.ascontiguousarray(schedule.drift(x_buf, k, eps_pred), dtype=np.float32)
        if record_events:
            ev1 = MPI.Wtime() - t_start
            events.append((rank, k, ev0 * 1e3, ev1 * 1e3))

        comm.Send(delta, dest=0, tag=TAG_RESULT)

    return events
