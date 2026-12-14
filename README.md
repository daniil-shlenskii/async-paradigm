# Async ParaDiGMS over MPI (Pure NumPy)

Pure-NumPy + `mpi4py` implementation of **Step/Window-Level Asynchronous ParaDiGMS** (*Parallel Sampling of Diffusion Models* via sliding-window Picard iteration) on CPU, comparing:

1. **Sequential DDPM** — exact $T$-step baseline (`core/sequential.py`).
2. **Sync ParaDiGMS (MPI)** — sliding window of width $W$ parallelized across all $P$ MPI ranks with a barrier (`Allgatherv`) on every Picard iteration (`core/sync_mpi.py`).
3. **Async ParaDiGMS (MPI)** — asynchronous Coordinator (`rank 0`) + Workers (`ranks 1..P-1`) over non-blocking `Irecv`/`Waitany` with no window-level barrier, incremental Picard buffer updates, and hedged backup dispatch (`> 1.5 × median`) for straggler resilience (`core/async_mpi.py`).

## Project Structure

```text
async-paradigm/
├── core/
│   ├── __init__.py
│   ├── dynamics.py         # 2D toys (Swiss Roll, 8 Gaussians), DDPM schedule, deterministic (x0, Z)
│   ├── model.py            # Pure-NumPy DiffusionMLP (forward, backward + Adam, save/load .npz)
│   ├── sequential.py       # Exact T-step sequential oracle + delay simulator + RSS helper
│   ├── sync_mpi.py         # Synchronous MPI ParaDiGMS (arbitrary P >= 1, including P > W)
│   └── async_mpi.py        # Asynchronous MPI ParaDiGMS (Coordinator + Workers, Irecv/Waitany)
├── weights/
│   └── swiss_roll_mlp.npz  # Pretrained 2D Swiss Roll diffusion MLP (141K params, T=100)
├── assets/                 # Key benchmark plots exported from benchmarks.ipynb
├── train.py                # Pure-NumPy training script -> weights/swiss_roll_mlp.npz
├── run_mpi.py              # CLI entrypoint for mpiexec (seq / sync / async + delay injection)
├── test.py                 # Standalone correctness checks (tol=0 exactness for arbitrary P)
├── benchmarks.ipynb        # Verification (tol=0), Swiss Roll plots, scaling, throughput, Gantt, RSS
└── requirements.txt
```

## Quickstart

Install Python dependencies (requires an MPI runtime such as MPICH or OpenMPI providing `mpiexec`):

```bash
pip install -r requirements.txt
```

> **Note on CPU BLAS threading:** when running multiple MPI processes on one node, disable BLAS multithreading per rank (`VECLIB_MAXIMUM_THREADS=1` on macOS Accelerate, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) to prevent thread oversubscription.

### 1. Train the pure-NumPy 2D diffusion MLP (optional — weights are already included)

```bash
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python train.py --steps 6000 --out weights/swiss_roll_mlp.npz
```

### 2. Run solvers via MPI

```bash
# Sequential oracle
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mpiexec -n 1 python run_mpi.py --mode seq --batch-size 2048 --W 8 --tol 0.1

# Sync ParaDiGMS (P = 5)
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mpiexec -n 5 python run_mpi.py --mode sync --batch-size 2048 --W 8 --tol 0.1

# Async ParaDiGMS (P = 5) under a +25 ms straggler on rank 1
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mpiexec -n 5 python run_mpi.py --mode async --batch-size 2048 --W 8 --tol 0.1 \
    --delay-mode straggler --delay-ms 25
```

### 3. Verify correctness & reproduce benchmarks

```bash
python test.py
```

Or open and run [benchmarks.ipynb](benchmarks.ipynb) for all plots and ablations.

## Summary of Results (Apple Silicon 10-Core CPU, `T = 100`)

| Experiment | Sequential | Sync MPI | Async MPI | Key Takeaway |
|---|---:|---:|---:|---|
| Exactness (`tol=0.0`, `P=1,2,3,5,7`, `W=4`) | ref | `0.00e+00` | `0.00e+00` | Bit-exact parity for arbitrary $P$ (including $P > W$) |
| Pure CPU compute (`B=512, W=8, tol=0.2`) | `1.00×` | up to `1.32×` | up to **`1.40×`** | Async beats Sync even with zero artificial delay |
| Straggler (`+25 ms` on rank 1, `B=2048, P=5`) | `349 ms` (no delay) | `2144 ms` (`~955 s/s`) | **`319 ms` (`~6420 s/s`)** | **6.7× faster** than Sync (up to **7.7×** at `P=3`), beats un-delayed Sequential |
| Straggler ablation (`P=5, +25 ms`) | — | `2135 ms` (NFE 254) | `1048 ms` no-backup → **`337 ms`** hedged (NFE **228**) | Barrier removal gives **2.0×**, hedged backup brings it to **6.3×** with fewer NFE |
| Random Jitter (`Exp mean=10 ms`, `B=2048`) | — | `1910 → 1170 ms` | **`1180 → 740 ms`** | Consistent **~1.6×** speedup over Sync across $P=3..9$ (`~2760 s/s` at `P=9`) |
| Memory per worker (Peak RSS, `P=1..9`) | `48 MB` | `48–55.5 MB` | **`47–51.7 MB`** | Lightweight pure-NumPy ranks; Async workers avoid storing full `(T+1, B, D)` buffer |

### Generation Speed & Scaling (`P = 1..9`)

![Generation Speed, Speedup, and Wall-Clock Time](assets/scaling_and_speed.png)

### Worker Gantt Timeline under Straggler (`P = 5`, `+25 ms` on `rank 1`)

![Sync vs Async MPI Worker Gantt Timeline](assets/gantt_straggler.png)
