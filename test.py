"""Quick correctness test suite for Sequential, Sync MPI, and Async MPI ParaDiGMS.

Run:
    python test.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

PYTHON = sys.executable
MPIEXEC = shutil.which("mpiexec") or str(Path(PYTHON).parent / "mpiexec")
ENV = os.environ.copy()
ENV.update(
    VECLIB_MAXIMUM_THREADS="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)


def _run(mode: str, nprocs: int, *, B: int = 128, W: int = 4, tol: float = 0.0) -> tuple[dict, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmp:
        out_samples = Path(tmp) / "samples.npy"
        cmd = [
            MPIEXEC, "-n", str(nprocs), PYTHON, "run_mpi.py",
            "--mode", mode,
            "--batch-size", str(B),
            "--W", str(W),
            "--tol", str(tol),
            "--save-samples", str(out_samples),
        ]
        out = subprocess.check_output(cmd, env=ENV, text=True).strip()
        return json.loads(out), np.load(out_samples)


def main() -> None:
    _, ref = _run("seq", 1, B=128, W=4, tol=0.0)

    # Exactness at tol=0.0 for arbitrary P (P=1, P<W, P not dividing W, P>W)
    for mode in ("sync", "async"):
        for p in (1, 2, 3, 5, 7):
            metrics, samples = _run(mode, p, B=128, W=4, tol=0.0)
            diff = float(np.max(np.abs(samples - ref)))
            assert diff < 1e-4, f"{mode} P={p} failed: max_abs_diff={diff}"
            print(f"[OK] {mode:5s} P={p} (W=4, tol=0.0) | max_abs_diff={diff:.2e} | NFE={metrics['nfe']}")

    # Approximate accuracy check at tol=0.1
    for mode in ("sync", "async"):
        metrics, samples = _run(mode, 4, B=256, W=8, tol=0.1)
        _, ref2 = _run("seq", 1, B=256, W=8, tol=0.1)
        rmse = float(np.sqrt(np.mean((samples - ref2) ** 2)))
        assert rmse < 0.01, f"{mode} tol=0.1 RMSE too high: {rmse}"
        print(f"[OK] {mode:5s} P=4 (W=8, tol=0.1) | RMSE={rmse:.5f} | NFE={metrics['nfe']}")

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
