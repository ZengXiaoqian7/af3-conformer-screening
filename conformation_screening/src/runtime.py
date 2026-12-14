"""Runtime thread limits, environment logging, and peak RSS monitoring."""
from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any


CS_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CS_ROOT.parent
DOWNLOADS_DIR = Path("/Users/zzzz/Downloads")


def configure_runtime_limits(blas_threads: int = 1, max_workers: int = 4) -> dict[str, int]:
    """Clamp BLAS/OpenMP threads to 1 and total concurrency to max_workers."""
    b_str = str(int(blas_threads))
    for env_key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_key] = b_str
    return {
        "blas_threads": int(blas_threads),
        "max_workers": int(max_workers),
        "max_total_concurrency": int(blas_threads) * int(max_workers),
    }


def current_peak_rss_mb() -> float:
    """Return peak resident set size (RSS) of current process in MiB."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def collect_environment_info() -> dict[str, Any]:
    """Collect reproducible software and hardware metadata."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    for pkg in ("numpy", "scipy", "pandas", "sklearn", "torch", "matplotlib"):
        try:
            mod = __import__(pkg)
            info[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except Exception:
            info[f"{pkg}_version"] = None
    return info


def append_run_log(script_name: str, command: str, elapsed_sec: float, peak_rss_mb: float, extra: dict[str, Any] | None = None) -> None:
    """Append a structured JSONL run record to results/logs/execution_log.jsonl."""
    log_dir = CS_ROOT / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": script_name,
        "command": command,
        "elapsed_seconds": round(float(elapsed_sec), 3),
        "peak_rss_mb": round(float(peak_rss_mb), 2),
        "extra": extra or {},
    }
    with (log_dir / "execution_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
