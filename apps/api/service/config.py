"""Service settings, read once from environment variables (PROD_*).

Defaults are safe for running on the research Mac next to the agents: the flagship front-runner,
small limits, and the shared .gpu.lock respected (no visitor job starts while a research run holds it).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]   # apps/api/service/config.py -> repo root


def _env(name: str, default: str) -> str:
    return os.environ.get(f"PROD_{name}", default)


@dataclass(frozen=True)
class Settings:
    root: Path = REPO                       # repo root: systems/, results/, shared/, .venvs/
    system_id: str = "b_km_knnvc_kmpool"    # flagship front-runner (B1); final choice after E1
    entrypoint: str | None = None           # override results/<id>/system.json "entrypoint"
    python: str | None = None               # override the system venv's python
    run_params: dict | None = None          # override system.json params.run_params
    max_seconds: float = 30.0               # longest accepted recording
    min_seconds: float = 0.5                # shortest after silence trim
    max_bytes: int = 10 * 1024 * 1024
    job_timeout: float = 120.0              # warm job
    cold_timeout: float = 600.0             # first job of a worker (model loading)
    max_waiting: int = 4                    # requests allowed to wait for the worker
    rate_per_min: int = 10                  # per client IP
    tmp_dir: Path = field(default_factory=lambda: REPO / "apps" / "api" / "tmp")
    respect_gpu_lock: bool = True
    gpu_lock: Path | None = None            # None = <root>/.gpu.lock
    warmup: bool = False                   # load the models at start-up
    worker_log: Path | None = None          # system stdout/stderr; None = discarded (privacy)

    @classmethod
    def from_env(cls) -> "Settings":
        root = Path(_env("ROOT", str(REPO))).resolve()
        rp = _env("RUN_PARAMS", "")
        log = _env("WORKER_LOG", "")
        return cls(
            root=root,
            system_id=_env("SYSTEM_ID", cls.system_id),
            entrypoint=_env("ENTRYPOINT", "") or None,
            python=_env("PYTHON", "") or None,
            run_params=json.loads(rp) if rp else None,
            max_seconds=float(_env("MAX_SECONDS", str(cls.max_seconds))),
            min_seconds=float(_env("MIN_SECONDS", str(cls.min_seconds))),
            max_bytes=int(_env("MAX_BYTES", str(cls.max_bytes))),
            job_timeout=float(_env("JOB_TIMEOUT", str(cls.job_timeout))),
            cold_timeout=float(_env("COLD_TIMEOUT", str(cls.cold_timeout))),
            max_waiting=int(_env("MAX_WAITING", str(cls.max_waiting))),
            rate_per_min=int(_env("RATE_PER_MIN", str(cls.rate_per_min))),
            tmp_dir=Path(_env("TMP_DIR", str(root / "apps" / "api" / "tmp"))),
            respect_gpu_lock=_env("RESPECT_GPU_LOCK", "1") == "1",
            warmup=_env("WARMUP", "0") == "1",
            worker_log=Path(log) if log else None,
        )
