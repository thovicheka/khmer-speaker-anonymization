"""Engine: one long-lived worker process running the flagship system in its own venv.

- one job at a time (the worker is sequential); at most `max_waiting` requests wait, the rest get EngineBusy
- the first job of a worker gets `cold_timeout` (model loading), later jobs `job_timeout`
- a worker that times out or dies is stopped and restarted on the next request
- with respect_gpu_lock, no job starts while a research run holds .gpu.lock (TASKS.md §0 lock rule)
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Settings

WORKER = Path(__file__).resolve().with_name("worker.py")


class EngineError(RuntimeError):
    """The system failed on a job (details are logged, not shown to visitors)."""


class EngineBusy(EngineError):
    pass


class EngineTimeout(EngineError):
    pass


class EngineUnavailable(EngineError):
    pass


@dataclass(frozen=True)
class SystemSpec:
    id: str
    name: str
    entrypoint: str
    python: Path
    run_params: dict
    license: str
    rtf: float | None
    root: Path


def resolve_system(s: Settings) -> SystemSpec:
    card_path = s.root / "results" / s.system_id / "system.json"
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else {}
    entry = s.entrypoint or card.get("entrypoint")
    if not entry:
        raise EngineUnavailable(f"no entrypoint for {s.system_id}")
    file_part = entry.partition(":")[0]
    if not (s.root / file_part).is_file():
        raise EngineUnavailable(f"code not found: {file_part}")
    params = card.get("params") if isinstance(card.get("params"), dict) else {}
    run_params = s.run_params if s.run_params is not None else (params.get("run_params") or {})
    if s.python:
        python = Path(s.python)
    else:
        cands = [s.root / ".venvs" / s.system_id / "bin" / "python",
                 s.root / ".venvs" / Path(file_part).parent.name / "bin" / "python"]
        python = next((c for c in cands if c.exists()), None)
        if python is None:
            raise EngineUnavailable(f"no venv for {s.system_id}")
    rtf = card.get("rtf")
    return SystemSpec(s.system_id, card.get("name", s.system_id), entry, python, dict(run_params),
                      str(card.get("license", "")), float(rtf) if isinstance(rtf, (int, float)) else None, s.root)


class _Worker:
    def __init__(self, spec: SystemSpec, log: Path | None, start_timeout: float):
        self._log = open(log, "a") if log else subprocess.DEVNULL
        self.proc = subprocess.Popen(
            [str(spec.python), str(WORKER), "--root", str(spec.root), "--entrypoint", spec.entrypoint],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True, bufsize=1,
            cwd=spec.root, env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore"))
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.jobs = 0
        self.next_id = 0
        msg = self._get(start_timeout)
        if not isinstance(msg, dict) or not msg.get("ready"):
            self.stop()
            err = msg.get("error") if isinstance(msg, dict) else msg
            raise EngineUnavailable(f"worker failed to start: {err}")

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.q.put(json.loads(line))
            except ValueError:
                pass
        self.q.put(None)  # process ended

    def _get(self, timeout: float):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return "timeout"

    @property
    def alive(self) -> bool:
        return self.proc.poll() is None

    def run(self, job: dict, timeout: float) -> dict:
        self.next_id += 1
        job = dict(job, id=self.next_id)
        try:
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise EngineError("worker exited") from None
        deadline = time.time() + timeout
        while True:
            msg = self._get(max(deadline - time.time(), 0.01))
            if msg == "timeout":
                raise EngineTimeout(f"no answer within {timeout:.0f} s")
            if msg is None:
                raise EngineError("worker exited during a job")
            if isinstance(msg, dict) and msg.get("id") == job["id"]:
                self.jobs += 1
                if not msg.get("ok"):
                    raise EngineError(msg.get("error") or "unknown error")
                return msg

    def stop(self):
        if self.alive:
            self.proc.kill()
            self.proc.wait(timeout=10)
        if self._log is not subprocess.DEVNULL:
            self._log.close()


class Engine:
    def __init__(self, settings: Settings, spec: SystemSpec | None = None):
        self.s = settings
        self.spec = spec or resolve_system(settings)
        self._job_lock = threading.Lock()
        self._count_lock = threading.Lock()
        self._waiting = 0
        self._worker: _Worker | None = None
        self.jobs_done = 0

    @property
    def gpu_lock(self) -> Path:
        return self.s.gpu_lock or self.s.root / ".gpu.lock"

    def ready(self) -> bool:
        return self._worker is not None and self._worker.alive and self._worker.jobs > 0

    def _ensure(self):
        if self._worker is None or not self._worker.alive:
            if self._worker is not None:
                self._worker.stop()
            # start-up = imports only (models load on the first job), so allow at least 60 s
            self._worker = _Worker(self.spec, self.s.worker_log, start_timeout=max(self.s.cold_timeout, 60))

    def warm(self, sample_wav: Path):
        """Start the worker and run one job, so the models are loaded before the first visitor."""
        self.anonymize(sample_wav, sample_wav.with_name("warmup_out.wav"))

    def anonymize(self, in_path: Path, out_path: Path) -> float:
        """Run the system on in_path -> out_path. Returns the system's processing seconds."""
        if self.s.respect_gpu_lock and self.gpu_lock.exists():
            raise EngineBusy("a research job is using the machine")
        with self._count_lock:
            if self._waiting >= self.s.max_waiting:
                raise EngineBusy("too many requests waiting")
            self._waiting += 1
        try:
            with self._job_lock:
                self._ensure()
                cold = self._worker.jobs == 0
                try:
                    msg = self._worker.run({"in": str(in_path), "out": str(out_path),
                                            "run_params": self.spec.run_params},
                                           self.s.cold_timeout if cold else self.s.job_timeout)
                except (EngineTimeout, EngineError) as e:
                    if isinstance(e, EngineTimeout) or not self._worker.alive:
                        self._worker.stop()
                        self._worker = None
                    raise
                self.jobs_done += 1
                return float(msg.get("seconds", 0.0))
        finally:
            with self._count_lock:
                self._waiting -= 1

    def close(self):
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
