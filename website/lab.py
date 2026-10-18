"""Full-lab mode (W8): run EVERY local system live, each in its own venv, on the user's Mac.

A system is offered when results/<id>/system.json has an `entrypoint` and a venv exists at
.venvs/<id>/ or .venvs/<entrypoint folder>/ (variants such as b_km_knnvc_kmpool_samegender share the
code and venv of b_km_knnvc_kmpool). Its call arguments come from system.json `params.run_params`.

Rules (TASKS.md W4/W8 and §0.5):
  - one job at a time, across all systems (JOB_LOCK); Gradio queues the rest
  - a worker process per (venv, entrypoint) stays alive, so models load once; idle workers stop after
    LAB_IDLE_S and at most LAB_MAX_WORKERS stay loaded (least recently used is stopped first)
  - timeout per job (LAB_JOB_TIMEOUT, longer for the first job of a worker, which loads the models)
  - if .gpu.lock exists (another agent's long job), no job starts: the visitor sees "busy, try again shortly".
    LAB_IGNORE_GPU_LOCK=1 overrides this (for a meeting, when you know what is running)
  - the systems' own output is discarded (it could contain a visitor's transcript) unless LAB_DEBUG=1
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import live
import loader

REPO = loader.REPO_DIR
WORKER = Path(__file__).resolve().with_name("lab_worker.py")
JOB_TIMEOUT = float(os.environ.get("LAB_JOB_TIMEOUT", 180))
COLD_TIMEOUT = float(os.environ.get("LAB_COLD_TIMEOUT", 600))
IDLE_S = float(os.environ.get("LAB_IDLE_S", 1800))
MAX_WORKERS = int(os.environ.get("LAB_MAX_WORKERS", 4))
IGNORE_LOCK = os.environ.get("LAB_IGNORE_GPU_LOCK") == "1"
DEBUG = os.environ.get("LAB_DEBUG") == "1"
# Guess for a worker's first job (imports + model loading), replaced by the measured time afterwards.
COLD_GUESS_S = {"signal-processing": 3.0}
COLD_GUESS_DEFAULT_S = 30.0


class LabBusy(RuntimeError):
    pass


@dataclass
class LabSystem:
    system: loader.System
    entry: str
    python: Path | None
    run_params: dict = field(default_factory=dict)
    reason: str = ""
    root: Path = REPO

    @property
    def ok(self) -> bool:
        return self.python is not None and not self.reason

    @property
    def key(self) -> tuple[str, str]:
        return str(self.python), self.entry.partition(":")[0] + ":" + (self.entry.partition(":")[2] or "anonymize")

    @property
    def rtf(self):
        return loader._num(self.system.card.get("rtf"))


def discover(data: loader.Data, root: Path = REPO) -> list[LabSystem]:
    out = []
    for s in data.systems:
        ep = s.card.get("entrypoint")
        if s.track == "REF" or not ep:
            continue
        file_part = str(ep).partition(":")[0]
        params = s.card.get("params") if isinstance(s.card.get("params"), dict) else {}
        run_params = params.get("run_params") or s.card.get("run_params") or {}
        venvs = [root / ".venvs" / s.id, root / ".venvs" / Path(file_part).parent.name]
        python = next((v / "bin" / "python" for v in venvs if (v / "bin" / "python").exists()), None)
        reason = ""
        if not (root / file_part).is_file():
            reason = f"code not found ({file_part})"
        elif python is None:
            reason = f"no venv on this computer (.venvs/{s.id} or .venvs/{Path(file_part).parent.name})"
        elif not isinstance(run_params, dict):
            reason = "params.run_params in system.json is not an object"
        out.append(LabSystem(s, str(ep), python, run_params if isinstance(run_params, dict) else {}, reason, root))
    return out


class Worker:
    """One long-lived lab_worker.py process."""

    def __init__(self, ls: LabSystem):
        self.key = ls.key
        live.TMP.mkdir(parents=True, exist_ok=True)
        log = open(live.TMP / f"lab_{ls.system.id}.log", "w") if DEBUG else subprocess.DEVNULL
        self.proc = subprocess.Popen(
            [str(ls.python), str(WORKER), "--root", str(ls.root), "--entrypoint", ls.entry],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, cwd=ls.root,
            env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore"))
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.jobs = 0
        self.last_used = time.time()
        self.first_job_s = None
        self.next_id = 0
        msg = self._get(120)
        if not msg or not msg.get("ready"):
            self.stop()
            raise RuntimeError((msg or {}).get("error") or "worker exited during start-up")

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.q.put(json.loads(line))
            except ValueError:
                pass
        self.q.put(None)  # EOF: the process ended

    def _get(self, timeout):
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
        self.proc.stdin.write(json.dumps(job) + "\n")
        self.proc.stdin.flush()
        t = time.time()
        msg = self._get(timeout)
        self.last_used = time.time()
        if msg == "timeout":
            self.stop()
            raise TimeoutError(f"no result after {timeout:.0f} s, the job was stopped")
        if msg is None:
            raise RuntimeError("the system's process crashed (out of memory?)")
        if self.jobs == 0:
            self.first_job_s = time.time() - t
        self.jobs += 1
        return msg

    def stop(self):
        if self.alive:
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


class Lab:
    def __init__(self, data: loader.Data, root: Path = REPO):
        self.systems = discover(data, root)
        self.gpu_lock = root / ".gpu.lock"
        self.workers: dict[tuple, Worker] = {}
        self.cold_s: dict[tuple, float] = {}       # measured first-job time per worker key
        self.job_lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._reaper, daemon=True).start()
        atexit.register(self.shutdown)

    # ---------------------------------------------------------------- status
    def by_id(self, system_id: str):
        return next((ls for ls in self.systems if ls.system.id == system_id), None)

    @property
    def available(self) -> list[LabSystem]:
        return [ls for ls in self.systems if ls.ok]

    def busy_reason(self) -> str:
        if IGNORE_LOCK or not self.gpu_lock.exists():
            return ""
        try:
            return self.gpu_lock.read_text(encoding="utf-8").strip() or "another job"
        except OSError:
            return "another job"

    def is_warm(self, ls: LabSystem) -> bool:
        w = self.workers.get(ls.key)
        return bool(w and w.alive and w.jobs)

    def estimate(self, ls: LabSystem, seconds: float) -> float:
        """Rough seconds for one job: rtf × length, plus model loading if the worker is cold."""
        est = (ls.rtf or 0.5) * seconds + 1.0
        if not self.is_warm(ls):
            est += self.cold_s.get(ls.key, COLD_GUESS_S.get(ls.system.card.get("family"), COLD_GUESS_DEFAULT_S))
        return est

    # ---------------------------------------------------------------- workers
    def _worker(self, ls: LabSystem) -> Worker:
        w = self.workers.get(ls.key)
        if w and w.alive:
            return w
        live_workers = sorted((x for x in self.workers.values() if x.alive), key=lambda x: x.last_used)
        while len(live_workers) >= MAX_WORKERS:   # free memory: stop the least recently used
            old = live_workers.pop(0)
            old.stop()
            self.workers.pop(old.key, None)
        w = self.workers[ls.key] = Worker(ls)
        return w

    def _reaper(self):
        while not self._stop.wait(60):
            for key, w in list(self.workers.items()):
                if w.alive and time.time() - w.last_used > IDLE_S and not self.job_lock.locked():
                    w.stop()
                    self.workers.pop(key, None)

    def shutdown(self):
        self._stop.set()
        for w in self.workers.values():
            w.stop()
        self.workers.clear()

    # ---------------------------------------------------------------- jobs
    def run(self, ls: LabSystem, clean_in: Path, gender: str | None = None) -> dict:
        """Anonymize a prepared 16 kHz mono wav with one system. Raises LabBusy / RuntimeError / TimeoutError."""
        if not ls.ok:
            raise RuntimeError(f"{ls.system.name} is not available on this computer: {ls.reason}")
        with self.job_lock:
            if why := self.busy_reason():
                raise LabBusy(why)
            w = self._worker(ls)
            cold = w.jobs == 0
            out = live._tmp_wav(f"lab_{ls.system.id}")
            t = time.time()
            msg = w.run({"in": str(clean_in), "out": str(out), "run_params": ls.run_params, "gender": gender},
                        COLD_TIMEOUT if cold else JOB_TIMEOUT)
            if cold:
                self.cold_s[ls.key] = time.time() - t
            if not msg.get("ok"):
                raise RuntimeError(msg.get("error") or "unknown error")
            return {"output": out, "params": msg.get("result") or {}, "runtime": time.time() - t, "cold": cold}

    def prewarm(self, systems: list[LabSystem] | None = None):
        """Load models in the background (one system at a time), so the first visitor doesn't wait."""
        def _work():
            import soundfile as sf
            live._cleanup_tmp()
            t = np.arange(int(2 * live.SR)) / live.SR
            tone = (0.3 * np.sin(2 * np.pi * 140 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
            tone += 0.01 * np.random.default_rng(0).standard_normal(len(t)).astype(np.float32)
            src = live._tmp_wav("warm")
            sf.write(str(src), tone, live.SR, subtype="PCM_16")
            seen = set()
            for ls in systems or self.available:
                if ls.key in seen or len(seen) >= MAX_WORKERS:
                    continue
                seen.add(ls.key)
                try:
                    r = self.run(ls, src)
                    print(f"[lab] warm: {ls.system.id} ({r['runtime']:.1f} s)", flush=True)
                except LabBusy as e:
                    print(f"[lab] warm-up paused, .gpu.lock held: {e}", flush=True)
                    return
                except Exception as e:  # warm-up failures are not fatal; the visitor sees the real error
                    print(f"[lab] warm-up failed for {ls.system.id}: {e}", flush=True)
            print("[lab] warm-up done", flush=True)
        threading.Thread(target=_work, daemon=True).start()
