"""HTTP API + web page for the Khmer voice anonymization service.

Run (repo root):
    .venvs/production/bin/uvicorn production_ready.service.app:app --host 127.0.0.1 --port 8000

Privacy rules: audio lives only in a per-request temp dir that is deleted before the response is sent;
logs hold request id, status and timings, never audio, file names, transcripts or system output.
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response

from .config import Settings

VERSION = "0.1.0"
STATIC = Path(__file__).resolve().with_name("static")
log = logging.getLogger("khmer_anon")


class RateLimiter:
    """Sliding one-minute window per client key."""

    def __init__(self, per_min: int):
        self.per_min = per_min
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.per_min <= 0:
            return True
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_min:
                return False
            q.append(now)
            return True


def _error(status: int, message: str, rid: str) -> JSONResponse:
    return JSONResponse({"error": message, "request_id": rid}, status_code=status,
                        headers={"X-Request-ID": rid, "Cache-Control": "no-store"})


def create_app(settings: Settings | None = None, engine=None) -> FastAPI:
    s = settings or Settings.from_env()
    if str(s.root) not in sys.path:
        sys.path.insert(0, str(s.root))          # for shared.io
    from . import audio                          # noqa: E402  (needs shared/ on the path)
    from .engine import Engine, EngineBusy, EngineError, EngineTimeout, EngineUnavailable

    state: dict = {"engine": engine, "startup_error": None}
    limiter = RateLimiter(s.rate_per_min)
    s.tmp_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    def get_engine():
        if state["engine"] is None:
            try:
                state["engine"] = Engine(s)
            except EngineUnavailable as e:
                state["startup_error"] = str(e)
                raise
        return state["engine"]

    def _startup():
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        try:
            eng = get_engine()
        except EngineUnavailable as e:
            log.error("engine unavailable: %s", e)
            return
        if s.warmup:
            def warm():
                tmp = Path(tempfile.mkdtemp(dir=s.tmp_dir))
                try:
                    import numpy as np
                    t = np.arange(16000 * 2) / 16000
                    wav = 0.1 * np.sin(2 * np.pi * 150 * t) * (1 + np.sin(2 * np.pi * 3 * t))
                    (tmp / "in.wav").write_bytes(audio.encode_wav(wav))
                    eng.warm(tmp / "in.wav")
                    log.info("warm-up done")
                except Exception as e:  # warm-up failure must not stop the service
                    log.warning("warm-up failed: %s", type(e).__name__)
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
            threading.Thread(target=warm, daemon=True).start()

    @asynccontextmanager
    async def lifespan(_app):
        _startup()
        yield
        if state["engine"] is not None:
            state["engine"].close()

    app = FastAPI(title="Khmer Voice Anonymization", version=VERSION, docs_url="/docs", redoc_url=None,
                  lifespan=lifespan)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "version": VERSION}

    @app.get("/readyz")
    def readyz():
        eng = state["engine"]
        if eng is None:
            return JSONResponse({"ready": False, "reason": state["startup_error"] or "not started"}, 503)
        if s.respect_gpu_lock and eng.gpu_lock.exists():
            return JSONResponse({"ready": False, "reason": "research job running"}, 503)
        return {"ready": True, "models_loaded": eng.ready()}

    @app.get("/v1/info")
    def info():
        eng = state["engine"]
        spec = eng.spec if eng is not None else None
        return {
            "version": VERSION,
            "system": {"id": spec.id, "name": spec.name, "license": spec.license, "rtf_cpu": spec.rtf}
            if spec else None,
            "limits": {"max_seconds": s.max_seconds, "min_seconds": s.min_seconds,
                       "max_bytes": s.max_bytes, "requests_per_minute": s.rate_per_min},
            "formats": ["wav", "flac", "ogg"],
            "output": "WAV, 16 kHz, 16-bit, mono",
            "privacy": "Audio is processed in memory/temporary files and deleted immediately; nothing is stored.",
        }

    @app.post("/v1/anonymize")
    async def anonymize(request: Request, audio_file: UploadFile = File(..., alias="audio"),
                        consent: bool = Form(False)):
        rid = uuid.uuid4().hex[:12]
        t0 = time.time()
        client = request.client.host if request.client else "unknown"
        if not consent:
            return _error(422, "consent is required: confirm you have the right to process this recording", rid)
        if not limiter.allow(client):
            return _error(429, "too many requests, wait a minute", rid)
        data = await audio_file.read(s.max_bytes + 1)
        if len(data) > s.max_bytes:
            return _error(413, f"file larger than {s.max_bytes // (1024 * 1024)} MB", rid)
        try:
            wav = audio.decode(data, s.max_seconds, s.min_seconds)
        except audio.AudioError as e:
            log.info("rid=%s status=%d reason=bad_audio", rid, e.status)
            return _error(e.status, str(e), rid)
        del data
        try:
            eng = get_engine()
        except EngineUnavailable:
            return _error(503, "service not ready", rid)

        tmp = Path(tempfile.mkdtemp(dir=s.tmp_dir))
        try:
            inp, out = tmp / "in.wav", tmp / "out.wav"
            inp.write_bytes(audio.encode_wav(wav))
            try:
                proc_s = await run_in_threadpool(eng.anonymize, inp, out)
            except EngineBusy:
                log.info("rid=%s status=503 reason=busy", rid)
                return _error(503, "busy, try again shortly", rid)
            except EngineTimeout:
                log.warning("rid=%s status=504 reason=timeout", rid)
                return _error(504, "processing took too long", rid)
            except EngineError as e:
                log.error("rid=%s status=500 reason=%s", rid, type(e).__name__)
                return _error(500, "anonymization failed", rid)
            body = audio.read_output(out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        total = time.time() - t0
        log.info("rid=%s status=200 audio_s=%.2f proc_s=%.2f total_s=%.2f", rid, len(wav) / 16000, proc_s, total)
        return Response(body, media_type="audio/wav", headers={
            "X-Request-ID": rid, "X-System": eng.spec.id, "X-Processing-Seconds": f"{proc_s:.2f}",
            "Cache-Control": "no-store", "Content-Disposition": 'attachment; filename="anonymized.wav"'})

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    return app


app = create_app()   # the engine itself starts on the startup event, not at import
