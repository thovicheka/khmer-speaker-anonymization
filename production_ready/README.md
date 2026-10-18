# production_ready/ — Khmer voice anonymization service

Owner: main tab (LEAD). Started 2026-10-08. Separate from the research website (`website/`, AGENT-W):
a standalone, privacy-first API + one web page that serves ONE flagship anonymization system.

## Status (2026-10-08)
| Part | File | Status |
|---|---|---|
| Worker: runs a system in its own venv (std-lib only, same protocol as `website/lab_worker.py`) | `service/worker.py` | ✅ |
| Settings from `PROD_*` env vars | `service/config.py` | ✅ |
| Audio checks + preprocessing via `shared/io.py` (16 kHz mono, trim, −25 dBFS: same as evaluation) | `service/audio.py` | ✅ |
| Engine: one long-lived worker, job lock, queue limit, cold/warm timeouts, restart after timeout/crash, `.gpu.lock` respected | `service/engine.py` | ✅ |
| API (FastAPI) | `service/app.py` | ✅ |
| Web page: record (WebAudio → WAV) or upload, consent checkbox, play + download | `service/static/index.html` | ✅ (not yet tried in a browser) |
| Tests with a fake system (no models) | `tests/test_service.py` | ✅ 14 pass |
| Real-system smoke test, B1 `b_km_knnvc_kmpool`, 3.4 s clip, CPU | — | ✅ cold 7.5 s, warm **0.5 s**, temp dir empty after |
| Docker image / hosting | — | ⬜ after the flagship is chosen + advisor OK for public use |
| Flagship choice | — | ⬜ after E1 (rule below) |

## Run
```bash
# once
python3 -m venv .venvs/production && .venvs/production/bin/pip install -r production_ready/requirements.txt
# tests (no models needed)
.venvs/production/bin/python -m pytest production_ready/tests -q
# serve locally (repo root); the system's own venv must exist (.venvs/<system>)
.venvs/production/bin/uvicorn production_ready.service.app:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000   (API docs: /docs)
```
While a research run holds `.gpu.lock`, requests get 503 "busy". `PROD_RESPECT_GPU_LOCK=0` overrides it (only for a demo when you know what is running).

## Settings (`PROD_*`)
`SYSTEM_ID` (default `b_km_knnvc_kmpool`), `ENTRYPOINT`, `PYTHON`, `RUN_PARAMS` (JSON), `MAX_SECONDS` (30), `MIN_SECONDS` (0.5), `MAX_BYTES` (10 MB), `JOB_TIMEOUT` (120 s), `COLD_TIMEOUT` (600 s), `MAX_WAITING` (4), `RATE_PER_MIN` (10 per IP), `TMP_DIR`, `RESPECT_GPU_LOCK` (1), `WARMUP` (0; 1 = load models at start-up), `WORKER_LOG` (empty = system output discarded).

## API
- `GET /healthz` liveness · `GET /readyz` 503 until usable · `GET /v1/info` system, limits, licence, privacy note
- `POST /v1/anonymize` — multipart `audio` (WAV/FLAC/OGG) + `consent=true` → `audio/wav` 16 kHz 16-bit mono.
  Headers: `X-Request-ID`, `X-System`, `X-Processing-Seconds`, `Cache-Control: no-store`.
  Errors (JSON `{"error", "request_id"}`): 400 bad/silent/too short, 413 too large/long, 422 no consent, 429 rate limit, 500 system failed (generic message), 503 busy/not ready, 504 timeout.

## Privacy design
- Audio only in a per-request temp dir, deleted before the response is sent; output returned from memory.
- Logs: request id, status, audio length, timings. Never file names, audio, transcripts, error details from the system, or the system's stdout/stderr (discarded unless `WORKER_LOG` is set for debugging).
- Consent checkbox required; impersonation warning; CC-BY-SA attribution for the DDD target voices.
- Public hosting only after the advisor's / ethics OK (`research/02` EL-1…EL-6).

## Flagship system
Selection rule (TASKS §6, LEAD 2026-10-08, fixed before E1 results): **lowest CER among systems with semi-informed EER ≥ 30 % on eval_v2; if none reaches 30 %, the highest semi-informed EER.** B2 has no semi-informed score, so it can only be offered as a "maximum privacy" option. Switching systems = `PROD_SYSTEM_ID=<id>`, nothing else.

## Next
1. Pick the flagship after E1; set it as the default.
2. Try the page in a browser (mic, upload, Khmer clip) and on a phone.
3. Robustness checks: noise, phone mic, 25–30 s clips, very quiet input.
4. Dockerfile for the chosen system (its venv + weights + target pool) and a GPU host, after advisor OK.
