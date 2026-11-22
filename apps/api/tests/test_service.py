"""Service tests with a fake system (no models, no research venvs, no real .gpu.lock).

    .venvs/production/bin/python -m pytest apps/api/tests -q
"""

import io
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]   # apps/api/tests/test_service.py -> repo root
sys.path.insert(0, str(REPO))

from apps.api.service.app import create_app  # noqa: E402
from apps.api.service.config import Settings  # noqa: E402

FAKE = "apps/api/tests/fake_system/anonymize.py:anonymize"


def speech_like(seconds=2.0, sr=16000):
    t = np.arange(int(seconds * sr)) / sr
    return (0.2 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def wav_bytes(x, sr=16000, fmt="WAV"):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format=fmt)
    return buf.getvalue()


def make_client(tmp_path, **over):
    kw = dict(root=REPO, system_id="fake", entrypoint=FAKE, python=sys.executable, run_params={},
              tmp_dir=tmp_path / "tmp", gpu_lock=tmp_path / ".gpu.lock", rate_per_min=100,
              job_timeout=5, cold_timeout=20)
    kw.update(over)
    return TestClient(create_app(Settings(**kw)))


def post(client, data, consent="true", name="a.wav"):
    return client.post("/v1/anonymize", files={"audio": (name, data, "audio/wav")}, data={"consent": consent})


def test_health_info(tmp_path):
    with make_client(tmp_path) as c:
        assert c.get("/healthz").json()["status"] == "ok"
        info = c.get("/v1/info").json()
        assert info["system"]["id"] == "fake" and info["limits"]["max_seconds"] == 30
        assert c.get("/").status_code == 200


def test_anonymize_ok_and_tmp_cleaned(tmp_path):
    with make_client(tmp_path) as c:
        r = post(c, wav_bytes(speech_like(2.0, 48000), 48000))
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "audio/wav"
        assert r.headers["cache-control"] == "no-store" and r.headers["x-system"] == "fake"
        out, sr = sf.read(io.BytesIO(r.content))
        assert sr == 16000 and out.ndim == 1 and 1.5 < len(out) / sr < 2.2
        assert c.get("/readyz").json()["models_loaded"] is True
    assert list((tmp_path / "tmp").iterdir()) == []      # nothing left on disk


def test_flac_stereo_accepted(tmp_path):
    x = np.stack([speech_like(), speech_like()], axis=1)
    with make_client(tmp_path) as c:
        assert post(c, wav_bytes(x, 16000, "FLAC"), name="a.flac").status_code == 200


@pytest.mark.parametrize("data,status", [
    (b"not audio at all", 400),
    (b"", 400),
])
def test_bad_audio(tmp_path, data, status):
    with make_client(tmp_path) as c:
        assert post(c, data).status_code == status


def test_consent_required(tmp_path):
    with make_client(tmp_path) as c:
        assert post(c, wav_bytes(speech_like()), consent="false").status_code == 422


def test_too_long_too_short_silent(tmp_path):
    with make_client(tmp_path, max_seconds=3) as c:
        assert post(c, wav_bytes(speech_like(4.0))).status_code == 413
        assert post(c, wav_bytes(speech_like(0.2))).status_code == 400
        assert post(c, wav_bytes(np.zeros(32000, np.float32))).status_code == 400


def test_too_large(tmp_path):
    with make_client(tmp_path, max_bytes=1000) as c:
        assert post(c, wav_bytes(speech_like())).status_code == 413


def test_rate_limit(tmp_path):
    with make_client(tmp_path, rate_per_min=2) as c:
        codes = [post(c, wav_bytes(speech_like())).status_code for _ in range(3)]
        assert codes == [200, 200, 429]


def test_system_error_is_generic(tmp_path):
    with make_client(tmp_path, run_params={"mode": "fail"}) as c:
        r = post(c, wav_bytes(speech_like()))
        assert r.status_code == 500
        assert "secret" not in r.text and r.json()["error"] == "anonymization failed"


def test_missing_output_is_error(tmp_path):
    with make_client(tmp_path, run_params={"mode": "no_output"}) as c:
        assert post(c, wav_bytes(speech_like())).status_code == 500


def test_timeout_then_recovers(tmp_path):
    with make_client(tmp_path, run_params={"mode": "hang"}, cold_timeout=2, job_timeout=2) as c:
        assert post(c, wav_bytes(speech_like())).status_code == 504
    with make_client(tmp_path) as c:
        assert post(c, wav_bytes(speech_like())).status_code == 200


def test_gpu_lock_blocks(tmp_path):
    with make_client(tmp_path) as c:
        (tmp_path / ".gpu.lock").write_text("research job")
        assert post(c, wav_bytes(speech_like())).status_code == 503
        assert c.get("/readyz").status_code == 503
        (tmp_path / ".gpu.lock").unlink()
        assert post(c, wav_bytes(speech_like())).status_code == 200


def test_unknown_system_not_ready(tmp_path):
    with make_client(tmp_path, system_id="does_not_exist", entrypoint=None, python=None) as c:
        assert c.get("/readyz").status_code == 503
        assert post(c, wav_bytes(speech_like())).status_code == 503
