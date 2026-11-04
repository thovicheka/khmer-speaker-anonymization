"""Synthetic-audio tests for the recording site (no models, no real voices)."""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLECTION_DATA_DIR", str(tmp_path / "own_v1"))
    monkeypatch.setenv("COLLECTION_PRIVATE_DIR", str(tmp_path / "private"))
    monkeypatch.setenv("ADMIN_TOKEN", "t0k3n")
    monkeypatch.setenv("TARGET_MINUTES", "1")
    for m in [k for k in sys.modules if k.startswith("collection.")]:
        del sys.modules[m]
    from collection.app import main
    from collection.scripts import import_sentences
    with open(import_sentences.IANY, encoding="utf-8") as f:
        import csv
        ok, bad = import_sentences.load(csv.DictReader(f), "fixed", "iAny", "CC-BY-SA-4.0")
    assert ok == 86 and bad == 0
    import_sentences.load([{"sentence_id": "pool-1", "text": "សួស្តី អ្នកសុខសប្បាយទេ"}], "pool", "test", "CC0")
    from fastapi.testclient import TestClient
    return TestClient(main.app)


def wav_bytes(seconds=3.0, sr=48000, amp=0.3, noise=0.001, speech=True):
    t = np.arange(int(seconds * sr)) / sr
    x = np.random.default_rng(0).normal(0, noise, len(t)).astype(np.float32)
    if speech:  # a 180 Hz buzz with syllable-like amplitude modulation, 80 % of the time
        env = (np.sin(2 * np.pi * 4 * t) > -0.6).astype(np.float32)
        x += (amp * env * np.sin(2 * np.pi * 180 * t) * (1 + 0.3 * np.sin(2 * np.pi * 7 * t))).astype(np.float32)
    b = io.BytesIO()
    sf.write(b, x, sr, format="WAV", subtype="PCM_16")
    return b.getvalue()


def register(client, gender="female"):
    r = client.post("/api/speakers", json={
        "consent": {"is_adult": True, "participate": True, "research": True, "anon_demo": True},
        "profile": {"gender": gender, "age_band": "18-25", "region": "Phnom Penh", "first_language": "khmer", "device": "phone built-in mic"},
        "contact": "telegram @x", "user_agent": "pytest"})
    assert r.status_code == 200, r.text
    return r.json()


def test_checks():
    from collection.app import audio_checks as ac
    x, sr = ac.decode_wav(wav_bytes())
    assert ac.check(x, sr, "ខ្ញុំចង់រៀនភាសាខ្មែរឲ្យបានល្អ").status == "accepted"
    x, sr = ac.decode_wav(wav_bytes(seconds=0.3))
    assert "too_short" in ac.check(x, sr).reasons
    x, sr = ac.decode_wav(wav_bytes(amp=0.005))
    assert "too_quiet" in ac.check(x, sr).reasons
    x, sr = ac.decode_wav(wav_bytes(amp=1.5))
    assert "clipping" in ac.check(x, sr).reasons
    x, sr = ac.decode_wav(wav_bytes(speech=False, noise=0.02))
    assert "mostly_silence" in ac.check(x, sr).reasons or "noisy" in ac.check(x, sr).reasons
    x, sr = ac.decode_wav(wav_bytes(amp=0.3, noise=0.15))
    assert "noisy" in ac.check(x, sr).reasons


def test_flow(client):
    j = register(client)
    code, pin, sess = j["code"], j["pin"], j["session"]
    assert code.startswith("own-") and len(pin) == 6
    H = {"X-Session": sess}
    # fixed block first, deterministic order per speaker
    n1 = client.get("/api/next", headers=H).json()
    n2 = client.get("/api/next", headers=H).json()
    assert n1["sentence"]["block"] == "fixed" and n1["sentence"]["sentence_id"] == n2["sentence"]["sentence_id"]
    sid = n1["sentence"]["sentence_id"]
    # a bad take -> retry, same sentence again, take 2
    r = client.post("/api/clips", headers=H, files={"file": ("t.wav", wav_bytes(seconds=0.2), "audio/wav")},
                    data={"sentence_id": sid, "client_sr": "48000"}).json()
    assert r["status"] == "retry" and r["take"] == 1
    assert client.get("/api/next", headers=H).json()["sentence"]["take"] == 2
    # a good take -> accepted, progress moves, next sentence differs
    r = client.post("/api/clips", headers=H, files={"file": ("t.wav", wav_bytes(), "audio/wav")},
                    data={"sentence_id": sid, "client_sr": "48000"}).json()
    assert r["status"] == "accepted" and r["progress"]["accepted_seconds"] == pytest.approx(3.0, abs=0.05)
    assert client.get("/api/next", headers=H).json()["sentence"]["sentence_id"] != sid
    # file on disk under the protocol's layout
    from collection.app import config
    assert (config.RAW_DIR / code / f"{code}_{sid}_t2.wav").exists()
    # login with code + PIN works; wrong PIN does not
    assert client.post("/api/login", json={"code": code, "pin": pin}).status_code == 200
    assert client.post("/api/login", json={"code": code, "pin": "000000"}).status_code == 401
    # admin
    assert client.get("/admin/stats").status_code == 403
    s = client.get("/admin/stats", headers={"X-Admin-Token": "t0k3n"}).json()
    assert s["totals"]["takes"] == 2 and s["by_gender"][0]["speakers"] == 1
    assert client.get(f"/admin/speakers/{code}/clips", headers={"X-Admin-Token": "t0k3n"}).json()[0]["take"] == 2
    # contact stored only in the private DB, encrypted
    from collection.app import db
    with db.connect_private() as p:
        enc = p.execute("SELECT contact_enc FROM contacts WHERE code=?", (code,)).fetchone()[0]
    assert b"telegram" not in enc
    with db.connect() as c:
        assert "contact" not in [r[1] for r in c.execute("PRAGMA table_info(speakers)")]
    # export
    from collection.scripts import export_manifest
    sys.argv = ["x"]
    export_manifest.main()
    assert (config.DATA_DIR / "clips.csv").exists() and (config.DATA_DIR / "speakers.csv").exists()
    txt = (config.DATA_DIR / "speakers.csv").read_text()
    assert code in txt and "telegram" not in txt


def test_consent_required(client):
    r = client.post("/api/speakers", json={
        "consent": {"is_adult": False, "participate": True, "research": True},
        "profile": {"gender": "male", "age_band": "26-45", "region": "x", "first_language": "khmer", "device": "phone built-in mic"}})
    assert r.status_code == 400


def test_pool_after_fixed(client):
    j = register(client, "male")
    H = {"X-Session": j["session"]}
    # exhaust the fixed block with accepted takes, then the pool sentence must come
    for _ in range(86):
        s = client.get("/api/next", headers=H).json()["sentence"]
        assert s["block"] == "fixed"
        r = client.post("/api/clips", headers=H, files={"file": ("t.wav", wav_bytes(seconds=4.0), "audio/wav")},
                        data={"sentence_id": s["sentence_id"]}).json()
        assert r["status"] == "accepted", (s["text"], r["reasons"])
    s = client.get("/api/next", headers=H).json()
    assert s["sentence"]["block"] == "pool" and s["progress"]["fixed_done"] == 86
    client.post("/api/clips", headers=H, files={"file": ("t.wav", wav_bytes(seconds=4.0), "audio/wav")},
                data={"sentence_id": "pool-1"})
    assert client.get("/api/next", headers=H).json()["sentence"] is None


def test_qc_worker_cer(client):
    from collection.worker import qc_worker
    assert qc_worker.cer("ខ្ញុំចង់រៀន", "ខ្ញុំចង់រៀន") == 0
    assert qc_worker.cer("ខ្ញុំចង់រៀន", "") == 100
    j = register(client)
    H = {"X-Session": j["session"]}
    s = client.get("/api/next", headers=H).json()["sentence"]
    client.post("/api/clips", headers=H, files={"file": ("t.wav", wav_bytes(), "audio/wav")}, data={"sentence_id": s["sentence_id"]})
    n = qc_worker.run_once(lambda paths: [""] * len(paths))        # fake ASR: empty transcript -> CER 100 -> flagged
    assert n == 1
    nxt = client.get("/api/next", headers=H).json()
    assert nxt["sentence"]["sentence_id"] == s["sentence_id"] and nxt["sentence"]["take"] == 2
    assert nxt["progress"]["accepted_seconds"] == 0 and nxt["progress"]["flagged"] == 1


def test_admin_edit_and_review(client):
    A = {"X-Admin-Token": "t0k3n"}
    j = register(client, "female")
    code, H = j["code"], {"X-Session": j["session"]}
    sid = client.get("/api/next", headers=H).json()["sentence"]["sentence_id"]
    r = client.post("/api/clips", headers=H, files={"file": ("t.wav", wav_bytes(), "audio/wav")}, data={"sentence_id": sid}).json()
    assert r["status"] == "accepted"
    clip_id = client.get(f"/admin/speakers/{code}/clips", headers=A).json()[0]["id"]
    # edit profile + target; wrong value rejected
    d = client.patch(f"/admin/speakers/{code}", headers=A, json={"gender": "male", "target_minutes": 30, "admin_note": "label fixed by ear"}).json()
    assert d["speaker"]["gender"] == "male" and d["progress"]["target_seconds"] == 1800
    assert client.patch(f"/admin/speakers/{code}", headers=A, json={"gender": "dog"}).status_code == 422
    assert client.patch(f"/admin/speakers/{code}", headers=A, json={}).status_code == 400
    assert client.patch(f"/admin/speakers/{code}", json={"gender": "male"}).status_code == 403
    # human reject stops the take counting and re-offers the sentence; accept overrides a QC flag
    p = client.patch(f"/admin/clips/{clip_id}", headers=A, json={"human_status": "rejected", "human_note": "misread"}).json()["progress"]
    assert p["accepted_seconds"] == 0
    assert client.get("/api/next", headers=H).json()["sentence"]["sentence_id"] == sid
    from collection.worker import qc_worker
    client.patch(f"/admin/clips/{clip_id}", headers=A, json={"human_status": None})
    qc_worker.run_once(lambda paths: [""] * len(paths))           # QC flags it
    assert client.get("/api/progress", headers=H).json()["accepted_seconds"] == 0
    p = client.patch(f"/admin/clips/{clip_id}", headers=A, json={"human_status": "accepted"}).json()["progress"]
    assert p["accepted_seconds"] == pytest.approx(3.0, abs=0.05) and p["flagged"] == 0
    assert client.get("/api/next", headers=H).json()["sentence"]["sentence_id"] != sid
    # PIN reset: old PIN dead, new one works
    new_pin = client.post(f"/admin/speakers/{code}/reset-pin", headers=A).json()["pin"]
    assert client.post("/api/login", json={"code": code, "pin": j["pin"]}).status_code == 401
    assert client.post("/api/login", json={"code": code, "pin": new_pin}).status_code == 200
    # withdraw hides from stats and kills sessions; restore brings it back
    client.patch(f"/admin/speakers/{code}", headers=A, json={"withdrawn": True})
    assert client.get("/api/progress", headers=H).status_code == 401
    s = client.get("/admin/stats", headers=A).json()
    assert s["speakers"] == [] and s["withdrawn"][0]["code"] == code
    client.patch(f"/admin/speakers/{code}", headers=A, json={"withdrawn": False})
    assert client.get("/admin/stats", headers=A).json()["speakers"][0]["code"] == code
    # everything was logged
    actions = [r["action"] for r in client.get("/admin/log", headers=A).json()]
    assert {"edit_speaker", "review_clip", "reset_pin"} <= set(actions)


def test_migration_adds_columns(tmp_path, monkeypatch):
    """A database made by the first release (no human_status / admin_note columns) is upgraded on connect."""
    import sqlite3
    monkeypatch.setenv("COLLECTION_DATA_DIR", str(tmp_path / "d"))
    for m in [k for k in sys.modules if k.startswith("collection.")]:
        del sys.modules[m]
    from collection.app import db
    db.config.DATA_DIR.mkdir(parents=True)
    con = sqlite3.connect(db.config.DB_PATH); con.executescript(db.SCHEMA); con.close()   # base schema has no new columns
    with db.connect() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(clips)")}
        assert {"human_status", "human_note"} <= cols
        assert "admin_note" in {r[1] for r in c.execute("PRAGMA table_info(speakers)")}
