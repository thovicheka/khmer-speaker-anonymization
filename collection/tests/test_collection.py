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
        assert {"human_status", "human_note", "human_by", "human_at", "human_reason"} <= cols
        assert "admin_note" in {r[1] for r in c.execute("PRAGMA table_info(speakers)")}


def test_reviewers_and_review_tracking(client):
    """Teammates get their own key; every verdict is stored under their name; counts per speaker and per reviewer."""
    A = {"X-Admin-Token": "t0k3n"}
    # two speakers, two good takes each
    spk = []
    for g in ("female", "male"):
        j = register(client, g)
        H = {"X-Session": j["session"]}
        for _ in range(2):
            sid = client.get("/api/next", headers=H).json()["sentence"]["sentence_id"]
            assert client.post("/api/clips", headers=H, files={"file": ("t.wav", wav_bytes(), "audio/wav")},
                               data={"sentence_id": sid}).json()["status"] == "accepted"
        spk.append((j["code"], H))
    # admin makes keys; only the admin can; names are unique; key is not stored in clear
    assert client.post("/admin/reviewers", json={"name": "Dara"}).status_code == 403
    k1 = client.post("/admin/reviewers", headers=A, json={"name": "Dara"}).json()["key"]
    k2 = client.post("/admin/reviewers", headers=A, json={"name": "Sokha"}).json()["key"]
    assert client.post("/admin/reviewers", headers=A, json={"name": "Dara"}).status_code == 409
    assert client.post("/admin/reviewers", headers=A, json={"name": "admin"}).status_code == 400
    from collection.app import db
    with db.connect() as c:
        assert k1 not in str([tuple(r) for r in c.execute("SELECT * FROM reviewers")])
    R1, R2 = {"X-Reviewer-Token": k1}, {"X-Reviewer-Token": k2}
    assert client.get("/review/me").status_code == 401
    assert client.get("/review/me", headers={"X-Reviewer-Token": "nope"}).status_code == 401
    assert client.get("/review/me", headers=R1).json()["name"] == "Dara"
    assert client.get("/review/me", headers={"X-Reviewer-Token": "t0k3n"}).json()["name"] == "admin"
    # reviewers cannot use admin routes
    assert client.get("/admin/stats", headers={"X-Admin-Token": k1}).status_code == 403
    # claims: Dara claims speaker 0; Sokha cannot take it over or release it
    code0, H0 = spk[0]
    assert client.post(f"/review/speakers/{code0}/claim", headers=R1).json()["assignee"] == "Dara"
    assert client.post(f"/review/speakers/{code0}/claim", headers=R2).status_code == 409
    assert client.post(f"/review/speakers/{code0}/claim?release=true", headers=R2).status_code == 409
    # verdicts: Dara accepts one, rejects one (reason required)
    clips = client.get(f"/review/speakers/{code0}/clips", headers=R1).json()
    assert len(clips) == 2 and all(c["human_status"] is None for c in clips)
    assert client.get(f"/review/clips/{clips[0]['id']}/audio", headers=R1).status_code == 200
    r = client.post(f"/review/clips/{clips[0]['id']}", headers=R1, json={"verdict": "accepted"}).json()
    assert r["clip"]["human_by"] == "Dara" and r["clip"]["human_at"]
    assert client.post(f"/review/clips/{clips[1]['id']}", headers=R1, json={"verdict": "rejected"}).status_code == 400
    p = client.post(f"/review/clips/{clips[1]['id']}", headers=R1,
                    json={"verdict": "rejected", "reason": "misread", "note": "skipped a word"}).json()["progress"]
    assert p["accepted_seconds"] == pytest.approx(3.0, abs=0.05)          # only the accepted take counts
    assert client.get("/api/next", headers=H0).json()["sentence"]["sentence_id"] == clips[1]["sentence_id"]  # re-read
    # Sokha changes Dara's reject to accept: latest verdict wins, both kept in history
    client.post(f"/review/clips/{clips[1]['id']}", headers=R2, json={"verdict": "accepted"})
    hist = client.get(f"/review/clips/{clips[1]['id']}/history", headers=R1).json()
    assert [(h["reviewer"], h["verdict"]) for h in hist] == [("Dara", "rejected"), ("Sokha", "accepted")]
    # overview: per speaker "accepted N of M", per reviewer counts
    ov = client.get("/review/overview", headers=R1).json()
    s0 = next(s for s in ov["speakers"] if s["code"] == code0)
    s1 = next(s for s in ov["speakers"] if s["code"] == spk[1][0])
    assert (s0["takes"], s0["reviewed"], s0["human_accepted"], s0["human_rejected"], s0["to_review"]) == (2, 2, 2, 0, 0)
    assert s0["assignee"] == "Dara" and (s1["reviewed"], s1["to_review"]) == (0, 2)
    rv = {r["name"]: r for r in ov["reviewers"]}
    assert (rv["Dara"]["verdicts"], rv["Dara"]["accepted"], rv["Dara"]["rejected"], rv["Dara"]["current_verdicts"]) == (2, 1, 1, 1)
    assert (rv["Sokha"]["verdicts"], rv["Sokha"]["current_verdicts"], rv["Sokha"]["today"]) == (1, 1, 1)
    assert ov["totals"]["reviewed"] == 2 and ov["totals"]["to_review"] == 2
    # clearing a verdict returns the take to the automatic checks
    client.post(f"/review/clips/{clips[0]['id']}", headers=R1, json={"verdict": None})
    c0 = client.get(f"/review/speakers/{code0}/clips", headers=R1).json()[0]
    assert c0["human_status"] is None and c0["human_by"] is None and c0["counts"] == 1
    # disabling a reviewer locks the key but keeps their verdicts; a new key works
    client.patch("/admin/reviewers/Sokha", headers=A, json={"active": False})
    assert client.get("/review/me", headers=R2).status_code == 401
    assert client.get(f"/review/speakers/{code0}/clips", headers=R1).json()[1]["human_by"] == "Sokha"
    client.patch("/admin/reviewers/Sokha", headers=A, json={"active": True})
    k3 = client.patch("/admin/reviewers/Sokha", headers=A, json={"new_key": True}).json()["key"]
    assert client.get("/review/me", headers=R2).status_code == 401
    assert client.get("/review/me", headers={"X-Reviewer-Token": k3}).json()["name"] == "Sokha"
    # admin's own verdicts land in the same history; withdrawn speakers disappear from review
    client.patch(f"/admin/clips/{clips[0]['id']}", headers=A, json={"human_status": "accepted"})
    assert client.get(f"/review/clips/{clips[0]['id']}/history", headers=R1).json()[-1]["reviewer"] == "admin"
    client.patch(f"/admin/speakers/{code0}", headers=A, json={"withdrawn": True})
    assert code0 not in [s["code"] for s in client.get("/review/overview", headers=R1).json()["speakers"]]
    assert client.get(f"/review/clips/{clips[0]['id']}/audio", headers=R1).status_code == 404


def test_build_pool_rules_and_sentences_left(client, tmp_path):
    """build_pool keeps clean Khmer lines, drops Latin / digits / symbols / long / short / duplicates, strips ZWSP."""
    from collection.scripts import build_pool, import_sentences
    slr = tmp_path / "line_index.tsv"
    slr.write_text("khm_1_1\t\tស្ពាន កំពង់ ចម្លង អ្នកលឿង នៅ ព្រៃវែង\n"
                   "khm_1_2\t\tស្ពាន កំពង់ ចម្លង អ្នកលឿង នៅ ព្រៃវែង\n"          # duplicate
                   "khm_1_3\t\tសួស្តី\n", encoding="utf-8")                     # too short
    fl = tmp_path / "flores"
    (fl / "dev").mkdir(parents=True); (fl / "devtest").mkdir()
    (fl / "dev" / "khm_Khmr.dev").write_text("អ្នក​វិទ្យាសាស្ត្រ​បាន​ប្រកាស​ពី​ការបង្កើត​ឧបករណ៍​ថ្មី​មួយ។\n"
                                           "យន្តហោះ JAS 39C បាន​ធ្លាក់។\n" "នៅម៉ោង ៩ ព្រឹក យន្តហោះបានធ្លាក់នៅលើផ្លូវ។\n",
                                           encoding="utf-8")
    (fl / "devtest" / "khm_Khmr.devtest").write_text("ក" * 201 + "\n" + "គាត់និយាយថា (សួស្តី) ជាមួយមិត្តភក្តិ។\n", encoding="utf-8")
    out = tmp_path / "pool.csv"
    sys.argv = ["x", "--no-db", "--slr42", str(slr), "--flores-dir", str(fl), "-o", str(out)]
    build_pool.main()
    import csv
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert [r["sentence_id"] for r in rows] == ["slr42-khm_1_1", "flores-dev-0001"]
    assert "​" not in rows[1]["text"] and rows[1]["license"] == "CC-BY-SA-4.0"
    # long sentences are cut at spaces into pieces of at most max letters; no spaces -> dropped
    long = "ពួកអភិរក្សព្រៃជាអ្នកទទួលបន្ទុកមើលការខុសត្រូវអ្នកបាញ់ថ្នាំ ក្នុងការពិសោធន៍កម្ចាត់សត្វល្អិត ដើម្បីឱ្យការពិសោធន៍សាកល្បងនេះមានការត្រួតពិនិត្យ និងការវាយតម្លៃពីប្រសិទ្ធភាពរបស់វា។"
    pieces = build_pool.split_long(long, 80, 57)
    assert len(pieces) >= 2 and all(15 <= build_pool.letters(x) <= 80 for x in pieces)
    assert "".join(pieces).replace(" ", "") == long.replace(" ", "")
    assert build_pool.split_long("ក" * 100, 80, 57) is None
    assert build_pool.split_long("ខ្ញុំចង់រៀនភាសាខ្មែរឲ្យបានល្អ", 80, 57) == ["ខ្ញុំចង់រៀនភាសាខ្មែរឲ្យបានល្អ"]
    # imported into the pool, they count as sentences left for a speaker on the admin page
    ok, bad = import_sentences.load(rows, "pool", "x", "x")
    assert (ok, bad) == (2, 0)
    j = register(client)
    sp = client.get("/admin/stats", headers={"X-Admin-Token": "t0k3n"}).json()["speakers"][0]
    assert sp["code"] == j["code"] and sp["sentences_left"] == 86 + 1 + 2


def test_static_files_must_be_revalidated(client):
    # Browsers must not reuse an old style.css with a new theme.js (light/dark button did nothing, 2026-11-05).
    for path in ("/", "/style.css", "/theme.js", "/app.js"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.headers.get("cache-control") == "no-cache", path


def test_second_reviewer_agreement(client):
    """Blind second opinions: hidden first verdict, no effect on the take, honest numbers even after a change."""
    A = {"X-Admin-Token": "t0k3n"}
    j = register(client, "female")
    H = {"X-Session": j["session"]}
    for _ in range(4):
        sid = client.get("/api/next", headers=H).json()["sentence"]["sentence_id"]
        client.post("/api/clips", headers=H, files={"file": ("t.wav", wav_bytes(), "audio/wav")}, data={"sentence_id": sid})
    R1 = {"X-Reviewer-Token": client.post("/admin/reviewers", headers=A, json={"name": "Dara"}).json()["key"]}
    R2 = {"X-Reviewer-Token": client.post("/admin/reviewers", headers=A, json={"name": "Sokha"}).json()["key"]}
    clips = client.get(f"/review/speakers/{j['code']}/clips", headers=R1).json()
    # nothing judged yet -> nothing to give a second opinion on
    assert client.get("/review/second/next", headers=R2).json()["clip"] is None
    assert client.post(f"/review/second/{clips[3]['id']}", headers=R2, json={"verdict": "accepted"}).status_code == 409
    # Dara judges 3 takes: accept, accept, reject
    for c, v in zip(clips[:3], ("accepted", "accepted", "rejected")):
        client.post(f"/review/clips/{c['id']}", headers=R1, json={"verdict": v, "reason": "noise" if v == "rejected" else None})
    # Dara cannot judge her own takes blind; Sokha gets one without the first verdict
    assert client.get("/review/second/next", headers=R1).json()["clip"] is None
    assert client.post(f"/review/second/{clips[0]['id']}", headers=R1, json={"verdict": "accepted"}).status_code == 409
    nx = client.get("/review/second/next", headers=R2).json()
    assert nx["left"] == 3 and not {"human_status", "human_by", "human_reason"} & set(nx["clip"])
    skip = nx["clip"]["id"]
    assert client.get(f"/review/second/next?exclude={skip}", headers=R2).json()["clip"]["id"] != skip
    assert client.post(f"/review/second/{clips[2]['id']}", headers=R2, json={"verdict": "rejected"}).status_code == 400
    # Sokha: agrees on take 0 and 2, disagrees on take 1
    for c, v in zip(clips[:3], ("accepted", "rejected", "rejected")):
        assert client.post(f"/review/second/{c['id']}", headers=R2,
                           json={"verdict": v, "reason": "misread" if v == "rejected" else None}).status_code == 200
    assert client.get("/review/second/next", headers=R2).json() == {"clip": None, "left": 0}   # one second opinion per take
    # the second opinion did not change the take: take 1 is still accepted by Dara and still counts
    after = {c["id"]: c for c in client.get(f"/review/speakers/{j['code']}/clips", headers=R1).json()}
    assert after[clips[1]["id"]]["human_status"] == "accepted" and after[clips[1]["id"]]["counts"] == 1
    g = client.get("/review/agreement", headers=R1).json()
    assert (g["pairs"], g["agree"], g["agree_pct"]) == (3, 2, 66.7)
    assert g["confusion"] == {"accepted/accepted": 1, "accepted/rejected": 1, "rejected/accepted": 0, "rejected/rejected": 1}
    assert g["kappa"] == 0.4 and g["both_rejected"] == 1 and g["reason_same"] == 0    # noise vs misread
    assert g["goal"] == 3 and g["by_pair"][0]["pair"] == "Dara + Sokha"
    assert [d["clip_id"] for d in g["disagreements"]] == [clips[1]["id"]]
    # the team discusses and Dara changes take 1 to rejected: the take changes, the measured disagreement stays
    client.post(f"/review/clips/{clips[1]['id']}", headers=R1, json={"verdict": "rejected", "reason": "misread"})
    g = client.get("/review/agreement", headers=R1).json()
    assert g["agree"] == 2 and g["disagreements"][0]["first_now"] == "rejected"
    # export writes agreement.csv
    from collection.scripts import export_manifest
    from collection.app import config
    import sys as _s
    _s.argv = ["export_manifest"]
    export_manifest.main()
    rows = (config.DATA_DIR / "agreement.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 4 and rows[0].startswith("clip_id,code,sentence_id,first,first_by")


def test_kappa_and_interval():
    from collection.app import db
    assert db._kappa([("accepted", "accepted"), ("rejected", "rejected")]) == 1.0
    assert db._kappa([("accepted", "accepted")] * 5) is None            # everyone accepts everything: undefined
    assert db._wilson(0, 0) is None and db._wilson(50, 100) == [40.4, 59.6]
