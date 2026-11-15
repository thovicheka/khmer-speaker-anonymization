"""Tests for the scraping pipeline without network, models or real voices (fake listings, random embeddings)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


@pytest.fixture()
def mods(tmp_path, monkeypatch):
    monkeypatch.setenv("SCRAPE_DATA_DIR", str(tmp_path / "scraped"))
    monkeypatch.setenv("SCRAPE_TARGET_HOURS", "0.01")
    monkeypatch.setenv("SCRAPE_MIN_HOURS", "0")
    monkeypatch.setenv("SCRAPE_KEPT_MAX_HOURS", "0.01")
    for m in [k for k in sys.modules if k.startswith("scraping")]:
        del sys.modules[m]
    from scraping import config, db, discover, download, export_manifest, link, transcribe
    return config, db, discover, download, export_manifest, link, transcribe


def voices(rng, n, center, spread=0.15):
    x = center + spread * rng.normal(size=(n, 192))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_read_sources(mods):
    discover = mods[2]
    rows = [
        {"source_id": "a", "speaker_id": "S1", "gender": "F", "url": "u1", "max_videos": "5"},
        {"source_id": "b", "speaker_id": "S1", "gender": "m", "url": "u2"},                     # gender clash
        {"source_id": "a", "speaker_id": "S2", "gender": "m", "url": "u3"},                     # duplicate id
        {"source_id": "c", "speaker_id": "S3", "gender": "x", "url": "u4"},                     # bad gender
        {"source_id": "d", "speaker_id": "S4", "gender": "m", "url": "u5", "enroll_url": "v", "enroll_start_s": "3",
         "enroll_end_s": "8"},                                                                  # enrolment < 10 s
        {"source_id": "e", "speaker_id": "S5", "gender": "m", "url": "u6", "cc_only": "yes"},
        {"source_id": "", "url": ""},                                                           # blank line
    ]
    ok, errors = discover.read_sources(rows)
    assert [r["source_id"] for r in ok] == ["a", "e"]
    assert ok[0]["gender"] == "f" and ok[0]["max_videos"] == 5 and ok[1]["cc_only"] == 1
    assert len(errors) == 4


def test_flatten_channel_tabs_and_shorts(mods):
    discover = mods[2]
    tabs = {"https://yt/@c/videos": {"entries": [{"id": "v1", "ie_key": "Youtube", "url": "https://yt/watch?v=v1"},
                                                 {"id": "v2", "ie_key": "Youtube", "url": "https://yt/watch?v=v2"}]}}
    root = {"entries": [{"_type": "url", "ie_key": "YoutubeTab", "url": "https://yt/@c/videos"},
                        {"_type": "url", "ie_key": "YoutubeTab", "url": "https://yt/@c/shorts"}, None]}
    got = discover.flatten(root, fetch=tabs.__getitem__)
    assert [e["id"] for e in got] == ["v1", "v2"]
    assert discover.flatten({"id": "solo", "extractor_key": "TikTok"}) == [{"id": "solo", "extractor_key": "TikTok"}]
    row = discover.video_row({"id": "abc", "ie_key": "Youtube", "url": "abc", "duration": 90})
    assert row["video_key"] == "youtube:abc" and row["url"] == "https://www.youtube.com/watch?v=abc"
    assert discover.skip_reason(row).startswith("too short")


def test_match_filter_and_url_at(mods):
    download, transcribe = mods[3], mods[6]
    assert "creative commons" in download.match_filter(True) and "license" not in download.match_filter(False)
    assert transcribe.url_at("https://www.youtube.com/watch?v=x", "youtube", 61.9) == "https://www.youtube.com/watch?v=x&t=61s"
    assert transcribe.url_at("https://tiktok.com/v/1", "tiktok", 5) == "https://tiktok.com/v/1"


def test_main_voice_and_centroids(mods):
    link = mods[5]
    rng = np.random.default_rng(0)
    host, guest = rng.normal(size=192), rng.normal(size=192)
    emb = np.concatenate([voices(rng, 30, host), voices(rng, 10, guest)])
    labels, main, share = link.main_voice(emb, np.full(40, 5.0))
    assert share == pytest.approx(0.75) and (labels[:30] == main).all() and (labels[30:] != main).all()
    host_u = host / np.linalg.norm(host)
    c, n = link.auto_centroid([link.unit(voices(rng, 5, host).mean(0)) for _ in range(4)]
                              + [link.unit(voices(rng, 5, guest).mean(0))])
    assert n == 4 and c @ host_u > 0.9
    st = link.assign(emb @ c, np.zeros(40, bool), 0.55)
    assert (st[:30] == "accepted").all() and (st[30:] == "other_voice").all()
    e = link.enroll_centroid(emb, np.arange(40) * 5.0, np.arange(40) * 5.0 + 4, (150.0, 200.0))
    assert e @ (guest / np.linalg.norm(guest)) > 0.9


def test_link_and_export_end_to_end(mods, tmp_path):
    config, db, _, _, export_manifest, link, _ = mods
    rng = np.random.default_rng(1)
    host, other = rng.normal(size=192), rng.normal(size=192)
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender) VALUES ('S1','f'), ('S2','f')")
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('a','S1','u'), ('b','S2','u2')")
        config.EMB_DIR.mkdir(parents=True)
        for k in range(3):
            key = f"youtube:v{k}"
            con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, position, status,
                           channel, license) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (key, "a", "S1", f"https://www.youtube.com/watch?v=v{k}", "youtube", f"v{k}", k, "segmented",
                         "chan", None))
            emb = np.concatenate([voices(rng, 8, host), voices(rng, 2, other)])
            np.save(config.EMB_DIR / f"{db.safe_key(key)}.npy", emb)
            con.executemany("INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s, status) VALUES (?,?,?,?,?,?,?)",
                            [(f"{db.safe_key(key)}_{i:05d}", key, i, 5.0 * i, 5.0 * i + 4, 4.0,
                              "distorted" if i == 0 else "pending") for i in range(10)])
        # S2 = the same voice under a second ID: must be reported as a duplicate
        con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, position, status)
                       VALUES ('youtube:w','b','S2','https://www.youtube.com/watch?v=w','youtube','w',0,'segmented')""")
        np.save(config.EMB_DIR / "youtube_w.npy", voices(rng, 4, host))
        con.executemany("INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s) VALUES (?,?,?,?,?,?)",
                        [(f"youtube_w_{i:05d}", "youtube:w", i, 5.0 * i, 5.0 * i + 4, 4.0) for i in range(4)])
        for spk in con.execute("SELECT * FROM speakers").fetchall():
            link.link_speaker(con, spk)
        counts = dict(con.execute("""SELECT status, COUNT(*) FROM segments WHERE video_key LIKE 'youtube:v%'
                                     GROUP BY status""").fetchall())
        assert counts == {"accepted": 21, "other_voice": 6, "distorted": 3}
        assert [p[:2] for p in link.duplicate_pairs(con)] == [("S1", "S2")]
        con.execute("UPDATE speakers SET verified=1, verified_by='t' WHERE speaker_id='S1'")
    sys.argv = ["x", "--no-audio"]
    export_manifest.main()
    import csv
    rows = list(csv.DictReader((config.DATA_DIR / "clips.csv").open(encoding="utf-8")))
    assert len(rows) == 9          # cap 0.01 h = 36 s = 9 clips of 4 s; unverified S2 left out
    assert rows[0]["source_url_at"].startswith("https://www.youtube.com/watch?v=v0&t=")
    assert {r["speaker_id"] for r in rows} == {"S1"} and rows[0]["gender"] == "f"


def test_find_sources_rules(mods, tmp_path):
    config, db = mods[0], mods[1]
    from scraping import find_sources as fs
    assert fs.khmer_share(["ផតខាស EP1", "Math lesson", "មេរៀន 2 | Grade 12"]) == pytest.approx(2 / 3)
    assert fs.sample_videos(list("abcdefg")) == ["a", "d", "g"]
    assert fs.next_ids({"S0002", "S0010", "X"}, 2) == ["S0011", "S0012"]
    rng = np.random.default_rng(2)
    host = rng.normal(size=192)
    c = lambda: fs_unit(voices(rng, 6, host).mean(0))  # noqa: E731
    good = [{"share": 0.8, "centroid": c(), "km": [True] * 6, "f0": 210.0} for _ in range(3)]
    assert fs.judge(good, [])["gender"] == "f"
    assert fs.judge([{**v, "f0": 120.0} for v in good], [])["gender"] == "m"
    assert "unclear" in fs.judge([{**v, "f0": 178.0} for v in good], [])["reason"]
    assert "child" in fs.judge([{**v, "f0": 320.0} for v in good], [])["reason"]
    assert "Khmer" in fs.judge([{**v, "km": [False] * 6} for v in good], [])["reason"]
    assert "main voice" in fs.judge([{**v, "share": 0.3} for v in good], [])["reason"]
    assert "same voice" in fs.judge(good, [("S0001", fs_unit(host))])["reason"]


def fs_unit(x):
    return (x / np.linalg.norm(x)).astype(np.float32)


def test_find_sources_add_respects_quota(mods):
    config, db = mods[0], mods[1]
    from scraping import find_sources as fs
    config.SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    config.SOURCES_CSV.write_text(",".join(fs.COLUMNS) + "\nS0001-a,S0001,f,https://www.youtube.com/@x/videos,0,,,,,\n",
                                  encoding="utf-8")
    with db.connect() as con:
        for i, g in enumerate("ffm"):
            con.execute("""INSERT INTO candidates (channel_id, channel, channel_url, found_by, status, gender, f0_median,
                           khmer_lid, main_share, eligible_hours) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (f"UC{i}", f"c{i}", f"https://www.youtube.com/channel/UC{i}", "q", "accepted", g, 200.0, 1.0,
                         0.8, 10.0 - i))
        fs.add(con, women=2, men=5)
        added = con.execute("SELECT channel_id, speaker_id FROM candidates WHERE status='added' ORDER BY channel_id").fetchall()
    assert [tuple(r) for r in added] == [("UC0", "S0002"), ("UC2", "S0003")]   # only 1 more woman was needed
    import csv
    rows = list(csv.DictReader(config.SOURCES_CSV.open(encoding="utf-8")))
    assert [r["speaker_id"] for r in rows] == ["S0001", "S0002", "S0003"]
    assert rows[1]["url"] == "https://www.youtube.com/channel/UC0/videos"


def test_dashboard_snapshot_funnel_system(mods, monkeypatch):
    config, db = mods[0], mods[1]
    monkeypatch.setenv("SCRAPE_DASHBOARD_TOKEN", "t0k")
    from fastapi.testclient import TestClient
    from scraping import dashboard
    monkeypatch.setattr(dashboard, "_procs", lambda: ["scraping.auto", "scraping.download --max-videos 4"])
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender) VALUES ('S0001','f')")
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('S0001-a','S0001','u')")
        con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, duration_s, status)
                       VALUES ('youtube:a','S0001-a','S0001','u','youtube','a',3600,'segmented')""")
        con.execute("""INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s, status)
                       VALUES ('c1','youtube:a',0,0,36,36,'accepted')""")
        db.snapshot(con)
        snap = dict(con.execute("SELECT * FROM snapshots").fetchone())
    assert snap["f"] == 1 and snap["m"] == 0 and abs(snap["accepted_h"] - 0.01) < 1e-6 and snap["raw_h"] == 1.0
    c = TestClient(dashboard.app)
    assert c.get("/api/speakers").status_code == 401
    c.cookies.set(dashboard.COOKIE, "t0k")
    f = c.get("/api/funnel").json()
    assert f["link"]["kept"] == 1 and f["download"]["raw h"] == 1.0
    s = c.get("/api/system").json()
    assert s["loop_running"] is True and s["current_step"] == "download" and s["steps"][0] == "find_sources" and s["cpus"] >= 1
    assert len(c.get("/api/history").json()) == 1


def test_dashboard_pages_assets_and_reasons(mods, monkeypatch):
    """Every menu entry is a real page behind the token; the shared CSS/JS load without it; rejection reasons group."""
    config, db = mods[0], mods[1]
    monkeypatch.setenv("SCRAPE_DASHBOARD_TOKEN", "t0k")
    from fastapi.testclient import TestClient
    from scraping import dashboard
    with db.connect() as con:
        for cid, st, reason, g in [("UC1", "rejected", "only 0.6 h in 3 long videos", None),
                                   ("UC2", "rejected", "only 1.2 h in 7 long videos", None),
                                   ("UC3", "rejected", "same voice as S0107 (cosine 0.75)", None),
                                   ("UC4", "accepted", None, "f")]:
            con.execute("INSERT INTO candidates (channel_id, channel, channel_url, status, reason, gender, checked_at) "
                        "VALUES (?,?,?,?,?,?,'2026-11-06T00:00:00Z')", (cid, cid, "u", st, reason, g))
    c = TestClient(dashboard.app)
    for path in dashboard.PAGES:
        r = c.get(path)
        if path in dashboard.PUBLIC_PAGES:                                     # numbers only: open to everyone
            assert r.status_code == 200 and "common.js" in r.text, path
        else:                                                                  # voices / names / edits: login form
            assert r.status_code == 401 and 'name=token' in r.text, path
    assert c.get("/speaker/S0001").status_code == 401
    assert 'action="../login"' in c.get("/speaker/S0001").text and 'value="speaker/S0001"' in c.get("/speaker/S0001").text
    for name in dashboard.ASSETS:
        assert c.get(f"/static/{name}").status_code == 200                       # no token needed: no data inside
    assert c.get("/static/..%2Fdashboard.py").status_code == 404
    assert c.get("/static/speaker.html").status_code == 404                     # only the shared files
    c.cookies.set(dashboard.COOKIE, "t0k")
    for path, file in dashboard.PAGES.items():
        r = c.get(path)
        assert r.status_code == 200 and "common.js" in r.text, path
    assert "common.js" in c.get("/speaker/S0001").text
    js = c.get("/static/common.js").text
    for path in dashboard.PAGES:                                                # the menu links to every page
        assert f'["{path.strip("/")}", ' in js
    d = c.get("/api/candidates/reasons").json()
    assert d["total"] == 4 and d["checked"] == 4 and d["good_by_gender"] == {"f": 1}
    assert d["reasons"][0] == {"reason": "only N h in N long videos", "n": 2}
    assert {"reason": "same voice as one of our speakers", "n": 1} in d["reasons"]


def test_evaluate_page_edits(mods, monkeypatch):
    """Evaluate page: name required, reject needs a reason, gender switch, undo, human text + CER, removal, log;
    an edit password (later) blocks edits without it; the pipeline's own drops cannot be edited."""
    config, db = mods[0], mods[1]
    monkeypatch.setenv("SCRAPE_DASHBOARD_TOKEN", "t0k")
    monkeypatch.delenv("SCRAPE_EDIT_PASSWORD", raising=False)
    from fastapi.testclient import TestClient
    from scraping import dashboard
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender) VALUES ('S0001','f')")
        con.execute("INSERT INTO speakers (speaker_id, gender, verified, verified_by) VALUES ('S0002','m',0,'auto')")
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('S0001-a','S0001','u')")
        con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, duration_s, status)
                       VALUES ('youtube:a','S0001-a','S0001','https://www.youtube.com/watch?v=a','youtube','a',600,'segmented')""")
        for i in range(4):
            con.execute("""INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s, sim, status, transcript_asr)
                           VALUES (?, 'youtube:a', ?, ?, ?, 5, ?, 'accepted', ?)""",
                        (f"c{i}", i, 10 * i, 10 * i + 5, 0.9 - i / 10, "សួស្តី ពិភពលោក"))
    c = TestClient(dashboard.app)
    assert c.post("/api/eval/speaker/S0001", json={"action": "confirm", "by": "V"}).status_code == 401
    c.cookies.set(dashboard.COOKIE, "t0k")
    assert c.get("/evaluate").status_code == 200
    assert [s["speaker_id"] for s in c.get("/api/eval/speakers").json()] == ["S0001"]      # pipeline drops hidden
    assert [s["speaker_id"] for s in c.get("/api/speakers").json()] == ["S0001"]           # Speakers page: kept only
    assert [s["speaker_id"] for s in c.get("/api/speakers?dropped=1").json()] == ["S0002"]  # Dump page: drops only
    assert c.get("/dump").status_code == 200
    sm0 = c.get("/api/summary").json()
    assert (sm0["chosen"], sm0["dropped_by_pipeline"], sm0["rejected_by_team"]) == (1, 1, 0)
    sm = c.get("/api/eval/speaker/S0001/samples?n=3").json()
    assert {x["why"] for x in sm["clips"]} >= {"least similar"} and len(sm["clips"]) >= 3
    assert c.post("/api/eval/speaker/S0001", json={"action": "confirm", "by": " "}).status_code == 400   # no name
    assert c.post("/api/eval/speaker/S0001", json={"action": "reject", "by": "V"}).status_code == 400    # no reason
    assert c.post("/api/eval/speaker/S0002", json={"action": "confirm", "by": "V"}).status_code == 409
    assert c.post("/api/eval/speaker/S0001", json={"action": "confirm", "by": "V"}).json()["ok"]
    assert c.post("/api/eval/speaker/S0001", json={"action": "gender", "gender": "m", "by": "V"}).json()["ok"]
    with db.connect() as con:
        s = dict(con.execute("SELECT * FROM speakers WHERE speaker_id='S0001'").fetchone())
    assert s["verified"] == 1 and s["verified_by"] == "V" and s["gender"] == "m"
    assert c.post("/api/eval/speaker/S0001", json={"action": "reset", "by": "V"}).json()["ok"]
    assert c.get("/api/eval/summary").json()["not_checked"] == 1
    sp = {x["speaker_id"]: x for x in c.get("/api/eval/speakers").json()}["S0001"]
    assert sp["clips"] == 4 and abs(sp["accepted_h"] - 20 / 3600) < 1e-3                # hours in the speaker list
    cl = c.get("/api/eval/speaker/S0001/clips").json()["rows"]
    assert [r[0] for r in cl] == ["c0", "c1", "c2", "c3"] and all(r[3] is None for r in cl)
    one = c.get("/api/eval/clip/c0").json()
    assert one["transcript_asr"] and one["human_ok"] is None and "t=" in one["source_url_at"]
    clip, other = "c0", "c1"
    assert c.post(f"/api/eval/clip/{clip}", json={"text": "សួស្តី ពិភពលោក", "verdict": "ok", "by": "V"}).json()["message"] \
        == "transcribed, clip ok"
    c.post(f"/api/eval/clip/{other}", json={"text": "សួស្តី", "by": "D"})
    s = c.get("/api/eval/summary").json()
    assert s["human_transcripts"] == 2 and s["transcribers"] == 2
    assert 0 < s["cer"] < 100 and s["cer_speakers"][0]["n"] == 2
    tx = {r["clip_id"]: r["cer"] for r in c.get("/api/eval/transcripts").json()}
    assert tx[clip] == 0.0
    assert c.post(f"/api/eval/clip/{other}", json={"text": "", "by": "D"}).json()["message"] == "transcript removed"
    with db.connect() as con:
        assert con.execute("SELECT transcript_asr FROM segments WHERE clip_id=?", (other,)).fetchone()[0]  # ASR untouched
    assert c.post("/api/eval/clip/c2", json={"verdict": "reject", "by": "V"}).status_code == 400       # no reason
    assert c.post("/api/eval/clip/c2", json={"verdict": "reject", "note": "music", "by": "V"}).json()["ok"]
    with db.connect() as con:
        r = dict(con.execute("SELECT * FROM segments WHERE clip_id='c2'").fetchone())
        assert r["human_ok"] == 0 and r["human_note"] == "music" and r["status"] == "accepted"
        assert "c2" not in dashboard._used(con, "S0001")                                     # left out of the export
    t = c.get("/api/eval/speaker/S0001/info").json()["totals"]
    assert t["ok_n"] == 1 and t["rejected_n"] == 1 and t["clips"] == 4
    assert c.post("/api/eval/speaker/S0001/info", json={"by": "V", "gender": "f", "age_group": "teen"}).status_code == 400
    assert c.post("/api/eval/speaker/S0001/info", json={"by": "V", "gender": "f", "age_group": "18-30", "accent": " Battambang ",
                                                        "style": "vlog", "audio_quality": "clean", "note": "nice"}).json()["ok"]
    i = c.get("/api/eval/speaker/S0001/info").json()
    assert (i["gender"], i["age_group"], i["accent"], i["style"], i["note"]) == ("f", "18-30", "Battambang", "vlog", "nice")
    assert c.post("/api/eval/speaker/S0001/info", json={"by": "V", "gender": "f", "age_group": "18-30", "accent": "Battambang",
                                                        "style": "vlog", "audio_quality": "clean", "note": "nice"}).json()["message"] == "nothing changed"
    log = c.get("/api/eval/log").json()
    assert len(log) == 8 and all("[by " in e["message"] for e in log)
    monkeypatch.setenv("SCRAPE_EDIT_PASSWORD", "pw")                                      # later: edits need it
    assert c.post("/api/eval/speaker/S0001", json={"action": "confirm", "by": "V"}).status_code == 403
    assert c.post("/api/eval/speaker/S0001", json={"action": "confirm", "by": "V"},
                  headers={"X-Edit-Password": "pw"}).status_code == 200


def test_dashboard_who_sees_what(mods, monkeypatch):
    """Tailnet devices: everything without a login. Requests through a proxy (Funnel) or from outside Tailscale:
    numbers-only pages and APIs open; audio, clips, names, logs and edits need the token; login returns to the page."""
    config, db = mods[0], mods[1]
    monkeypatch.setenv("SCRAPE_DASHBOARD_TOKEN", "t0k")
    monkeypatch.delenv("SCRAPE_TAILNET_NO_LOGIN", raising=False)
    from fastapi.testclient import TestClient
    from scraping import dashboard
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender) VALUES ('S0001','f')")
    locked = ["/api/speakers", "/api/events", "/api/candidates", "/api/logs/auto", "/api/eval/summary",
              "/api/clip/x.wav", "/api/speakers/S0001/detail"]
    open_ = ["/api/summary", "/api/system", "/api/history", "/api/funnel", "/api/backup", "/api/me"]
    tail = TestClient(dashboard.app, client=("100.94.22.28", 50000))           # a Tailscale device
    assert tail.get("/api/me").json()["logged_in"] is True
    assert tail.get("/api/speakers").status_code == 200 and tail.get("/evaluate").status_code == 200
    assert tail.post("/api/eval/speaker/S0001", json={"action": "confirm", "by": "V"}).status_code == 200
    funnel = TestClient(dashboard.app, client=("100.94.22.28", 50000), headers={"X-Forwarded-For": "203.0.113.9"})
    outside = TestClient(dashboard.app, client=("203.0.113.9", 50000))         # not a Tailscale address
    for c in (funnel, outside):
        assert c.get("/api/me").json()["logged_in"] is False
        for p in locked:
            assert c.get(p).status_code == 401, p
        for p in open_:
            assert c.get(p).status_code == 200, p
        assert c.post("/api/eval/speaker/S0001", json={"action": "reset", "by": "V"}).status_code == 401
    r = outside.post("/login", data={"token": "t0k", "next": "speaker/S0001"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "./speaker/S0001"
    r = outside.post("/login", data={"token": "t0k", "next": "https://evil.example"}, follow_redirects=False)
    assert r.headers["location"] == "./"                                       # no open redirect
    outside.cookies.set(dashboard.COOKIE, "t0k")
    assert outside.get("/api/speakers").status_code == 200
    monkeypatch.setenv("SCRAPE_TAILNET_NO_LOGIN", "0")                        # switch: tailnet must log in too
    assert tail.get("/api/speakers").status_code == 401


def test_worker_count_respects_reserve(mods, monkeypatch):
    config = mods[0]
    monkeypatch.setattr(config, "WORKERS", 0)
    monkeypatch.setattr(config.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(config, "mem_available_gb", lambda: 12.0)
    assert config.worker_count() == 6                       # RAM: (12 - 3) // 1.5 = 6; CPU would allow 9
    monkeypatch.setattr(config, "mem_available_gb", lambda: 3.5)
    assert config.worker_count() == 1                       # never below one
    monkeypatch.setattr(config, "WORKERS", 4)
    assert config.worker_count() == 4                       # SCRAPE_WORKERS wins


def test_segment_compute_then_store(mods, monkeypatch, tmp_path):
    """Workers compute, the main process stores: rows, speech seconds and the voice-print file (fake VAD and ECAPA)."""
    config, db = mods[0], mods[1]
    from scraping import segment
    from shared.io import save_audio
    rng = np.random.default_rng(0)
    fake = lambda wav: [(0, 16000 * 3), (16000 * 4, 16000 * 9)]  # noqa: E731
    monkeypatch.setattr(segment, "speech_regions", fake)
    monkeypatch.setattr(segment, "embed", lambda p: voices(rng, len(p), np.zeros(192)))
    with db.connect() as con:
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('S1-a','S1','u')")
        for k in ("a", "b"):
            (config.DATA_DIR / "raw").mkdir(parents=True, exist_ok=True)
            save_audio(config.DATA_DIR / "raw" / f"{k}.wav", 0.1 * rng.normal(size=16000 * 10).astype(np.float32))
            con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, duration_s,
                           status, wav_path) VALUES (?,?,?,?,?,?,?,?,?)""",
                        (f"youtube:{k}", "S1-a", "S1", "u", "youtube", k, 10, "downloaded", f"raw/{k}.wav"))
        v = con.execute("SELECT * FROM videos WHERE video_key='youtube:a'").fetchone()
        n, speech = segment.store(con, v, *segment.compute(v["wav_path"]))
        assert n == 2 and abs(speech - 8.0) < 1e-6
        assert con.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == 2
        assert (config.EMB_DIR / "youtube_a.npy").exists()


def test_women_rules_gap_and_tags(mods, monkeypatch):
    config, db = mods[0], mods[1]
    from scraping import find_sources as fs
    rng = np.random.default_rng(5)
    host, other = rng.normal(size=192), rng.normal(size=192)
    c = lambda h: fs_unit(voices(rng, 6, h).mean(0))  # noqa: E731
    two_of_three = [{"share": 0.9, "centroid": c(host), "km": [True] * 6, "f0": f0} for f0 in (210.0, 212.0)]
    two_of_three.append({"share": 0.9, "centroid": c(other), "km": [True] * 6, "f0": 215.0})
    assert fs.judge(two_of_three, [])["gender"] == "f"                          # women: 2 of 3 is enough
    men = [{**v, "f0": 120.0} for v in two_of_three]
    assert "main voice" in fs.judge(men, [])["reason"]                          # men: every sample
    # gender gap: 12 men, 0 women -> no more men until women catch up
    config.SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"S{i:04d}-a,S{i:04d},m,https://www.youtube.com/@m{i}/videos,0,,,,,\n" for i in range(1, 13))
    config.SOURCES_CSV.write_text(",".join(fs.COLUMNS) + "\n" + rows, encoding="utf-8")
    with db.connect() as con:
        for i, g in enumerate("mmf"):
            con.execute("""INSERT INTO candidates (channel_id, channel, channel_url, found_by, status, gender, f0_median,
                           khmer_lid, main_share, eligible_hours) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (f"UC{i}", f"c{i}", f"https://www.youtube.com/channel/UC{i}", "q", "accepted", g, 150.0, 1.0,
                         0.9, 10.0))
        fs.add(con, women=50, men=50)
        st = dict(con.execute("SELECT channel_id, status FROM candidates").fetchall())
        assert st == {"UC0": "accepted", "UC1": "accepted", "UC2": "added"}      # men wait, the woman is added
        for i in range(1, 13):
            con.execute("INSERT INTO speakers (speaker_id, gender) VALUES (?, 'm')", (f"S{i:04d}",))
        assert fs.women_behind(con)
    monkeypatch.setattr(fs, "QUERIES", config.DATA_DIR / "q.txt")
    fs.QUERIES.write_text("# c\nKhmer podcast\nf: វ្លុកនារី\nm: x\n", encoding="utf-8")
    assert fs.queries() == ["Khmer podcast", "វ្លុកនារី", "x"] and fs.queries("f") == ["វ្លុកនារី"]


def test_auto_lanes_stop_and_order(mods, monkeypatch):
    """The lanes start, call the right steps, and all stop at the STOP file (steps are faked, no subprocesses)."""
    config, db = mods[0], mods[1]
    from scraping import auto
    calls = []

    def fake_step(con, name, *args, lane="auto", env=None):
        calls.append((lane, name, args, env))
        seen = {c[0] for c in calls}
        probed = any(c[0] == "finder" and c[2][:1] == ("probe",) for c in calls)
        # lanes race: stop only after the finder probed AND the downloader started (on a busy machine the finder can
        # reach its probe before the downloader thread runs at all; 2026-11-05, load 9 of 12)
        if (probed and "downloader" in seen) or len(calls) > 2000:
            auto.STOP.parent.mkdir(parents=True, exist_ok=True)
            auto.STOP.touch()
        return 0
    monkeypatch.setattr(auto, "step", fake_step)
    monkeypatch.setattr(auto, "nap", lambda s: None)
    monkeypatch.setattr(auto.time, "sleep", lambda s: None)
    auto._halt.clear()
    assert auto.lanes(no_asr=True, batch=10) == 0
    lanes = {c[0] for c in calls}
    assert {"finder", "downloader"} <= lanes
    assert [c[1:3] for c in calls[:2]] == [("synthetic", ("build",)), ("synthetic", ("check", "--apply"))]
    probe = [c for c in calls if c[1] == "find_sources" and c[2][0] == "probe"]
    assert probe and probe[0][3] == {"SCRAPE_TORCH_THREADS": "2"}


def test_raw_cap_three_hours(mods, monkeypatch):
    """Hard cap: never more than RAW_MAX_HOURS raw per speaker; a video that would go over is skipped; when nothing
    fits the speaker is finished (enough with >= MIN_HOURS kept, else short)."""
    config, db = mods[0], mods[1]
    monkeypatch.setattr(config, "TARGET_HOURS", 2.0)
    monkeypatch.setattr(config, "RAW_FACTOR", 3.0)
    monkeypatch.setattr(config, "RAW_MAX_HOURS", 3.0)
    monkeypatch.setattr(config, "MIN_HOURS", 1.0)
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender) VALUES ('S1','m')")
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('S1-a','S1','u')")
        for k, dur, st in (("a", 7200, "segmented"), ("b", 5400, "new"), ("c", 1800, "new")):
            con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, duration_s,
                           status, position) VALUES (?,?,?,?,?,?,?,?,0)""", (f"youtube:{k}", "S1-a", "S1", "u", "youtube", k, dur, st))
        con.execute("""INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s, status)
                       VALUES ('x','youtube:a',0,0,4000,4000,'accepted')""")          # 1.11 h kept of 2 h raw
        p = db.progress(con, "S1")
        assert p["budget_h"] == 3.0 and p["fits"] == 1                                # only the 30-min video fits
        assert db.speaker_state(p) == "collecting"
        con.execute("UPDATE videos SET status='segmented' WHERE video_key='youtube:c'")  # now 2.5 h raw
        p = db.progress(con, "S1")
        assert p["fits"] == 0 and db.speaker_state(p) == "enough"                     # 1.5-h video would exceed 3 h


def test_kept_cap_spreads_over_videos(mods):
    db = mods[1]
    segs = [{"video_key": v, "idx": i, "dur_s": 10.0} for v in ("a", "b", "c") for i in range(5)]
    pick = db.spread(segs, 60)                                   # 6 pieces of 10 s
    assert [(s["video_key"], s["idx"]) for s in pick] == [("a", 0), ("a", 1), ("b", 0), ("b", 1), ("c", 0), ("c", 1)]
    assert len(db.spread(segs, 0)) == 15 and db.spread([], 60) == []
    assert len(db.spread(segs[:2], 60)) == 2                     # fewer than the cap: all of them


def test_ai_voice_check(mods):
    """A voice print close to a known TTS voice is rejected (speaker and waiting channel); a far one is kept;
    a channel name with AI/TTS as its own word counts, 'Thai' does not. Fake reference voices, no network."""
    config, db = mods[0], mods[1]
    from scraping import synthetic
    rng = np.random.default_rng(3)
    tts, real = voices(rng, 2, rng.normal(size=192), spread=0.0)[0], fs_unit(rng.normal(size=192))
    synthetic.REF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(synthetic.REF_FILE, names=np.array(["edge-Fake"]), vecs=tts[None])
    synthetic.refs.cache_clear()
    near = fs_unit(tts + 0.05 * rng.normal(size=192))
    assert synthetic.is_ai(near) and synthetic.is_ai(real) is None
    assert synthetic.ai_name("រឿងភាគចិន AI") and synthetic.ai_name("Khmer TTS story")
    assert not synthetic.ai_name("Thai food Khmer") and not synthetic.ai_name(None)
    with db.connect() as con:
        for sid, c in (("S1", near), ("S2", real)):
            con.execute("INSERT INTO speakers (speaker_id, gender, centroid) VALUES (?, 'f', ?)", (sid, c.tobytes()))
        for cid, name, c in (("c1", "Drama", near), ("c2", "Teacher", real), ("c3", "Story AI", real)):
            con.execute("INSERT INTO candidates (channel_id, channel, channel_url, status, centroid) "
                        "VALUES (?, ?, 'u', 'accepted', ?)", (cid, name, c.tobytes()))
        assert {w for w, _ in synthetic.check(con, apply=False)} == {"S1", "Drama", "Story AI"}
        assert con.execute("SELECT COUNT(*) FROM speakers WHERE verified=0").fetchone()[0] == 0   # dry run
        synthetic.check(con, apply=True)
        assert [r[0] for r in con.execute("SELECT speaker_id FROM speakers WHERE verified=0")] == ["S1"]
        st = dict(con.execute("SELECT channel_id, status FROM candidates").fetchall())
        assert st == {"c1": "rejected", "c2": "accepted", "c3": "rejected"}
        n = con.execute("SELECT COUNT(*) FROM events WHERE speaker_id='S1'").fetchone()[0]
        synthetic.check(con, apply=True)                     # second run: S1 is already marked, no new event
        assert con.execute("SELECT COUNT(*) FROM events WHERE speaker_id='S1'").fetchone()[0] == n == 1


@pytest.mark.parametrize("stop_during_segment, link_code", [(True, 0), (False, 1)])
def test_processor_never_drops_before_link(mods, monkeypatch, stop_during_segment, link_code):
    """A speaker is only judged 'short' after a link that finished: pieces cut but not yet linked are 'pending' and
    would count as 0 h (S0024/S0025 were wrongly dropped that way when STOP skipped link)."""
    from scraping import auto
    drops, steps = [], []

    def fake_step(con, name, *args, lane="auto", env=None):
        steps.append(name)
        if name == "segment" and stop_during_segment:
            auto.STOP.parent.mkdir(parents=True, exist_ok=True)
            auto.STOP.touch()
        if name == "link":
            auto._halt.set()                   # one round only
            return link_code
        return 0
    monkeypatch.setattr(auto, "step", fake_step)
    monkeypatch.setattr(auto, "counts", lambda con: {"waiting": 1, "states": {"S1": "short"}})
    monkeypatch.setattr(auto, "drop_short", lambda con, states: drops.append(states))
    auto._halt.clear()
    auto.STOP.unlink(missing_ok=True)
    auto.processor({})
    auto._halt.clear()
    assert drops == [] and "synthetic" not in steps
    assert ("link" in steps) == (not stop_during_segment)


def test_speaker_page_lists_every_judged_clip(mods, monkeypatch):
    """The speaker page: counts per verdict, the 'used' mark is the same pick as transcribe.accepted (KEPT_MAX is
    36 s in the fixture), filters, video filter, paging, and the page itself needs the token."""
    config, db, transcribe = mods[0], mods[1], mods[6]
    monkeypatch.setenv("SCRAPE_DASHBOARD_TOKEN", "t0k")
    from fastapi.testclient import TestClient
    from scraping import dashboard
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender) VALUES ('S0001','m')")
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('S0001-a','S0001','u')")
        for pos, v in enumerate("ab"):
            con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, title, position,
                           duration_s, status) VALUES (?, 'S0001-a', 'S0001', ?, 'youtube', ?, ?, ?, 600, 'segmented')""",
                        (f"youtube:{v}", f"https://www.youtube.com/watch?v={v}", v, f"video {v}", pos))
            for i, stt in enumerate(["accepted"] * 3 + ["other_voice", "pending"]):
                con.execute("""INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s, sim, status)
                               VALUES (?, ?, ?, ?, ?, 10, ?, ?)""",
                            (f"{v}{i}", f"youtube:{v}", i, 20 * i, 20 * i + 10, 0.9 - 0.2 * i, stt))
        want_used = {s["clip_id"] for s in transcribe.accepted(con)}
    c = TestClient(dashboard.app)
    assert c.get("/api/speakers/S0001/detail").status_code == 401
    assert c.get("/speaker/S0001", follow_redirects=False).status_code == 401          # no token: the login form
    c.cookies.set(dashboard.COOKIE, "t0k")
    assert "Speaker clips" in c.get("/speaker/S0001").text
    d = c.get("/api/speakers/S0001/detail").json()
    assert d["counts"]["accepted"]["n"] == 6 and d["counts"]["other_voice"]["n"] == 2 and d["counts"]["pending"]["n"] == 2
    assert d["used"]["n"] == 3 and len(d["videos"]) == 2 and d["videos"][0]["kept"] == 3
    used = c.get("/api/speakers/S0001/all_clips?status=used").json()
    assert {r["clip_id"] for r in used["rows"]} == want_used == {"a0", "a1", "b0"}
    assert c.get("/api/speakers/S0001/all_clips?status=all").json()["total"] == 10
    one = c.get("/api/speakers/S0001/all_clips?status=accepted&video=youtube:b&per=2&page=2").json()
    assert one["total"] == 3 and one["pages"] == 2 and [r["clip_id"] for r in one["rows"]] == ["b2"]
    low = c.get("/api/speakers/S0001/all_clips?status=all&sort=sim_low").json()["rows"]
    assert low[0]["sim"] <= low[-1]["sim"] and low[0]["source_url_at"].endswith("t=80s")
    assert c.get("/api/speakers/S0001/all_clips?status=bogus").status_code == 400
    assert c.get("/api/speakers/S9999/detail").status_code == 404
    with db.connect() as con:
        con.execute("UPDATE speakers SET verified=0 WHERE speaker_id='S0001'")
    d = c.get("/api/speakers/S0001/detail").json()
    assert d["state"] == "rejected" and d["used"]["n"] == 0 and d["counts"]["accepted"]["n"] == 6   # rejected: none used


def _backup_fixture(config, db):
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender, verified) VALUES ('S1','f',NULL), ('S2','m',0)")
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('a','S1','u'), ('b','S2','u2')")
        for key, spk, status in (("youtube:v1", "S1", "segmented"), ("youtube:v2", "S1", "new"),
                                 ("youtube:v3", "S2", "segmented")):
            safe = db.safe_key(key)
            wav, meta = f"raw/youtube/{safe}.wav", f"raw/youtube/{safe}.json"
            con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, status,
                           wav_path, info_path) VALUES (?,?,?,?,?,?,?,?,?)""",
                        (key, "a" if spk == "S1" else "b", spk, "u", "youtube", key[-2:], status, wav, meta))
            for f in (wav, meta, f"emb/{safe}.npy"):
                (config.DATA_DIR / f).parent.mkdir(parents=True, exist_ok=True)
                (config.DATA_DIR / f).write_bytes(b"x")
    (config.DATA_DIR / "dashboard_token").write_text("secret")
    (config.DATA_DIR / "sources.csv").write_text("source_id\n")


def test_backup_r2_copies_only_finished_active_and_hides_keys(mods, monkeypatch, tmp_path):
    config, db, *_ = mods
    _backup_fixture(config, db)
    from scraping import backup_r2
    log = tmp_path / "rclone.log"
    fake = tmp_path / "bin" / "rclone"
    fake.parent.mkdir()
    fake.write_text(f"""#!/bin/sh
echo "ARGS $*" >> {log}
for a in "$@"; do case "$prev" in --files-from-raw) cat "$a" >> {log};; esac; prev="$a"; done
env | grep -c '^RCLONE_CONFIG_KSAR2_SECRET_ACCESS_KEY=topsecret$' >> {log}
""")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{__import__('os').environ['PATH']}")
    for k, v in (("R2_ENDPOINT_URL", "https://acc.r2.cloudflarestorage.com"), ("R2_ACCESS_KEY_ID", "id"),
                 ("R2_SECRET_ACCESS_KEY", "topsecret"), ("R2_BUCKET", "cloud-ai-lab")):
        monkeypatch.setenv(k, v)
    assert backup_r2.run(dry_run=False) == 0
    out = log.read_text()
    assert "raw/youtube/youtube_v1.wav" in out and "emb/youtube_v1.npy" in out and "sources.csv" in out
    assert "v2" not in out.replace("ARGS", "")            # not downloaded yet
    assert "youtube_v3" not in out                        # rejected speaker
    assert "dashboard_token" not in out
    assert "topsecret" not in "".join(l for l in out.splitlines() if l.startswith("ARGS"))   # never on the command line
    assert "\n1\n" in out                                 # ...but handed over through the environment
    assert "copy " in out and "/khmer-speaker-anonymization/datasets/scraped_v1" in out
    assert " sync " not in out and " delete " not in out
    assert "db/scraped.sqlite" in out                     # DB snapshot copied too
    # removal on request: nothing happens without --yes; with --yes only that speaker's files
    log.write_text("")
    assert backup_r2.remove_speaker("S2", yes=False) == 0 and log.read_text() == ""
    assert backup_r2.remove_speaker("S2", yes=True) == 0
    out = log.read_text()
    assert "delete" in out and "youtube_v3.wav" in out and "youtube_v1" not in out
    # missing keys: refuses before calling rclone
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "fake")
    with pytest.raises(SystemExit):
        backup_r2.rclone_env()


def test_auto_refuses_a_second_instance(mods):
    from scraping import auto
    first = auto.single_instance()
    assert first is not None
    assert auto.single_instance() is None                 # a second loop would race the first one's downloads
    first.close()                                         # the process ended: the lock is free again
    again = auto.single_instance()
    assert again is not None
    again.close()


def test_retry_file_errors_leaves_bot_checks_alone(mods, monkeypatch):
    config, db, _, download, *_ = mods
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender) VALUES ('S1','f')")
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('a','S1','u')")
        notes = ["[Errno 2] No such file or directory: '/x/raw/youtube/a.info.json'",
                 "Command '['ffmpeg', '-nostdin']' returned non-zero exit status 254.",
                 "ERROR: Unable to rename file: [Errno 2] No such file or directory",
                 "ERROR: [youtube] zz: Sign in to confirm you’re not a bot"]
        for i, n in enumerate(notes):
            con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, status,
                           status_note, position) VALUES (?,?,?,?,?,?,?,?,?)""",
                        (f"youtube:e{i}", "a", "S1", "u", "youtube", f"e{i}", "error", n, i))
    monkeypatch.setattr(sys, "argv", ["download", "--retry-file-errors", "--dry-run"])
    download.main()
    with db.connect() as con:
        st = dict(con.execute("SELECT video_id, status FROM videos").fetchall())
    assert st == {"e0": "new", "e1": "new", "e2": "new", "e3": "error"}


def test_dashboard_backup_card(mods, monkeypatch):
    config, db = mods[0], mods[1]
    monkeypatch.setenv("SCRAPE_DASHBOARD_TOKEN", "t0k")
    from fastapi.testclient import TestClient
    from scraping import dashboard
    c = TestClient(dashboard.app)
    c.cookies.set(dashboard.COOKIE, "t0k")
    monkeypatch.setattr(dashboard, "_procs", lambda: ["scraping.auto"])
    b = c.get("/api/backup").json()
    assert b["log_found"] is False and b["running"] is False and b["progress"] is None
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "backup.log").write_text(
        "backup: 10 files -> ksar2:x\n"                                   # an older run: its error must not count
        "2026/11/04 02:31:00 ERROR : raw/a.wav: failed\n"
        "backup: 3997 files -> ksar2:cloud-ai-lab/khmer-speaker-anonymization/datasets/scraped_v1\n"
        "2026/11/05 14:51:29 INFO  :   637.465 MiB / 23.969 GiB, 3%, 6.164 MiB/s, ETA 1h4m38s (xfr#1271/3997)\n"
        "2026/11/05 14:51:30 INFO  : emb/youtube_x.npy: Copied (new)\n"
        "2026/11/05 14:52:29 INFO  :     1.346 GiB / 23.969 GiB, 6%, 6.056 MiB/s, ETA 1h3m45s (xfr#1383/3997)\n")
    monkeypatch.setattr(dashboard, "_procs", lambda: ["scraping.auto", "scraping.backup_r2 run"])
    b = c.get("/api/backup").json()
    p = b["progress"]
    assert b["running"] is True and b["files_planned"] == 3997 and b["errors"] == 0
    assert p["percent"] == 6 and abs(p["done_gb"] - 1.445) < 0.01 and abs(p["total_gb"] - 25.736) < 0.01
    assert p["files_done"] == 1383 and p["eta"] == "1h3m45s" and abs(p["speed_mb_s"] - 6.35) < 0.01
    s = c.get("/api/system").json()
    assert s["running_cmds"] == [] and s["loop_running"] is True    # the backup is not shown as a pipeline step
    with db.connect() as con:
        db.say(con, "backup", "R2 backup done: 3997 files + DB snapshot")
    assert c.get("/api/backup").json()["last_done"]["message"].startswith("R2 backup done")
    assert c.get("/api/events", cookies={dashboard.COOKIE: "wrong"}).status_code == 401


def test_dashboard_logs_page(mods, monkeypatch):
    config, db = mods[0], mods[1]
    monkeypatch.setenv("SCRAPE_DASHBOARD_TOKEN", "t0k")
    from fastapi.testclient import TestClient
    from scraping import dashboard
    c = TestClient(dashboard.app)
    assert "token" in c.get("/logs").text and "full logs" not in c.get("/logs").text      # login form first
    assert c.get("/api/logs/auto").status_code == 401
    c.cookies.set(dashboard.COOKIE, "t0k")
    assert "full logs" in c.get("/logs").text
    assert c.get("/api/logs/auto").json()["found"] is False
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "auto.log").write_text(
        "[finder] running: find_sources probe --limit 5\n"
        "/x/torch_audio_backend.py:64: UserWarning: torchaudio._backend.list_audio_backends has been deprecated\n"
        "  available_backends = torchaudio.list_audio_backends()\n"
        "S0012: downloaded https://www.youtube.com/watch?v=a (raw 0.10 / 3.0 h)\n"
        "S0013: ERROR https://www.youtube.com/watch?v=b: Sign in to confirm\n")
    d = c.get("/api/logs/auto").json()
    assert d["found"] and len(d["lines"]) == 3 and not any("UserWarning" in ln for ln in d["lines"])
    assert d["lines"][0].startswith("[finder]")                          # a short file keeps its first line
    assert len(c.get("/api/logs/auto", params={"hide_noise": False}).json()["lines"]) == 5
    assert c.get("/api/logs/auto", params={"q": "s0012"}).json()["lines"] == [
        "S0012: downloaded https://www.youtube.com/watch?v=a (raw 0.10 / 3.0 h)"]
    assert c.get("/api/logs/auto", params={"lines": 1}).json()["lines"][0].startswith("S0013")
    # only the two pipeline logs can be read, nothing else on the disk
    (config.DATA_DIR / "dashboard_token").write_text("t0k")
    for bad in ("dashboard_token", "dashboard", "..%2F..%2Fetc%2Fpasswd", "auto.log"):
        assert c.get(f"/api/logs/{bad}").status_code == 404


def test_asr_pack_and_import_round_trip(mods, monkeypatch):
    """GPU hand-off (asr_pack -> modal_asr -> asr_import) without network or GPU: the 0.70 cut-off is respected before
    link re-judges, pack 0 holds Kali-checked pieces, the FLAC audio equals transcribe.cut, Kali skips packed pieces,
    and the import fills only empty transcripts and never touches human text."""
    import csv
    import io
    import json
    import tarfile

    import soundfile as sf
    config, db, *_, transcribe = mods
    from scraping import asr_import, asr_pack
    monkeypatch.setattr(config, "KEPT_MAX_HOURS", 1.0)
    monkeypatch.setattr(asr_pack, "SMOKE_SIZE", 4)
    monkeypatch.setattr(asr_pack, "SMOKE_CHECK", 1)
    monkeypatch.setattr(asr_pack, "PACK_SIZE", 3)
    assert config.SIM_THRESHOLD == 0.70
    rng = np.random.default_rng(3)
    wav = (0.1 * rng.normal(size=16000 * 60)).astype(np.float32)
    (config.RAW_DIR / "youtube").mkdir(parents=True)
    sf.write(config.RAW_DIR / "youtube" / "youtube_v1.wav", wav, 16000, subtype="PCM_16")
    sims = [0.9, 0.9, 0.62, 0.9, 0.9, 0.9, 0.9, 0.9, 0.69, 0.9, 0.9, 0.9]
    with db.connect() as con:
        con.execute("INSERT INTO speakers (speaker_id, gender) VALUES ('S1','f')")
        con.execute("INSERT INTO sources (source_id, speaker_id, url) VALUES ('a','S1','u')")
        con.execute("""INSERT INTO videos (video_key, source_id, speaker_id, url, platform, video_id, position, status,
                       wav_path) VALUES ('youtube:v1','a','S1','u','youtube','v1',0,'segmented','raw/youtube/youtube_v1.wav')""")
        con.executemany("""INSERT INTO segments (clip_id, video_key, idx, start_s, end_s, dur_s, sim, status, transcript_asr,
                           asr_model, transcript_human) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        [(f"youtube_v1_{i:05d}", "youtube:v1", i, 5.0 * i, 5.0 * i + 4, 4.0, s, "accepted",
                          "kali text" if i == 0 else None, "m" if i == 0 else None, "human" if i == 1 else None)
                         for i, s in enumerate(sims)])
        planned = asr_pack.plan(con)
    ids = [r["clip_id"] for r in planned]
    assert "youtube_v1_00002" not in ids and "youtube_v1_00008" not in ids          # below 0.70
    assert len(ids) == 10 and len(set(ids)) == 10
    smoke = [r for r in planned if r["pack"] == "pack_00000"]
    assert len(smoke) == 4 and [r["clip_id"] for r in smoke if r["check"] == 1] == ["youtube_v1_00000"]
    assert {r["pack"] for r in planned} == {"pack_00000", "pack_00001", "pack_00002"}

    asr_pack.build("t", workers=1, upload=False)
    assert asr_pack.sent_to_modal() == set(ids)
    with tarfile.open(asr_pack.run_dir("t") / "packs" / "pack_00001.tar") as tar:
        m = tar.getmembers()[0]
        got, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
    cid = m.name.removesuffix(".flac")
    seg = next(r for r in planned if r["clip_id"] == cid)
    i = int(cid[-5:])
    want = transcribe.cut(transcribe.load_audio(config.RAW_DIR / "youtube" / "youtube_v1.wav", normalize=False),
                          {"start_s": 5.0 * i, "end_s": 5.0 * i + 4})
    assert sr == 16000 and float(seg["dur_s"]) == 4.0 and len(got) == len(want)
    assert np.abs(got - want).max() < 2e-4                                           # only 16-bit rounding

    out = asr_pack.run_dir("t") / "out"
    out.mkdir()
    for pack in ("pack_00000", "pack_00001"):                                         # pack 2 not finished yet
        with (out / f"{pack}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["clip_id", "transcript_asr"])
            w.writerows([(r["clip_id"], "kali text" if r["check"] else "gpu " + r["clip_id"][-2:])
                         for r in planned if r["pack"] == pack])
        (out / f"{pack}.json").write_text(json.dumps({"audio_s": 16.0, "asr_s": 1.0, "gpu": "NVIDIA L4"}))
    r = asr_import.run_import("t", compare_only=True, download=False)
    assert r["vs_kali"] == {"pieces": 1, "identical": 1, "identical_pct": 100.0, "char_diff_pct": 0.0}
    with db.connect() as con:
        assert con.execute("SELECT COUNT(*) FROM segments WHERE transcript_asr IS NOT NULL").fetchone()[0] == 1
    r = asr_import.run_import("t", compare_only=False, download=False)
    assert r["filled"] == 6 and "run_complete" not in r
    with db.connect() as con:
        seg = {x["clip_id"]: x for x in con.execute("SELECT * FROM segments")}
    assert seg["youtube_v1_00000"]["asr_model"] == "m"                               # Kali's own text kept
    assert seg["youtube_v1_00001"]["transcript_human"] == "human"
    filled = [x for x in seg.values() if (x["asr_model"] or "").endswith("@modal-L4")]
    assert len(filled) == 6 and all(x["transcript_asr"].startswith("gpu ") for x in filled)
    assert asr_pack.sent_to_modal() == set(ids)                                      # pack 2 still waits
    with (out / "pack_00002.csv").open("w", encoding="utf-8") as f:
        f.write("clip_id,transcript_asr\n" + "".join(f"{r['clip_id']},gpu\n" for r in planned if r["pack"] == "pack_00002"))
    (out / "pack_00002.json").write_text(json.dumps({"audio_s": 8.0, "asr_s": 1.0, "gpu": "NVIDIA L4"}))
    r = asr_import.run_import("t", compare_only=False, download=False)
    assert r["filled"] == 3 and r["run_complete"] and asr_pack.sent_to_modal() == set()
    assert asr_import.edit_distance("ក ខ គ", "កខង") == 3 and asr_import.compare([("កខ", "កខ ")])["identical"] == 1
