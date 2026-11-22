"""Run: .venvs/website/bin/python -m pytest website/tests -q"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402
import loader  # noqa: E402


def put(d: Path, name: str, obj):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    r = tmp_path / "results"
    put(r / "original", "system.json", {"id": "original", "name": "Original"})
    put(r / "original", "metrics.json", {"eer_lazy": 3.0, "cer": 10.0, "demo_similarity": {"u1": 0.6},
                                         "demo_similarity_against": "enrollment", "demo_stranger_similarity": 0.25})
    put(r / "a_en_good", "system.json", {"id": "a_en_good", "name": "Good", "track": "A", "rtf": 0.5})
    put(r / "a_en_good", "metrics.json", {"eer_lazy": 40, "cer": 20, "eer_ci95": {"eer_lazy": [38, 42]},
                                          "demo_similarity": {"u1": 0.26, "u2": "bad"}})
    (r / "a_en_good" / "audio").mkdir()
    (r / "a_en_good" / "audio" / "u1.wav").write_bytes(b"RIFF")
    put(r / "b_km_partial", "system.json", {"id": "b_km_partial", "name": "Partial", "track": "B"})
    put(r / "b_km_partial", "metrics.json", {"eer_lazy": 45, "cer": None, "utmos": float("nan")})
    put(r / "b_km_broken", "system.json", "{not json")
    put(r / "a_en_failed", "system.json", {"id": "wrong_id", "name": "Failed", "track": "A", "status": "failed"})
    (r / "empty_dir").mkdir()
    (r / ".hidden").mkdir()
    return r


def test_tolerant_loading(results):
    systems = loader.load_systems(results)
    ids = [s.id for s in systems]
    assert ids[0] == "original"                          # reference first
    assert "empty_dir" not in ids and ".hidden" not in ids
    assert ids.index("a_en_failed") < ids.index("b_km_broken")  # track A before B
    by = {s.id: s for s in systems}
    assert by["b_km_broken"].track == "B"                # inferred from id prefix
    assert any("cannot read system.json" in p for p in by["b_km_broken"].problems)
    assert any("differs from folder name" in p for p in by["a_en_failed"].problems)
    assert by["b_km_partial"].metric("utmos") is None    # NaN → missing
    assert by["a_en_good"].similarity("u2") is None      # non-numeric → missing
    assert by["a_en_good"].ci("eer_lazy") == (38, 42)
    assert by["a_en_good"].audio("u1").name == "u1.wav"
    assert by["a_en_good"].audio("nope") is None


def test_missing_results_dir(tmp_path):
    assert loader.load_systems(tmp_path / "nothing") == []
    data = loader.load(tmp_path / "nothing", demo_csv=tmp_path / "nothing.csv")
    assert data.systems == [] and data.clips == []
    app.leaderboard_df(data, "eer_lazy")                 # must not crash
    assert len(app.scatter(data, "eer_lazy").data) == 0


def test_demo_csv_and_fallbacks(results, tmp_path):
    csv_path = tmp_path / "demo.csv"
    csv_path.write_text("utt_id,speaker,text,path\nu1,s1,ក,\n,s2,skip me,\nu3,s3,ខ," + str(tmp_path / "u3.wav") + "\n",
                        encoding="utf-8")
    (tmp_path / "u3.wav").write_bytes(b"RIFF")
    data = loader.load(results, demo_csv=csv_path)
    assert [c["utt_id"] for c in data.clips] == ["u1", "u3"]
    assert data.original_audio("u3") == tmp_path / "u3.wav"  # no results/original/audio → csv path
    assert data.n_outputs("u1") == 1 and data.n_outputs("u3") == 0
    assert loader.clips_from_audio(data.systems) == [{"utt_id": "u1"}]


def test_leaderboard_sorting(results):
    data = loader.load(results, demo_csv=results / "none.csv")
    df = app.leaderboard_df(data, "eer_lazy")
    assert df["ID"].iloc[0] == "original"                # reference pinned on top
    assert list(df["ID"].iloc[1:3]) == ["b_km_partial", "a_en_good"]  # 45 > 40, higher EER first
    assert df["ID"].iloc[-1] in ("b_km_broken", "a_en_failed")        # missing values last
    df = app.leaderboard_df(data, "cer")
    assert df["ID"].iloc[1] == "a_en_good"               # only system with a CER, lower first
    assert "40.0 [38.0–42.0]" in app.leaderboard_df(data, "eer_lazy").values


def test_scatter_skips_partial(results):
    data = loader.load(results, demo_csv=results / "none.csv")
    fig = app.scatter(data, "eer_lazy")
    plotted = [t for trace in fig.data for t in trace.text]
    assert sorted(plotted) == ["a_en_good", "original"]
    assert "b_km_partial" in app.scatter_note(data, "eer_lazy")


def test_verdict_matches_demo(results):
    data = loader.load(results, demo_csv=results / "none.csv")
    # leakage = (0.26 - 0.25) / (0.6 - 0.25) ≈ 3% → stranger
    assert app.verdict(0.26, "u1", data).startswith("✅")
    assert app.verdict(0.55, "u1", data).startswith("❌")
    assert app.verdict(0.3, "unknown_clip", data) == ""


def test_app_builds_on_mock():
    data = loader.load(loader.MOCK_RESULTS)
    assert data.is_mock and data.reference is not None
    assert len(data.clips) == 4
    app.build(data)
    if not any(loader.MOCK_RESULTS.glob("*/audio/*.wav")):   # e.g. a cloud checkout without the Mac's notebooks/examples/first_week_demo/outputs/
        pytest.skip("mock audio not built: website/mock_results/*/audio/*.wav are gitignored and made by make_mock.py "
                    "from notebooks/examples/first_week_demo/outputs/ (local-only, not in this checkout); only the audio count is skipped")
    assert all(data.n_outputs(c["utt_id"]) == 2 for c in data.clips)


# ------------------------------------------------------------------ W3 / W4 / W6

def test_system_cards_escape_and_pending(results):
    data = loader.load(results, demo_csv=results / "none.csv")
    put(results / "a_en_good", "system.json", {"id": "a_en_good", "name": "<script>x</script>", "track": "A",
                                               "source": {"code": "javascript:alert(1)", "paper": "https://ok"}})
    data = loader.load(results, demo_csv=results / "none.csv")
    html_out = app.systems_html(data, "All")
    assert "<script>x" not in html_out and "&lt;script&gt;" in html_out
    assert 'href="javascript' not in html_out and 'href="https://ok"' in html_out
    assert "cannot read system.json" in html_out            # a real problem is shown
    assert "Evaluation pending" in app.systems_html(data, "Track B")  # missing metrics only → neutral note
    assert app.systems_html(data, "Track B").count('class="card"') == 2


def test_live_discovery_reports_broken_entrypoints(tmp_path):
    import live
    r = tmp_path / "results"
    (tmp_path / "sys").mkdir()
    (tmp_path / "sys" / "good.py").write_text(
        "import shutil\ndef anonymize(i, o, **kw):\n    shutil.copy(i, o)\n    return {'k': 1}\n")
    put(r / "a_good", "system.json", {"name": "G", "live_demo": True, "entrypoint": "sys/good.py:anonymize"})
    put(r / "a_missing", "system.json", {"name": "M", "live_demo": True, "entrypoint": "sys/nope.py:anonymize"})
    put(r / "a_escape", "system.json", {"name": "E", "live_demo": True, "entrypoint": "../../etc/x.py:f"})
    put(r / "a_off", "system.json", {"name": "O", "live_demo": False, "entrypoint": "sys/good.py:anonymize"})
    lives = {lv.system.id: lv for lv in live.discover(loader.load(r, demo_csv=r / "x.csv"), root=tmp_path)}
    assert set(lives) == {"a_good", "a_missing", "a_escape"}
    assert lives["a_good"].ok
    assert "not found" in lives["a_missing"].error and "outside" in lives["a_escape"].error


def test_live_input_validation(tmp_path):
    import numpy as np
    import soundfile as sf
    import live
    sf.write(tmp_path / "short.wav", 0.3 * np.sin(np.arange(4000) / 10).astype("float32"), 16000)
    sf.write(tmp_path / "silent.wav", np.zeros(48000 * 2, dtype="float32"), 48000)
    sf.write(tmp_path / "long.wav", 0.1 * np.ones(44100 * 40, dtype="float32"), 44100)
    with pytest.raises(ValueError, match="at least"):
        live.prepare_input(str(tmp_path / "short.wav"))
    with pytest.raises(ValueError, match="silent"):
        live.prepare_input(str(tmp_path / "silent.wav"))
    out, secs, cut = live.prepare_input(str(tmp_path / "long.wav"))
    assert cut and secs == live.MAX_SECONDS and sf.info(str(out)).samplerate == 16000


def test_build_copies_only_demo_audio_and_refuses_unlicensed(results, tmp_path, monkeypatch):
    import build_space
    for s in ("original", "a_en_good"):
        (results / s / "audio").mkdir(exist_ok=True)
        for u in ("u1", "u2", "eval_only"):
            (results / s / "audio" / f"{u}.wav").write_bytes(b"RIFF")
    csv_path = tmp_path / "demo_v1.csv"
    csv_path.write_text("utt_id,speaker,dataset,text,path\nu1,s1,slr42,ក,data/x.wav\nu2,s2,iany,ខ,data/y.wav\n",
                        encoding="utf-8")
    monkeypatch.setattr(build_space.loader, "REAL_RESULTS", results)
    monkeypatch.setattr(build_space.loader, "REAL_DEMO_SET", csv_path)
    monkeypatch.setattr(build_space, "OUT", tmp_path / "space")
    info = build_space.build()
    out = tmp_path / "space"
    assert sorted(p.name for p in (out / "results" / "a_en_good" / "audio").iterdir()) == ["u1.wav", "u2.wav"]
    assert info["systems"]["original"] == 2
    published_csv = (out / "shared" / "sets" / "demo_v1.csv").read_text()
    assert "data/x.wav" not in published_csv and "u1,s1,slr42" in published_csv  # local paths blanked, rows kept
    assert (out / "SPACE_BUILD.json").is_file() and "sdk: gradio" in (out / "README.md").read_text()

    csv_path.write_text("utt_id,speaker,dataset,text,path\nu1,s1,own_recordings,ក,\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not cleared for publishing"):
        build_space.build()


# ------------------------------------------------------------------ W8: full lab (subprocess per venv)

FAKE_SYSTEM = '''
import os, shutil, time
def anonymize(in_wav, out_wav, mode="copy", utt=None):
    if mode == "sleep":
        time.sleep(30)
    if mode == "crash":
        os._exit(3)
    if mode == "fail":
        raise ValueError("bad input")
    shutil.copy(in_wav, out_wav)
    return {"pid": os.getpid(), "gender": (utt or {}).get("gender"), "mode": mode}
'''


@pytest.fixture
def lab_root(tmp_path):
    """A fake project: systems/fake/anonymize.py, .venvs/fake → this Python, results for 5 systems."""
    root = tmp_path / "proj"
    (root / "systems" / "fake").mkdir(parents=True)
    (root / "systems" / "fake" / "anonymize.py").write_text(FAKE_SYSTEM)
    (root / ".venvs" / "fake" / "bin").mkdir(parents=True)
    (root / ".venvs" / "fake" / "bin" / "python").symlink_to(sys.executable)
    r = root / "results"
    ep = "systems/fake/anonymize.py:anonymize"
    put(r / "original", "system.json", {"name": "Original", "entrypoint": "shared/eval/identity.py:anonymize"})
    put(r / "b_fake", "system.json", {"name": "Fake", "track": "B", "entrypoint": ep, "rtf": 0.1})
    put(r / "b_fake_variant", "system.json", {"name": "Variant", "track": "B", "entrypoint": ep,
                                              "params": {"run_params": {"mode": "copy"}}})
    put(r / "b_fake_bad", "system.json", {"name": "Bad", "track": "B", "entrypoint": ep,
                                          "params": {"run_params": {"nope": 1}}})
    put(r / "a_novenv", "system.json", {"name": "NoVenv", "track": "A", "entrypoint": "systems/other/anonymize.py:x"})
    (root / "systems" / "other").mkdir()
    (root / "systems" / "other" / "anonymize.py").write_text("def x(i, o): pass\n")
    return root


def _clip(tmp_path):
    import numpy as np
    import soundfile as sf
    p = tmp_path / "in.wav"
    sf.write(p, 0.3 * np.sin(np.arange(32000) / 8).astype("float32"), 16000)
    return p


def test_lab_discovery(lab_root):
    import lab
    lb = lab.Lab(loader.load(lab_root / "results", demo_csv=lab_root / "x.csv"), root=lab_root)
    by = {ls.system.id: ls for ls in lb.systems}
    assert "original" not in by                                   # reference is never "run"
    assert by["b_fake"].ok and by["b_fake_variant"].ok            # variant finds the venv via the code folder
    assert by["b_fake"].key == by["b_fake_variant"].key           # → they share one worker
    assert not by["a_novenv"].ok and "no venv" in by["a_novenv"].reason
    assert by["b_fake_variant"].run_params == {"mode": "copy"}
    lb.shutdown()


def test_lab_runs_jobs_in_worker_subprocesses(lab_root, tmp_path, monkeypatch):
    import lab
    lb = lab.Lab(loader.load(lab_root / "results", demo_csv=lab_root / "x.csv"), root=lab_root)
    clip = _clip(tmp_path)
    r1 = lb.run(lb.by_id("b_fake"), clip, gender="female")
    r2 = lb.run(lb.by_id("b_fake_variant"), clip)
    assert r1["output"].is_file() and r1["cold"] and not r2["cold"]
    assert r1["params"]["pid"] == r2["params"]["pid"] != os.getpid()   # same long-lived worker, not this process
    assert r1["params"]["gender"] == "female" and r2["params"]["gender"] is None
    assert lb.is_warm(lb.by_id("b_fake")) and lb.estimate(lb.by_id("b_fake"), 10) < 5

    with pytest.raises(RuntimeError, match="not accepted"):          # wrong run_params → clear error
        lb.run(lb.by_id("b_fake_bad"), clip)
    with pytest.raises(RuntimeError, match="not available"):
        lb.run(lb.by_id("a_novenv"), clip)

    (lab_root / ".gpu.lock").write_text("AGENT-B: big job")
    with pytest.raises(lab.LabBusy, match="AGENT-B"):
        lb.run(lb.by_id("b_fake"), clip)
    monkeypatch.setattr(lab, "IGNORE_LOCK", True)
    assert lb.run(lb.by_id("b_fake"), clip)["output"].is_file()
    lb.shutdown()


def test_lab_timeout_and_crash_recover(lab_root, tmp_path, monkeypatch):
    import lab
    put(lab_root / "results" / "b_fake_sleep", "system.json", {
        "name": "Sleep", "track": "B", "entrypoint": "systems/fake/anonymize.py:anonymize",
        "params": {"run_params": {"mode": "sleep"}}})
    put(lab_root / "results" / "b_fake_crash", "system.json", {
        "name": "Crash", "track": "B", "entrypoint": "systems/fake/anonymize.py:anonymize",
        "params": {"run_params": {"mode": "crash"}}})
    lb = lab.Lab(loader.load(lab_root / "results", demo_csv=lab_root / "x.csv"), root=lab_root)
    clip = _clip(tmp_path)
    lb.run(lb.by_id("b_fake"), clip)                                   # warm the shared worker
    monkeypatch.setattr(lab, "JOB_TIMEOUT", 2)
    with pytest.raises(TimeoutError):
        lb.run(lb.by_id("b_fake_sleep"), clip)
    assert lb.run(lb.by_id("b_fake"), clip)["cold"]                   # killed worker is restarted
    # 2 s was only for the sleep case: on a busy shared CPU (cloud VM 2026-10-03) the crash job once took > 2 s to
    # report and failed with TimeoutError instead of "crashed". A crash is still detected within 30 s.
    monkeypatch.setattr(lab, "JOB_TIMEOUT", 30)
    with pytest.raises(RuntimeError, match="crashed"):
        lb.run(lb.by_id("b_fake_crash"), clip)
    assert lb.run(lb.by_id("b_fake"), clip)["output"].is_file()
    lb.shutdown()


def test_scatter_labels_avoid_each_other():
    """A crowded cluster (17 systems, like the expected final set): no two label boxes may overlap, and labels next
    to their point are preferred when there is room."""
    import random
    rng = random.Random(1)
    pts = [("b_km_knnvc_kmpool", 24.4, 46.7, (44.2, 48.9)), ("b_km_knnvc_kmpool_samegender", 24.5, 42.8, (40.0, 46.2)),
           ("a_en_knnvc", 27.6, 43.3, (40.2, 45.8)), ("b_en_knnvc_samegender", 29.0, 40.9, (38.8, 43.7)),
           ("a_zh_salt", 30.9, 39.4, (37.0, 43.0)), ("b_km_asr_tts", 31.2, 49.8, (47.2, 52.4)),
           ("original", 7.6, 2.1, (1.3, 3.2)), ("a_en_mcadams", 38.4, 20.9, (18.2, 23.9)),
           ("a_en_private_knnvc", 113.6, 48.4, (45.8, 51.2))]
    for sid in ("a_en_sslsas", "a_zh_seedvc_v2anon", "a_zh_seedvc", "b_km_private_knnvc", "b_km_private_knnvc_enpred",
                "b_en_sslsas", "b_km_sslsas_kmpool", "b_km_sslsas_multilan_kmpool"):
        y = rng.uniform(38, 49)
        pts.append((sid, rng.uniform(20, 36), y, (y - 2.5, y + 2.5)))
    x_max, sx, sy = 125.0, app.PLOT_W / 125.0, app.PLOT_H / app.Y_MAX
    spots = app.label_positions(pts, x_max)
    assert set(spots) == {p[0] for p in pts}
    boxes = [app._label_box(sid, x * sx + spots[sid][0], y * sy + spots[sid][1]) for sid, x, y, _ in pts]
    assert all(app._overlap(a, b) == 0 for i, a in enumerate(boxes) for b in boxes[i + 1:])
    assert all(0 <= b[0] and b[2] <= app.PLOT_W and 0 <= b[1] and b[3] <= app.PLOT_H for b in boxes)
    assert not spots["a_en_mcadams"][2] and not spots["original"][2]     # isolated points: label right next to them


def test_scatter_off_scale_and_partial_semi(results):
    """A CER outlier is drawn at the edge with its true value; partial eer_semi and running systems are explained,
    not reported as data problems."""
    put(results / "a_en_far", "system.json", {"id": "a_en_far", "name": "Far", "track": "A"})
    put(results / "a_en_far", "metrics.json", {"eer_lazy": 48, "cer": 114.0, "eer_semi": 20})
    put(results / "b_km_running", "system.json", {"id": "b_km_running", "name": "Running", "track": "B",
                                                  "status": "running"})
    data = loader.load(results, demo_csv=results / "none.csv")
    fig = app.scatter(data, "eer_lazy")
    x_max = fig.layout.xaxis.range[1]
    assert x_max < 60                                                  # outlier does not stretch the axis
    far = next(t for t in fig.data if "a_en_far" in t.text)
    i = list(far.text).index("a_en_far")
    assert far.x[i] < x_max and far.customdata[i][2] == 114.0           # drawn inside, true CER in hover
    assert any(a.text == "a_en_far → CER 114%" for a in fig.layout.annotations)
    note = app.scatter_note(data, "eer_semi")
    assert "No semi-informed EER yet: " in note and "a_en_good" in note and "Evaluation pending: b_km_running." in note
    assert "Failed, no numbers (see Systems): a_en_failed." in note
    assert "Unreadable results (see Data problems): b_km_broken." in note
    assert "a_en_far" not in note.split("No semi-informed EER yet: ")[1].split(".")[0]
    probs = app.problems_md(data)
    assert "b_km_running" not in probs.split("Evaluation pending")[0] and "Evaluation pending" in probs
    assert "b_km_broken" in probs                                      # real problems are still listed
    empty = app.scatter(loader.load(results / "none", demo_csv=results / "none.csv"), "eer_semi")
    assert "No system has a semi-informed EER yet" in empty.layout.annotations[-1].text


# ------------------------------------------------------------------ what lands next (cloud check 2026-10-03)

def add_sanity(r: Path, summary=None):
    """results/a_sanity_libri/ exactly as systems/a_common/sanity_libri.py + `run.py --out` write it (A11)."""
    sl = r / loader.SANITY_DIR
    put(sl, "summary.json", summary if summary is not None else
        {"original": {"eer_ignorant": 1.5, "eer_lazy": 1.5, "wer": 3.0, "wer_original": 3.0},
         "a_en_good": {"eer_ignorant": 30.0, "eer_lazy": 12.0, "wer": 8.5, "wer_original": 3.0}})
    put(sl / "original", "sanity_metrics.json", {"eer_ci95": {"eer_ignorant": [1.0, 2.0], "eer_lazy": [1.0, 2.0]}})
    put(sl / "original", "sanity_cache_ecapa.json", {"libri_1": [0.1]})
    for sid in ("a_en_good", "a_en_other"):            # a_en_other: run done, not scored yet (partial summary)
        put(sl / sid, "system.json", {"id": sid, "name": "copy of the Khmer card", "track": "A", "status": "done"})
        put(sl / sid, "run_log.json", [{"utt_id": "libri_1"}])
        (sl / sid / "eval_audio").mkdir()
        (sl / sid / "eval_audio" / "libri_1.wav").write_bytes(b"RIFF")
    put(sl / "a_en_good", "sanity_metrics.json", {"eer_ci95": {"eer_ignorant": [27.0, 33.0], "eer_lazy": None}})


def test_sanity_folder_and_stray_files_are_not_systems(results):
    before = loader.load(results, demo_csv=results / "none.csv")
    add_sanity(results)
    put(results, "README.md", "stray file")                    # stray files / folders anywhere in results/
    put(results / "logs", "b3_runs.log", "x")
    put(results / "original", "eval_log.txt", "x")
    put(results / "a_en_good" / "eval_cache", "features.json", {})
    put(results / "a_en_good" / "audio", "notes.txt", "x")
    put(results / "a_sanity_vctk", "system.json", {"id": "a_sanity_vctk"})   # any "sanity" folder, even with a card
    data = loader.load(results, demo_csv=results / "none.csv")
    ids = [s.id for s in data.systems]
    assert ids == [s.id for s in before.systems] and loader.SANITY_DIR not in ids and "logs" not in ids
    assert "a_sanity_vctk" not in ids
    assert loader.SANITY_DIR not in app.problems_md(data) and app.problems_md(data) == app.problems_md(before)
    assert app.leaderboard_df(data, "eer_lazy").equals(app.leaderboard_df(before, "eer_lazy"))
    assert loader.clips_from_audio(data.systems) == [{"utt_id": "u1"}]
    rows = {r["id"]: r for r in data.sanity["rows"]}
    assert list(rows) == ["original", "a_en_good"] and data.sanity["error"] is None
    assert rows["a_en_good"]["eer_lazy"] == 12.0 and rows["a_en_good"]["ci"] == {"eer_ignorant": (27.0, 33.0),
                                                                                 "eer_lazy": None}
    md = app.sanity_md(data)
    assert "Not a Khmer result" in md and "| Good | 30.0<br><small>[27.0–33.0]</small> | 12.0 | 8.5<br><small>+5.5</small> |" in md
    assert ("| Original | 1.5<br><small>[1.0–2.0]</small> | 1.5<br><small>[1.0–2.0]</small> | 3.0 |\n" in md)
    app.build(data)
    assert app.sanity_md(before) == "" and before.sanity is None   # nothing scored yet → no note at all
    put(results / loader.SANITY_DIR, "summary.json", "{broken")
    broken = loader.load(results, demo_csv=results / "none.csv")
    assert broken.sanity["rows"] == [] and "cannot read summary.json" in app.sanity_md(broken)
    assert [s.id for s in broken.systems] == ids


def test_unfinished_runs_are_pending_not_problems(results):
    """Runners write system.json (and run_log.json) only at the end; mid-run a folder has outputs only."""
    for u in ("u1", "u2"):
        put(results / "a_zh_midrun" / "audio", f"{u}.wav", "RIFF")
    put(results / "a_zh_evalonly" / "eval_audio", "x.wav", "RIFF")
    put(results / "b_km_batchdone", "run_log.json", {"system": "b_km_batchdone", "sets": {}})
    put(results / "b_km_carded", "system.json", {"id": "b_km_carded", "name": "Carded", "track": "B", "status": "done"})
    put(results / "b_km_carded", "run_log.json", {"system": "b_km_carded", "sets": {}})
    put(results / "b_km_nocard", "metrics.json", {"eer_lazy": 40, "cer": 30})   # evaluated without a card: a problem
    data = loader.load(results, demo_csv=results / "none.csv")
    by = {s.id: s for s in data.systems}
    assert {sid: by[sid].pending for sid in ("a_zh_midrun", "a_zh_evalonly", "b_km_batchdone", "b_km_carded",
                                             "b_km_nocard", "a_en_failed", "b_km_broken", "a_en_good")} == {
        "a_zh_midrun": "run", "a_zh_evalonly": "run", "b_km_batchdone": "run", "b_km_carded": "evaluation",
        "b_km_nocard": "", "a_en_failed": "", "b_km_broken": "", "a_en_good": ""}
    assert by["a_zh_midrun"].status == "in progress" and by["a_zh_midrun"].audio("u1") is not None
    ids = [s.id for s in data.systems]
    assert ids.index("a_zh_midrun") > ids.index("a_en_good") and ids.index("a_zh_midrun") < ids.index("b_km_carded")
    probs = app.problems_md(data)
    real, _, rest = probs.partition("Evaluation pending")
    assert "a_zh_midrun" not in real and "b_km_batchdone" not in real and "b_km_carded" not in real
    assert "**b_km_nocard**: missing system.json" in real and "**b_km_broken**" in real
    assert "b_km_carded" in rest.split(app.RUN_NOT_FINISHED)[0]
    assert "a_zh_evalonly, a_zh_midrun" in rest.split(app.RUN_NOT_FINISHED)[1]
    note = app.scatter_note(data, "eer_lazy")
    assert f"{app.RUN_NOT_FINISHED}: a_zh_evalonly, a_zh_midrun, b_km_batchdone." in note
    assert "a_zh_midrun" not in note.split("Unreadable results")[-1] and "b_km_broken" in note.split("Unreadable")[-1]
    card = app.systems_html(data, "Track A")
    assert "Run not finished" in card and "missing system.json" not in card
    assert data.n_outputs("u1") == 2                                  # partial outputs can already be heard
    app.build(data)


def test_partial_semi_in_attacker_format(results):
    """eer_semi as shared/eval/attacker.py adds it: value + eer_ci95.eer_semi + details.<split>.asv.semi."""
    for sid, semi, ci in (("original", 2.4, [1.6, 3.5]), ("a_en_good", 21.0, [18.0, 24.5])):
        m = json.loads((results / sid / "metrics.json").read_text())
        m["eer_semi"] = semi
        m.setdefault("eer_ci95", {})["eer_semi"] = ci
        m.setdefault("details", {}).setdefault("test", {}).setdefault("asv", {})["semi"] = {"eer": semi, "ci95": ci}
        put(results / sid, "metrics.json", m)
    data = loader.load(results, demo_csv=results / "none.csv")
    df = app.leaderboard_df(data, "eer_semi")
    assert list(df["ID"].iloc[:2]) == ["original", "a_en_good"]
    assert df["EER semi-informed (%)"].iloc[1] == "21.0 [18.0–24.5]" and set(df["EER semi-informed (%)"].iloc[2:]) == {"—"}
    assert sorted(t for tr in app.scatter(data, "eer_semi").data for t in tr.text) == ["a_en_good", "original"]
    assert "No semi-informed EER yet: b_km_partial." in app.scatter_note(data, "eer_semi")
    assert sorted(t for tr in app.scatter(data, "eer_lazy").data for t in tr.text) == ["a_en_good", "original"]


def test_build_leaves_out_unfinished_runs_and_copies_sanity_numbers(results, tmp_path, monkeypatch):
    import build_space
    add_sanity(results)
    for s in ("original", "a_en_good", "a_zh_midrun"):
        put(results / s / "audio", "u1.wav", "RIFF")
    csv_path = tmp_path / "demo_v1.csv"
    csv_path.write_text("utt_id,speaker,dataset,text,path\nu1,s1,slr42,ក,data/x.wav\n", encoding="utf-8")
    monkeypatch.setattr(build_space.loader, "REAL_RESULTS", results)
    monkeypatch.setattr(build_space.loader, "REAL_DEMO_SET", csv_path)
    monkeypatch.setattr(build_space, "OUT", tmp_path / "space")
    info = build_space.build()
    out = tmp_path / "space" / "results"
    assert "a_zh_midrun" not in info["systems"] and not (out / "a_zh_midrun").exists()
    assert "a_zh_midrun" not in (tmp_path / "space" / "LICENSES.md").read_text()
    sanity = sorted(str(p.relative_to(out)) for p in (out / loader.SANITY_DIR).rglob("*") if p.is_file())
    assert sanity == ["a_sanity_libri/a_en_good/sanity_metrics.json", "a_sanity_libri/original/sanity_metrics.json",
                      "a_sanity_libri/summary.json"]                  # numbers only: no audio, caches, cards
    built = loader.load(out, demo_csv=csv_path)
    assert built.sanity["rows"] == loader.load(results, demo_csv=csv_path).sanity["rows"]
    assert loader.SANITY_DIR not in [s.id for s in built.systems]


def test_leaderboard_columns_match_widths(results, tmp_path):
    """Fixed column widths (phone layout) are given by position: they must line up with the table's columns."""
    data = loader.load(results, demo_csv=results / "none.csv")
    for key in ("eer_lazy", "cer", None):
        assert list(app.leaderboard_df(data, key).columns) == list(app.LB_WIDTHS)
    empty = app.leaderboard_df(loader.load(tmp_path / "nothing", demo_csv=tmp_path / "x.csv"), "eer_lazy")
    assert empty.empty and list(empty.columns) == list(app.LB_WIDTHS)
    cols = list(app.LB_WIDTHS)
    assert max(cols.index(label) for _, label, _ in loader.METRICS) < cols.index("Track")   # metrics first


def test_line_note_avoids_markers(results):
    """The "50% = attacker is guessing" note stays centred unless markers / error bars crowd the centre of the line."""
    data = loader.load(results, demo_csv=results / "none.csv")
    note = next(s.label for s in app.scatter(data, "eer_lazy").layout.shapes if "guessing" in (s.label.text or ""))
    assert note.textposition == "middle"
    for i, cer in enumerate((9.0, 11.0, 13.0, 15.0)):     # x_max ≈ 23.6: the centred note spans CER ≈ 7.9–15.7
        put(results / f"b_km_near{i}", "system.json", {"name": f"Near {i}", "track": "B"})
        put(results / f"b_km_near{i}", "metrics.json", {"eer_lazy": 49.5, "cer": cer, "eer_ci95": {"eer_lazy": [47, 52]}})
    data = loader.load(results, demo_csv=results / "none.csv")
    note = next(s.label for s in app.scatter(data, "eer_lazy").layout.shapes if "guessing" in (s.label.text or ""))
    assert note.textposition in ("start", "end")


def test_source_with_several_urls_gives_one_link_each(results):
    """system.json `source` values can hold several URLs and notes (b_km_asr_tts: "https://a + https://b")."""
    put(results / "b_km_partial", "system.json", {"id": "b_km_partial", "name": "Partial", "track": "B", "source": {
        "paper": "https://arxiv.org/abs/2305.13516 (MMS)", "code": "https://hf.co/a/asr + https://hf.co/b/tts",
        "weights": None, "data": "shared/eval/identity.py"}})
    data = loader.load(results, demo_csv=results / "none.csv")
    assert app.source_links(data.by_id("b_km_partial").card["source"]) == [
        ("paper", "https://arxiv.org/abs/2305.13516"), ("code", "https://hf.co/a/asr"), ("code 2", "https://hf.co/b/tts")]
    card = app.systems_html(data, "Track B")
    assert 'href="https://hf.co/a/asr"' in card and 'href="https://hf.co/b/tts"' in card and " + https" not in card
    assert "<code>shared/eval/identity.py</code>" in card                     # repo paths stay plain code
    about = app.about_md(data)
    assert "[code](https://hf.co/a/asr) · [code 2](https://hf.co/b/tts)" in about and "(MMS)" not in about


def test_point_labels_stay_off_the_50_percent_line(tmp_path):
    """Real layout of 2026-10-03 (9 systems): the ASR→TTS point sits at EER 49.8, right on the dotted 50% line.
    No label may be drawn across that line (it looks struck through)."""
    r = tmp_path / "results"
    pts = [("original", 7.6, 2.1, (1.3, 3.2)), ("b_km_asr_tts", 31.2, 49.8, (47.2, 52.4)),
           ("a_en_private_knnvc", 113.6, 48.4, (45.8, 51.2)), ("b_km_knnvc_kmpool", 24.4, 46.7, (44.2, 48.9)),
           ("a_en_knnvc", 27.6, 43.3, (40.2, 45.8)), ("b_km_knnvc_kmpool_samegender", 24.6, 42.8, (40.0, 46.2)),
           ("b_en_knnvc_samegender", 29.1, 40.9, (38.8, 43.7)), ("a_zh_salt", 30.8, 39.4, (37.0, 43.0)),
           ("a_en_mcadams", 38.4, 20.9, (18.2, 23.9)), ("a_en_sslsas", 29.6, 12.9, (10.7, 15.1))]
    for sid, cer, eer, ci in pts:
        put(r / sid, "system.json", {"id": sid, "name": sid})
        put(r / sid, "metrics.json", {"eer_lazy": eer, "cer": cer, "eer_ci95": {"eer_lazy": list(ci)}})
    fig = app.scatter(loader.load(r, demo_csv=r / "x.csv"), "eer_lazy")
    sx, sy = app.PLOT_W / fig.layout.xaxis.range[1], app.PLOT_H / app.Y_MAX
    labels = [a for a in fig.layout.annotations if a.text and a.text.split(" ")[0] in {p[0] for p in pts}]
    assert len(labels) == len(pts)
    for a in labels:
        cx, cy = (a.x * sx + a.ax, a.y * sy - a.ay) if a.showarrow else (a.x * sx + a.xshift, a.y * sy + a.yshift)
        box = app._label_box(a.text, cx, cy)
        assert not box[1] < 50 * sy < box[3], a.text
