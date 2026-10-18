"""B5 tests on synthetic audio (no data/, no results/ writes). Run in the B5 venv:

    .venvs/b_km_mcadams_tuned/bin/python -m pytest systems/b_km_mcadams_tuned/tests -q
"""

import importlib.util
import json
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b5 = _load(HERE / "anonymize.py", "b5_anonymize_test")
sweep = _load(HERE / "sweep.py", "b5_sweep_test")
a1 = b5.a1()


def _voice(sr=16000, dur=1.5, f0=140.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * dur)) / sr
    x = sum(np.exp(-(((k * f0) - 700) / 400) ** 2) * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6))
            for k in range(1, 40))
    x = x * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)) + 0.005 * rng.standard_normal(t.size)
    return (0.4 * x / np.abs(x).max()).astype(np.float32)


@pytest.fixture
def clip(tmp_path):
    p = tmp_path / "in.wav"
    sf.write(p, _voice(), 16000, subtype="PCM_16")
    return p


# ------------------------------------------------------------------ anonymize() I/O + equivalence with A1

def test_any_rate_and_channels_to_16k_mono(tmp_path):
    x = _voice(sr=44100)
    src = tmp_path / "st.wav"
    sf.write(src, np.stack([x, 0.5 * x], axis=1), 44100)
    ret = b5.anonymize(str(src), str(tmp_path / "o.wav"), alpha_low=0.8, alpha_high=0.8)
    y, sr = sf.read(tmp_path / "o.wav", dtype="float32")
    info = sf.info(str(tmp_path / "o.wav"))
    assert (sr, y.ndim, info.subtype) == (16000, 1, "PCM_16")
    assert len(y) == ceil(len(x) * 16000 / 44100) and np.isfinite(y).all()
    assert np.abs(y).max() == pytest.approx(0.95, abs=1e-3)          # A1's peak normalization
    assert ret == {"mcadams": 0.8}


def test_a1_range_reproduces_a1_bit_exactly(clip, tmp_path):
    utt = {"utt_id": "iany_046e9e11_07b87ad4", "speaker": "iany-s-046e9e11"}
    r5 = b5.anonymize(str(clip), str(tmp_path / "b5.wav"), utt=utt)               # defaults = U(0.5, 0.9)
    r1 = a1.anonymize(str(clip), str(tmp_path / "a1.wav"), utt_id=utt["utt_id"])
    assert r5 == r1
    assert (tmp_path / "b5.wav").read_bytes() == (tmp_path / "a1.wav").read_bytes()


def test_fixed_alpha_equals_a1_with_that_alpha(clip, tmp_path):
    r = b5.anonymize(str(clip), str(tmp_path / "b5.wav"), alpha_low=0.85, alpha_high=0.85, utt={"utt_id": "x"})
    a1.anonymize(str(clip), str(tmp_path / "a1.wav"), mcadams=0.85)
    assert r == {"mcadams": 0.85}
    assert (tmp_path / "b5.wav").read_bytes() == (tmp_path / "a1.wav").read_bytes()


def test_common_random_numbers_across_ranges():
    for uid in ("a", "slr42_7548_0018883571", "iany_x_y"):
        u = (b5.pick_alpha(0.5, 0.9, uid) - 0.5) / 0.4            # the utterance's uniform variate (A1 draw)
        assert 0 <= u < 1
        assert b5.pick_alpha(0.75, 0.85, uid) == pytest.approx(0.75 + 0.10 * u, abs=1e-12)
        assert b5.pick_alpha(0.80, 1.00, uid) == pytest.approx(0.80 + 0.20 * u, abs=1e-12)


def test_live_mode_seeded_by_audio_like_a1(clip, tmp_path):
    b5.anonymize(str(clip), str(tmp_path / "l1.wav"))
    b5.anonymize(str(clip), str(tmp_path / "l2.wav"))
    a1.anonymize(str(clip), str(tmp_path / "a1.wav"))
    assert (tmp_path / "l1.wav").read_bytes() == (tmp_path / "l2.wav").read_bytes() == (tmp_path / "a1.wav").read_bytes()


@pytest.mark.parametrize("lo,hi", [(0.9, 0.8), (0.0, 0.5), (0.5, 1.2)])
def test_invalid_range(clip, tmp_path, lo, hi):
    with pytest.raises(ValueError):
        b5.anonymize(str(clip), str(tmp_path / "o.wav"), alpha_low=lo, alpha_high=hi, utt={"utt_id": "x"})


def test_through_shared_batch(tmp_path, monkeypatch):
    from shared import batch
    rows = []
    for i in range(2):
        p = tmp_path / "clips" / f"u{i}.wav"
        p.parent.mkdir(exist_ok=True)
        sf.write(p, _voice(seed=i, f0=120 + 30 * i), 16000, subtype="PCM_16")
        rows.append({"utt_id": f"u{i}", "speaker": f"s{i}", "gender": "male", "dataset": "x", "text": "t",
                     "path": str(p)})
    csv_path = tmp_path / "set.csv"
    csv_path.write_text("utt_id,speaker,gender,dataset,text,path\n" +
                        "".join(",".join(r.values()) + "\n" for r in rows))
    monkeypatch.setattr(batch, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(sys, "argv", ["batch", "--system", "b5x", "--entrypoint",
                                      str(HERE / "anonymize.py") + ":anonymize",
                                      "--params", '{"alpha_low": 0.75, "alpha_high": 0.85}', "--sets", str(csv_path)])
    batch.main()
    log = json.loads((tmp_path / "results" / "b5x" / "run_log.json").read_text())
    per = log["sets"][str(csv_path)]["per_utt"]
    for r in rows:
        assert (tmp_path / "results" / "b5x" / "eval_audio" / f"{r['utt_id']}.wav").exists()
        assert per[r["utt_id"]]["mcadams"] == round(b5.pick_alpha(0.75, 0.85, r["utt_id"]), 4)


# ------------------------------------------------------------------ the pre-registered grid and rule

def test_grid():
    g = sweep.grid()
    assert len(g) == 16 and sweep.REF_ID in g
    assert (g[sweep.REF_ID]["alpha_low"], g[sweep.REF_ID]["alpha_high"]) == (0.5, 0.9)
    for pid, p in g.items():
        assert 0 < p["alpha_low"] <= p["alpha_high"] <= 1.0
        assert (p["h"] == 0) == (p["alpha_low"] == p["alpha_high"])
        assert pid == sweep.point_id(p["c"], p["h"])
    assert g["c090_h10"] == {"c": 0.9, "h": 0.1, "alpha_low": 0.8, "alpha_high": 1.0}


def _row(ign, lazy, cer):
    return {"eer_ignorant": ign, "eer_lazy": lazy, "P": min(ign, lazy), "cer": cer}


def test_rule_lowest_cer_among_points_not_less_private_than_a1():
    rows = {sweep.REF_ID: _row(25.0, 20.0, 38.0),
            "c080_h05": _row(22.0, 20.5, 16.0),    # feasible
            "c085_h05": _row(21.0, 20.0, 12.0),    # feasible (P equal to A1's), lower CER → chosen
            "c090_h00": _row(15.0, 5.0, 9.0)}      # lowest CER but less private → excluded
    s = sweep.select(rows)
    assert s["chosen"] == "c085_h05" and "c090_h00" not in s["feasible"] and s["ref_P"] == 20.0


def test_rule_tie_breaks():
    base = {sweep.REF_ID: _row(25.0, 20.0, 38.0)}
    assert sweep.select({**base, "c080_h05": _row(30, 30, 14.0), "c085_h05": _row(30, 25, 14.0)})["chosen"] == "c080_h05"
    assert sweep.select({**base, "c080_h05": _row(30, 30, 14.0), "c080_h00": _row(30, 30, 14.0)})["chosen"] == "c080_h00"
    assert sweep.select({**base, "c080_h00": _row(30, 30, 14.0), "c085_h00": _row(30, 30, 14.0)})["chosen"] == "c085_h00"


def test_rule_falls_back_to_a1_and_needs_a1():
    rows = {sweep.REF_ID: _row(25.0, 20.0, 38.0), "c090_h00": _row(10.0, 4.0, 9.0)}
    assert sweep.select(rows)["chosen"] == sweep.REF_ID
    with pytest.raises(ValueError):
        sweep.select({"c090_h00": _row(10.0, 4.0, 9.0)})


def test_dev_row_refuses_test_numbers():
    m = {"system_id": "x", "details": {"dev": {}, "test": {}}}
    with pytest.raises(ValueError, match="dev only"):
        sweep.dev_row(m)


def test_dry_run_prints_commands_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sweep, "SWEEP", tmp_path / "sweep")
    monkeypatch.setattr(sweep, "OUT", tmp_path)

    class A:
        points, dry_run = "c080_h05", True
    assert sweep.cmd_run(A) == 0
    out = capsys.readouterr().out
    assert "--system b_km_mcadams_tuned/sweep/c080_h05" in out and '"alpha_low": 0.75, "alpha_high": 0.85' in out
    assert "--sets eval_v2 --splits dev" in out and "--splits dev --metrics asv,cer --eval-set eval_v2" in out
    assert "--metrics asv,cer --eval-set eval_v1" in out          # the v1 sensitivity re-score
    assert out.index("--eval-set eval_v2") < out.index("--eval-set eval_v1")
    assert not (tmp_path / "sweep").exists()


def _fake_dev(eer_ign, eer_lazy, cer):
    return {"system_id": "x", "details": {"dev": {"asv": {"ignorant": {"eer": eer_ign}, "lazy": {"eer": eer_lazy}},
                                                  "cer": cer, "cer_original": 7.0}}}


def test_select_reads_the_requested_eval_set(tmp_path, monkeypatch):
    """eval_v2 (metrics.json) is the selection; eval_v1 (metrics_eval_v1.json) only writes a sensitivity file."""
    import json
    monkeypatch.setattr(sweep, "SWEEP", tmp_path)
    pts = sweep.grid()
    for pid, p in pts.items():
        d = tmp_path / pid
        d.mkdir()
        # v2: c090_h00 is the most intelligible feasible point; v1: c085_h00 is.
        v2 = (30.0, 30.0, 10.0) if pid == "c090_h00" else (30.0, 30.0, 20.0)
        v1 = (30.0, 30.0, 10.0) if pid == "c085_h00" else (30.0, 30.0, 20.0)
        (d / "metrics.json").write_text(json.dumps(_fake_dev(*v2)))
        (d / "metrics_eval_v1.json").write_text(json.dumps(_fake_dev(*v1)))

    class S:
        allow_missing, eval_set = False, "eval_v2"
    sweep.cmd_select(S)
    sel = json.loads((tmp_path / "selection.json").read_text())
    assert sel["chosen"] == "c090_h00" and sel["eval_set"] == "eval_v2" and sel["role"] == "selection"
    S.eval_set = "eval_v1"
    sweep.cmd_select(S)
    sens = json.loads((tmp_path / "selection_eval_v1.json").read_text())
    assert sens["chosen"] == "c085_h00" and sens["role"].startswith("sensitivity")
    assert json.loads((tmp_path / "selection.json").read_text())["chosen"] == "c090_h00"   # untouched
