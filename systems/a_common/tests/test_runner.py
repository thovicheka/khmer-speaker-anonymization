"""systems/a_common/runner.py: audio I/O helpers, seeds, input-set discovery and the batch runner."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.signal
import soundfile as sf

from conftest import REPO, synth_speech

from a_common import runner  # noqa: E402  (conftest put systems/ on sys.path)


# ---------------------------------------------------------------- seeds

def test_stable_seed_matches_vpc_hash_textstring_definition():
    # VPC 2024 anonymise_dir_mcadams_rand_seed.py: np.abs(int(sha256(text).hexdigest()[:8], 16))
    for text in ["VPC2024", "iany_046e9e11_07b87ad4", "slr42_8029_3497077331", "ខ្ញុំ"]:
        expected = abs(int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16))
        assert runner.stable_seed(text) == expected
        assert 0 <= runner.stable_seed(text) < 2 ** 32


def test_stable_seed_is_deterministic_and_distinguishes_ids():
    ids = [f"utt_{i}" for i in range(200)]
    seeds = [runner.stable_seed(u) for u in ids]
    assert seeds == [runner.stable_seed(u) for u in ids]
    assert len(set(seeds)) == len(ids)


def test_audio_seed_depends_only_on_float32_content():
    x = synth_speech(16000, 1.0)
    assert runner.audio_seed(x) == runner.audio_seed(x.copy())
    assert runner.audio_seed(x) == runner.audio_seed(x.astype(np.float64))   # cast to float32 first
    y = x.copy()
    y[100] += 1e-3
    assert runner.audio_seed(y) != runner.audio_seed(x)
    assert 0 <= runner.audio_seed(x) < 2 ** 32


# ---------------------------------------------------------------- audio I/O

@pytest.mark.parametrize("sr", [16000, 22050, 44100, 48000])
@pytest.mark.parametrize("channels", [1, 2])
def test_load_16k_mono_uses_shared_io_conventions(make_wav, sr, channels):
    from shared.io import load_audio
    path = make_wav(sr, 2.0, channels)
    wav = runner.load_16k_mono(path)
    assert wav.dtype == np.float32 and wav.ndim == 1
    n_in = sf.info(path).frames
    assert len(wav) == int(np.ceil(n_in * 16000 / sr))
    np.testing.assert_array_equal(wav, load_audio(str(path)))   # identical input for every system


def test_load_16k_mono_fallback_without_shared_io(make_wav, monkeypatch):
    path = make_wav(44100, 1.0, channels=2)
    monkeypatch.setattr(runner, "_shared_load", None)
    wav = runner.load_16k_mono(path)
    raw, _ = sf.read(path, dtype="float32", always_2d=True)
    expected = scipy.signal.resample_poly(raw.mean(axis=1), 160, 441)
    assert wav.dtype == np.float32
    np.testing.assert_allclose(wav, expected, atol=1e-6)        # plain downmix + resample, no loudness change


def _read16(path):
    info = sf.info(path)
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    return sf.read(path, dtype="float64")[0]


def test_write_16k_peak_mode_scales_to_peak(tmp_path):
    x = 0.1 * synth_speech(16000, 1.0)
    out = tmp_path / "a" / "b" / "peak.wav"                       # parent folders are created
    runner.write_16k(out, x)
    y = _read16(out)
    assert abs(np.abs(y).max() - 0.95) < 2 / 32768
    assert len(y) == len(x)


def test_write_16k_limit_mode_keeps_quiet_level_and_limits_loud(tmp_path):
    quiet = 0.1 * synth_speech(16000, 1.0) / np.abs(synth_speech(16000, 1.0)).max()
    runner.write_16k(tmp_path / "q.wav", quiet, mode="limit")
    np.testing.assert_allclose(_read16(tmp_path / "q.wav"), quiet, atol=2 / 32768)
    loud = 2.0 * synth_speech(16000, 1.0) / np.abs(synth_speech(16000, 1.0)).max()
    runner.write_16k(tmp_path / "l.wav", loud, mode="limit")
    assert abs(np.abs(_read16(tmp_path / "l.wav")).max() - 0.95) < 2 / 32768


def test_write_16k_squeezes_batch_dimension(tmp_path):
    x = synth_speech(16000, 0.5)[None, :]                        # e.g. a (1, N) model output
    runner.write_16k(tmp_path / "s.wav", x, mode="limit")
    assert len(_read16(tmp_path / "s.wav")) == x.shape[1]


# ---------------------------------------------------------------- input sets

def test_set_csv_resolves_names_and_paths(tmp_path, monkeypatch):
    assert runner._set_csv("demo_v1") == REPO / "shared" / "sets" / "demo_v1.csv"
    assert runner._set_csv("eval_v1") == REPO / "shared" / "sets" / "eval_v1" / "utts.csv"
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mine.csv").write_text("utt_id,path\n")
    assert runner._set_csv("mine.csv") == tmp_path / "mine.csv"  # relative CSV paths resolve against the cwd
    with pytest.raises(FileNotFoundError):
        runner._set_csv("no_such_set")


def test_load_items_on_committed_sets():
    # The counts every research/05 §4 number rests on: demo 20 + eval 832 = 852; demo + test split = 579.
    rows, labels = runner.load_items(["demo_v1", "eval_v1"], ["dev", "test"])
    assert len(rows) == 852
    assert labels == ["shared/sets/demo_v1.csv", "shared/sets/eval_v1/utts.csv"]
    assert sum(r["_subdir"] == "audio" for r in rows) == 20
    assert all(Path(r["path"]).is_absolute() and str(r["path"]).startswith(str(REPO)) for r in rows)
    assert len({r["utt_id"] for r in rows}) == 852
    test_rows, _ = runner.load_items(["demo_v1", "eval_v1"], ["test"])
    assert len(test_rows) == 579
    assert {r.get("split") for r in test_rows if r["_subdir"] == "eval_audio"} == {"test"}


def _write_set(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_load_items_split_filter_dedup_and_subdirs(tmp_path):
    demo = tmp_path / "demo_tiny.csv"
    ev = tmp_path / "eval_tiny.csv"
    _write_set(demo, [{"utt_id": "d1", "speaker": "s1", "gender": "female", "path": str(tmp_path / "d1.wav")}])
    _write_set(ev, [
        {"utt_id": "e1", "speaker": "s1", "gender": "female", "path": "data/x/e1.wav", "split": "test"},
        {"utt_id": "e2", "speaker": "s2", "gender": "male", "path": "data/x/e2.wav", "split": "dev"},
        {"utt_id": "d1", "speaker": "s1", "gender": "female", "path": "data/x/d1.wav", "split": "test"},  # dup
    ])
    rows, labels = runner.load_items([str(demo), str(ev)], ["test"])
    assert [r["utt_id"] for r in rows] == ["d1", "e1"]            # dev row filtered, duplicate utt_id dropped
    assert [r["_subdir"] for r in rows] == ["audio", "eval_audio"]
    assert rows[0]["path"] == str(tmp_path / "d1.wav")             # absolute paths kept
    assert rows[1]["path"] == str(REPO / "data/x/e1.wav")          # relative paths are relative to the repo
    assert labels == [str(demo), str(ev)]


# ---------------------------------------------------------------- batch runner (with the real A1 anonymize)

def test_run_cli_end_to_end_with_mcadams(tmp_path, monkeypatch):
    from conftest import load_module
    mc = load_module("a_en_mcadams_anon", "systems/a_en_mcadams/anonymize.py")
    rows_demo, rows_eval = [], []
    for i, (sr, ch) in enumerate([(16000, 1), (44100, 2)]):
        p = tmp_path / f"demo{i}.wav"
        x = synth_speech(sr, 1.0, seed=i)
        sf.write(p, np.stack([x, x], 1) if ch == 2 else x, sr)
        rows_demo.append({"utt_id": f"demo{i}", "speaker": "s1", "gender": "female", "path": str(p)})
    for i, split in enumerate(["test", "test", "dev"]):
        p = tmp_path / f"ev{i}.wav"
        sf.write(p, synth_speech(22050, 1.2, seed=10 + i), 22050)
        rows_eval.append({"utt_id": f"ev{i}", "speaker": f"s{i}", "gender": "male", "path": str(p), "split": split})
    _write_set(tmp_path / "demo_t.csv", rows_demo)
    _write_set(tmp_path / "eval_t.csv", rows_eval)
    out = tmp_path / "results" / "a_test"
    card = {"id": "a_test", "rtf": None, "device_tested": "test machine", "status": "done"}

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["run.py", "--set", str(tmp_path / "demo_t.csv"),
                                          "--set", str(tmp_path / "eval_t.csv"), "--splits", "test",
                                          "--out", str(out), *extra])
        runner.run_cli(card, mc.anonymize)

    run()
    assert sorted(p.name for p in (out / "audio").glob("*.wav")) == ["demo0.wav", "demo1.wav"]
    assert sorted(p.name for p in (out / "eval_audio").glob("*.wav")) == ["ev0.wav", "ev1.wav"]   # dev skipped
    sysj = json.loads((out / "system.json").read_text())
    assert sysj["n_outputs"] == {"audio": 2, "eval_audio": 2}
    assert sysj["eval_splits"] == ["test"] and len(sysj["input_sets"]) == 2
    assert isinstance(sysj["rtf"], float) and sysj["rtf"] > 0
    assert sysj["device_tested"] == "test machine"
    log = json.loads((out / "run_log.json").read_text())
    assert [r["utt_id"] for r in log] == ["demo0", "demo1", "ev0", "ev1"]
    for r in log:
        assert r["mcadams"] == round(mc.pick_coefficient(r["utt_id"]), 4)
        assert r["duration_s"] > 0 and r["proc_s"] >= 0
    for p in list((out / "audio").glob("*.wav")) + list((out / "eval_audio").glob("*.wav")):
        info = sf.info(p)
        assert (info.samplerate, info.channels) == (16000, 1)

    # second run: nothing new to do → keeps the measured RTF and the existing log
    mtime = (out / "eval_audio" / "ev0.wav").stat().st_mtime_ns
    run()
    assert json.loads((out / "system.json").read_text())["rtf"] == sysj["rtf"]
    assert (out / "eval_audio" / "ev0.wav").stat().st_mtime_ns == mtime
    assert len(json.loads((out / "run_log.json").read_text())) == 4

    # --prune removes outputs whose utt_id is in none of the given sets
    (out / "eval_audio" / "stale.wav").write_bytes((out / "eval_audio" / "ev0.wav").read_bytes())
    run("--prune")
    assert not (out / "eval_audio" / "stale.wav").exists()
    assert (out / "eval_audio" / "ev0.wav").exists()
