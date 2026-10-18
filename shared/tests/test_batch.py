"""shared/batch.py with trivial fake systems on tiny sets in tmp_path (never results/ or shared/sets/)."""

import json
import sys

import numpy as np
import pytest
import soundfile as sf

from conftest import write_csv

FAKE_SYSTEM = '''
import numpy as np, soundfile as sf, scipy.signal

def anonymize(in_wav, out_wav, gain=0.5, utt=None):
    x, sr = sf.read(in_wav, dtype="float32")
    sf.write(out_wav, gain * x, sr, subtype="PCM_16")
    return {"gain": gain, "speaker": (utt or {}).get("speaker")}

def to_44k_stereo(in_wav, out_wav):
    x, sr = sf.read(in_wav, dtype="float32")
    y = scipy.signal.resample_poly(x, 441, 160)
    sf.write(out_wav, np.stack([y, y], axis=1), 44100)

def fail_on_u1(in_wav, out_wav, utt=None):
    if utt["utt_id"].endswith("_u1"):
        raise RuntimeError("boom")
    sf.write(out_wav, sf.read(in_wav)[0], 16000)

def track_a_style(in_wav, out_wav, mcadams=None, utt_id=None, item=None, **_):
    sf.write(out_wav, sf.read(in_wav)[0], 16000)
    return {"seen_utt_id": utt_id or (item or {}).get("utt_id")}
'''


@pytest.fixture
def system_file(tmp_path):
    p = tmp_path / "fake_system.py"
    p.write_text(FAKE_SYSTEM)
    return p


def _batch(monkeypatch, *argv):
    from shared import batch
    monkeypatch.setattr(sys, "argv", ["batch", *argv])
    batch.main()


def _two_row_set(fake_repo):
    rows = [{k: u[k] for k in ("utt_id", "speaker", "gender", "dataset", "text", "path")}
            for u in fake_repo["utts"][:2]]
    return write_csv(fake_repo["root"] / "my_sets" / "two.csv", rows), rows


def test_runs_fake_system_and_logs(fake_repo, system_file, monkeypatch):
    csv_path, rows = _two_row_set(fake_repo)
    _batch(monkeypatch, "--system", "fake", "--entrypoint", f"{system_file}:anonymize",
           "--params", '{"gain": 0.25}', "--sets", str(csv_path))
    out = fake_repo["results"] / "fake"
    for r in rows:     # a CSV path is not named demo*/eval*/attacker*, so it goes to eval_audio/
        y, sr = sf.read(out / "eval_audio" / f"{r['utt_id']}.wav", dtype="float32")
        x, _ = sf.read(fake_repo["root"] / r["path"], dtype="float32")
        assert sr == 16000 and np.allclose(y, 0.25 * x, atol=2 / 32768)
    log = json.loads((out / "run_log.json").read_text())
    s = log["sets"][str(csv_path)]
    assert log["params"] == {"gain": 0.25} and s["done"] == 2 and s["failed"] == 0
    assert s["per_utt"][rows[1]["utt_id"]] == {"gain": 0.25, "speaker": rows[1]["speaker"]}   # utt row was passed
    assert s["rtf"] is not None                              # the 2nd call is timed (1st = warm-up)
    # rerun: everything is skipped and the earlier timing is kept
    _batch(monkeypatch, "--system", "fake", "--entrypoint", f"{system_file}:anonymize",
           "--params", '{"gain": 0.25}', "--sets", str(csv_path))
    assert json.loads((out / "run_log.json").read_text())["sets"][str(csv_path)] == s


def test_eval_split_filter(fake_repo, system_file, monkeypatch):
    _batch(monkeypatch, "--system", "fake", "--entrypoint", f"{system_file}:anonymize",
           "--sets", "eval_v1", "--splits", "dev")
    done = sorted(p.stem for p in (fake_repo["results"] / "fake" / "eval_audio").glob("*.wav"))
    assert done == sorted(u["utt_id"] for u in fake_repo["utts"] if u["split"] == "dev")


def test_output_converted_to_16k_mono(fake_repo, system_file, monkeypatch):
    csv_path, rows = _two_row_set(fake_repo)
    _batch(monkeypatch, "--system", "fake", "--entrypoint", f"{system_file}:to_44k_stereo", "--sets", str(csv_path))
    info = sf.info(str(fake_repo["results"] / "fake" / "eval_audio" / f"{rows[0]['utt_id']}.wav"))
    assert (info.samplerate, info.channels) == (16000, 1)


def test_failures_are_logged_and_run_continues(fake_repo, system_file, monkeypatch):
    csv_path, rows = _two_row_set(fake_repo)          # rows: spk0_u0, spk0_u1
    _batch(monkeypatch, "--system", "fake", "--entrypoint", f"{system_file}:fail_on_u1", "--sets", str(csv_path))
    s = json.loads((fake_repo["results"] / "fake" / "run_log.json").read_text())["sets"][str(csv_path)]
    assert s["done"] == 1 and s["failed"] == 1 and "boom" in s["failures"][0]["error"]


# ------------------------------------------------------------------ B7 attacker-set runs (bugs found 2026-10-03)

def test_attacker_run_keeps_the_eval_run_log(fake_repo, system_file, monkeypatch):
    """`--sets attacker_train_v1` (B7 step) must not drop the eval/demo entries of results/<id>/run_log.json
    (card.py reads the RTF and output counts from there)."""
    ep = f"{system_file}:anonymize"
    _batch(monkeypatch, "--system", "fake", "--entrypoint", ep, "--sets", "eval_v1", "--splits", "dev")
    log_path = fake_repo["results"] / "fake" / "run_log.json"
    before = json.loads(log_path.read_text())
    _batch(monkeypatch, "--system", "fake", "--entrypoint", ep, "--sets", "attacker_train_v1")
    att_dir = fake_repo["root"] / "data" / "attacker" / "anon" / "fake"
    assert len(list(att_dir.glob("*.wav"))) == len(fake_repo["attacker"])
    after = json.loads(log_path.read_text())
    assert after["sets"].get("eval_v1") == before["sets"]["eval_v1"]


def test_attacker_run_for_track_a_system(fake_repo, system_file, monkeypatch):
    """Track A systems keep a list-format run_log.json (systems/a_common/runner.py). The B7 anonymization step
    must run for them and leave that file untouched, and their `item=` convention must receive the row."""
    log_path = fake_repo["results"] / "a_fake" / "run_log.json"
    log_path.parent.mkdir(parents=True)
    log_path.write_text(json.dumps([{"utt_id": "x", "mcadams": 0.7}]))
    original = log_path.read_bytes()
    _batch(monkeypatch, "--system", "a_fake", "--entrypoint", f"{system_file}:track_a_style",
           "--sets", "attacker_train_v1")
    assert log_path.read_bytes() == original
    att_dir = fake_repo["root"] / "data" / "attacker" / "anon" / "a_fake"
    assert len(list(att_dir.glob("*.wav"))) == len(fake_repo["attacker"])
    alog = json.loads((att_dir / "run_log.json").read_text())
    first = fake_repo["attacker"][0]["utt_id"]
    assert alog["sets"]["attacker_train_v1"]["per_utt"][first] == {"seen_utt_id": first}
