"""B6: pack_bundle.py end to end (--no-download) and card_b6.py, in a fake repo under tmp_path."""

import importlib.util
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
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


def test_pack_bundle_no_download(tmp_path, monkeypatch):
    pack = _load(HERE / "pack_bundle.py", "b6_pack_e2e")
    for rel in ("shared/sets/roles.csv", "shared/sets/eval_v1/speakers.csv"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, tmp_path / rel)
    for f in pack.CODE + ["colab_b6_vocft.ipynb"]:
        (tmp_path / "systems" / pack.SID).mkdir(parents=True, exist_ok=True)
        shutil.copy(HERE / f, tmp_path / "systems" / pack.SID / f)
    pool = tmp_path / "data" / "b_agent" / "ddd_pool"
    speakers = {"f-adt1-0002": "female", "m-adt2-0002": "male"}           # real target_pool_km ids
    for k, s in enumerate(speakers):
        for j in range(4):
            t = np.arange(3 * 16000) / 16000
            (pool / s).mkdir(parents=True, exist_ok=True)
            sf.write(pool / s / f"{1000 + j}.wav", (0.2 * np.sin(2 * np.pi * (120 + 50 * k + j) * t)).astype(np.float32),
                     16000, subtype="PCM_16")
    (pool / "pool.json").write_text(json.dumps({"speakers": speakers}))
    for attr, val in (("REPO", tmp_path), ("POOL", pool), ("OUT", tmp_path / "data/b_agent/vocft"),
                      ("ZIP", tmp_path / "data/b_agent/colab/b6.zip")):
        monkeypatch.setattr(pack, attr, val)
    monkeypatch.setattr(sys, "argv", ["pack", "--no-download", "--hours", "0.5"])
    pack.main()
    m = pd.read_csv(tmp_path / "data/b_agent/vocft/manifest.csv")
    assert len(m) == 8 and set(m.source) == {"ddd_pool"} and (m.groupby("speaker").split.apply(lambda s: (s == "val").sum()) == 2).all()
    assert all((tmp_path / "data/b_agent/vocft/clips" / p).exists() for p in m.audio_path)
    info = json.loads((tmp_path / "data/b_agent/vocft/bundle_info.json").read_text())
    assert info["clips"] == 8 and info["hours"] == pytest.approx(8 * 3 / 3600, abs=1e-3) and info["downloads"] is False
    names = zipfile.ZipFile(tmp_path / "data/b_agent/colab/b6.zip").namelist()
    assert "data/b_agent/vocft/manifest.csv" in names and f"systems/{pack.SID}/finetune.py" in names
    assert sum(n.endswith(".flac") for n in names) == 8
    # an evaluation speaker in the pool file is refused before anything is written
    (pool / "pool.json").write_text(json.dumps({"speakers": {**speakers, "iany-s-046e9e11": "female"}}))
    with pytest.raises(SystemExit, match="refusing"):
        pack.main()


def _card_env(tmp_path, monkeypatch, best_step):
    cb = _load(HERE / "card_b6.py", "b6_card_test")
    voc = tmp_path / "data/b_agent/vocft"
    voc.mkdir(parents=True)
    (voc / "best_g.pt").write_bytes(b"fake weights")
    (voc / "finetune_report.json").write_text(json.dumps(
        {"best_step": best_step, "steps_done": 20000, "val_mel_l1_step0": 0.5, "best_val_mel_l1": 0.4,
         "init_discriminators": "fresh", "data": {"train_hours": 4.75}, "gpu": "Tesla T4"}))
    monkeypatch.setattr(cb, "VOC", voc)
    monkeypatch.setattr(cb.card, "REPO", tmp_path)
    run = {"date": "2026-10-10T10:00:00", "sets": {"eval_v1": {"rtf": 0.16, "done": 832, "skipped_existing": 0},
                                                  "demo_v1": {"rtf": 0.17, "done": 20, "skipped_existing": 0}}}
    (tmp_path / "results" / cb.SID).mkdir(parents=True)
    (tmp_path / "results" / cb.SID / "run_log.json").write_text(json.dumps(run))
    return cb


def test_card_refuses_when_step0_was_best(tmp_path, monkeypatch):
    cb = _card_env(tmp_path, monkeypatch, best_step=0)
    with pytest.raises(SystemExit, match="best_step = 0"):
        cb.main()


def test_card_has_the_contract_fields(tmp_path, monkeypatch):
    cb = _card_env(tmp_path, monkeypatch, best_step=7000)
    cb.main()
    c = json.loads((tmp_path / "results" / cb.SID / "system.json").read_text())
    for k in ("id", "name", "track", "origin_language", "family", "how_it_works", "khmer_adaptation", "source",
              "license", "params", "device_tested", "rtf", "live_demo", "entrypoint", "status", "notes"):
        assert k in c, k
    assert c["id"] == "b_km_knnvc_vocft" and c["track"] == "B" and c["rtf"] == 0.16 and c["live_demo"] is True
    assert c["params"]["run_params"] == {"checkpoint": "data/b_agent/vocft/best_g.pt"}
    assert "step 7000" in c["params"]["vocoder"] and c["vocoder_training_device"] == "Tesla T4"
