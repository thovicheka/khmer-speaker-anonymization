"""shared/eval/attacker.py (B7 semi-informed attacker) on a tiny synthetic set, no download.

`EncoderClassifier.from_hparams` is monkeypatched to build SpeechBrain's real `EncoderClassifier` class around
RANDOMLY INITIALIZED modules with the published spkrec-ecapa-voxceleb architecture (Fbank 80 → sentence
mean norm → ECAPA-TDNN C=1024, 192-d [architecture values from the model's hyperparams.yaml, verify]). Only
the weight download is replaced: `freeze_params` still goes through SpeechBrain's own `_prepare_modules`.
The harness ECAPA in run.py (`models.ecapa_embed`) is replaced by a deterministic spectral embedding.
"""

import copy
import json
import math
import sys

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")
pytest.importorskip("speechbrain")

from conftest import fake_embedding  # noqa: E402


@pytest.fixture
def fake_ecapa(monkeypatch):
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    from speechbrain.processing.features import InputNormalization
    created = []

    def from_hparams(cls, source, hparams_file="hyperparams.yaml", savedir=None, run_opts=None,
                     freeze_params=True, **kw):
        torch.manual_seed(123)            # the same "pretrained" init on every call, like a fixed checkpoint
        mods = {"compute_features": Fbank(n_mels=80),
                "mean_var_norm": InputNormalization(norm_type="sentence", std_norm=False),
                "embedding_model": ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
                                              kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                                              attention_channels=128, lin_neurons=192)}
        enc = cls(modules=mods, hparams={}, run_opts=run_opts, freeze_params=freeze_params)
        created.append({"enc": enc, "freeze_params": freeze_params, "source": source, "savedir": savedir,
                        "init": copy.deepcopy(enc.mods.embedding_model.state_dict())})
        return enc

    monkeypatch.setattr(EncoderClassifier, "from_hparams", classmethod(from_hparams))
    return created


@pytest.fixture
def anon_system(fake_repo):
    """System 'sysA' = a crude 'anonymizer' (gain + added noise); outputs for eval + attacker sets."""
    root = fake_repo["root"]
    rng = np.random.default_rng(5)

    def anon(src, dst):
        x, sr = sf.read(src, dtype="float32")
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf.write(dst, 0.8 * x + 0.02 * rng.standard_normal(len(x)).astype(np.float32), sr, subtype="PCM_16")

    for u in fake_repo["utts"]:
        anon(root / u["path"], fake_repo["results"] / "sysA" / "eval_audio" / f"{u['utt_id']}.wav")
    for a in fake_repo["attacker"]:
        anon(root / a["path"], root / "data" / "attacker" / "anon" / "sysA" / f"{a['utt_id']}.wav")
    return "sysA"


@pytest.fixture
def fake_harness_models(monkeypatch):
    from shared.eval import models
    monkeypatch.setattr(models, "ecapa_embed", lambda paths: np.stack([fake_embedding(p) for p in paths]))


def _run(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    module.main()


# ------------------------------------------------------------------ (a) the freeze_params fix

def test_speechbrain_default_would_freeze_everything(fake_ecapa):
    """Sanity check of the fake: SpeechBrain's default (freeze_params=True) sets requires_grad=False on all
    encoder parameters. This is the bug attacker.py avoids."""
    from speechbrain.inference.speaker import EncoderClassifier
    enc = EncoderClassifier.from_hparams(source="x", run_opts={"device": "cpu"})
    assert not any(p.requires_grad for p in enc.mods.embedding_model.parameters())


def test_encoder_is_trainable_and_changes(fake_repo, fake_ecapa, anon_system):
    from shared.eval import attacker
    ck = attacker.train(anon_system, epochs=1, device="cpu")
    assert ck == fake_repo["results"] / anon_system / "eval_cache" / "asv_semi.pt"   # under tmp_path
    made = fake_ecapa[0]
    assert made["freeze_params"] is False
    emb = made["enc"].mods.embedding_model
    names = [n for n, p in emb.named_parameters()]
    assert names and all(p.requires_grad for p in emb.parameters())
    state = torch.load(ck)["embedding_model"]
    changed = [n for n in names if not torch.equal(state[n], made["init"][n])]
    assert len(changed) == len(names), f"unchanged after a step: {sorted(set(names) - set(changed))[:5]}"


# ------------------------------------------------------------------ (b) training loop

def test_training_loss_finite_and_falls(fake_repo, fake_ecapa, anon_system):
    from shared.eval import attacker
    ck = attacker.train(anon_system, epochs=6, device="cpu")
    log = torch.load(ck)["log"]
    losses = [r["loss"] for r in log]
    print("attacker train log:", log)
    assert len(log) == 6 and all(math.isfinite(v) for v in losses)
    assert losses[-1] < losses[0]
    assert torch.load(ck)["n_speakers"] == 4 and torch.load(ck)["n_clips"] == 16


def test_missing_anonymized_training_files_fail_loudly(fake_repo, fake_ecapa):
    from shared.eval import attacker
    with pytest.raises(SystemExit, match="16/16 anonymized attacker-training files missing"):
        attacker.train("not_run", epochs=1, device="cpu")


# ------------------------------------------------------------------ (c) metrics keys + harness rerun keeps them

def test_eer_semi_written_and_kept_by_harness_rerun(fake_repo, fake_ecapa, anon_system, fake_harness_models,
                                                     monkeypatch, capsys):
    from shared.eval import attacker, run
    mpath = fake_repo["results"] / anon_system / "metrics.json"
    _run(monkeypatch, run, "--system", anon_system, "--metrics", "asv")
    assert json.loads(mpath.read_text())["eer_semi"] is None
    _run(monkeypatch, attacker, "--system", anon_system, "--epochs", "2", "--device", "cpu")
    m = json.loads(mpath.read_text())
    semi = m["details"]["test"]["asv"]["semi"]
    assert isinstance(m["eer_semi"], float) and 0 <= m["eer_semi"] <= 100
    assert m["eer_semi"] == semi["eer"]
    lo, hi = m["eer_ci95"]["eer_semi"]
    assert lo <= m["eer_semi"] <= hi and semi["ci95"] == [lo, hi]
    assert {"eer_male", "eer_female", "eer_all_trials", "attacker"} <= set(semi)
    assert semi["attacker"]["epochs"] == 2 and len(semi["attacker"]["train_log"]) == 2
    assert "pending task B7" not in m["notes"] and "eer_semi = ECAPA fine-tuned" in m["notes"]
    assert m["eer_ci95"]["eer_ignorant"] is not None          # the harness's own keys are untouched
    # a later partial harness rerun (here: asv again) must keep everything the attacker wrote
    _run(monkeypatch, run, "--system", anon_system, "--metrics", "asv")
    m2 = json.loads(mpath.read_text())
    assert m2["eer_semi"] == m["eer_semi"] and m2["eer_ci95"]["eer_semi"] == [lo, hi]
    assert m2["details"]["test"]["asv"]["semi"] == semi
    assert m2["notes"].count("eer_semi = ECAPA fine-tuned") == 1 and "pending" not in m2["notes"]


def test_attacker_rerun_does_not_duplicate_notes(fake_repo, fake_ecapa, anon_system, fake_harness_models,
                                                 monkeypatch):
    from shared.eval import attacker, run
    _run(monkeypatch, run, "--system", anon_system, "--metrics", "asv")
    for _ in range(2):    # second call reuses the cached checkpoint (no retraining)
        _run(monkeypatch, attacker, "--system", anon_system, "--epochs", "1", "--device", "cpu")
    m = json.loads((fake_repo["results"] / anon_system / "metrics.json").read_text())
    assert m["notes"].count("eer_semi = ECAPA fine-tuned") == 1


def test_dev_split_run_does_not_overwrite_test_headline(fake_repo, fake_ecapa, anon_system, fake_harness_models,
                                                        monkeypatch):
    """Headline keys (eer_semi, eer_ci95.eer_semi) are test-split numbers, as in run.py. A --split dev run
    must only fill details.dev.asv.semi."""
    from shared.eval import attacker, run
    _run(monkeypatch, run, "--system", anon_system, "--metrics", "asv", "--splits", "dev,test")
    _run(monkeypatch, attacker, "--system", anon_system, "--epochs", "1", "--device", "cpu", "--split", "dev")
    m = json.loads((fake_repo["results"] / anon_system / "metrics.json").read_text())
    assert "semi" in m["details"]["dev"]["asv"]
    assert m["eer_semi"] is None and "eer_semi" not in m["eer_ci95"]


# ------------------------------------------------------------------ (d) E1 additions: smoke mode + semi embeddings

def test_smoke_mode_writes_nothing_to_metrics(fake_repo, fake_ecapa, anon_system, fake_harness_models,
                                              monkeypatch, capsys):
    from shared.eval import attacker, run
    _run(monkeypatch, run, "--system", anon_system, "--metrics", "asv", "--splits", "dev,test")
    mpath = fake_repo["results"] / anon_system / "metrics.json"
    before = mpath.read_text()
    capsys.readouterr()
    _run(monkeypatch, attacker, "--system", anon_system, "--smoke", "--device", "cpu")
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["smoke"] is True and out["split"] == "dev" and len(out["train_log"]) == 1
    assert out["train_seconds"] >= 0 and 0 <= out["eer_semi"] <= 100
    cache = fake_repo["results"] / anon_system / "eval_cache"
    assert (cache / "asv_semi_smoke.pt").exists() and not (cache / "asv_semi.pt").exists()
    assert not list(cache.glob("semi_emb_*.json"))
    assert mpath.read_text() == before


def test_semi_embeddings_cached_and_read_by_compare(fake_repo, fake_ecapa, anon_system, fake_harness_models,
                                                    monkeypatch):
    from shared.eval import attacker, compare, run
    _run(monkeypatch, run, "--system", anon_system, "--metrics", "asv")
    _run(monkeypatch, attacker, "--system", anon_system, "--epochs", "1", "--device", "cpu")
    m = json.loads((fake_repo["results"] / anon_system / "metrics.json").read_text())
    semi = compare.load_semi(anon_system, "test")
    n_test = sum(u["split"] == "test" for u in fake_repo["utts"])
    assert semi is not None and len(semi) == n_test
    assert all(abs(np.linalg.norm(v) - 1) < 1e-5 for v in semi.values())
    # the cached embeddings reproduce the headline eer_semi exactly
    import pandas as pd
    utts = pd.read_csv(fake_repo["sets"] / "eval_v1" / "utts.csv")
    utts = utts[utts.split == "test"]
    trials = pd.read_csv(fake_repo["sets"] / "eval_v1" / "trials_test.csv")
    blk = run.eer_block(trials, run.score_trials(trials, run.speaker_models(semi, utts), semi), ci=False)
    assert round(blk["eer"], 2) == m["eer_semi"]
    assert m["details"]["test"]["asv"]["semi"]["attacker"]["train_device"] == "cpu"


def test_train_only_then_score_reuses_checkpoint(fake_repo, fake_ecapa, anon_system, fake_harness_models,
                                                 monkeypatch, capsys):
    """Colab path: --train-only writes asv_semi.pt and nothing else; scoring later reuses it without retraining,
    and refuses it when the training manifest changed (sha256 stored in the checkpoint)."""
    import torch
    from shared.eval import attacker, run
    _run(monkeypatch, run, "--system", anon_system, "--metrics", "asv")
    mpath = fake_repo["results"] / anon_system / "metrics.json"
    before = mpath.read_text()
    _run(monkeypatch, attacker, "--system", anon_system, "--epochs", "1", "--device", "cpu", "--train-only")
    cache = fake_repo["results"] / anon_system / "eval_cache"
    ck = cache / "asv_semi.pt"
    st = torch.load(ck)
    assert st["train_set_sha256"] == attacker.manifest_sha("attacker_train_v2") and st["torch"] == torch.__version__
    assert mpath.read_text() == before and not list(cache.glob("semi_emb_*.json"))
    mtime = ck.stat().st_mtime_ns
    _run(monkeypatch, attacker, "--system", anon_system, "--device", "cpu")          # scoring only
    assert ck.stat().st_mtime_ns == mtime and "eer_semi" in json.loads(mpath.read_text())
    manifest = fake_repo["sets"] / "attacker_train_v2.csv"
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(SystemExit, match="sha256 mismatch"):
        _run(monkeypatch, attacker, "--system", anon_system, "--device", "cpu")
