"""Harness 1.1: eval_v2 (headline, metrics.json) vs eval_v1 (reference, metrics_eval_v1.json).

The two sets share utterances and pairs; only gender labels / same-gender flags differ. Checks: a pre-1.1
metrics.json (eval_v1) is moved, byte-identical, to metrics_eval_v1.json on the first headline run; no number
is carried from one set into the other; set-independent metrics (CER, F0) are identical across sets; the
gender-dependent `provisional` flag; the attacker writes eer_semi into both files from one fine-tune and
--rescore reproduces it from the cached embeddings."""

import json
import os
import shutil
import sys
import time

import pytest

pytest.importorskip("torch")

from conftest import relabel_v2  # noqa: E402
from test_attacker import fake_ecapa, fake_harness_models  # noqa: E402,F401  (fixtures)


def _run(monkeypatch, module, *argv):
    monkeypatch.setattr(sys, "argv", ["x", *argv])
    module.main()


def _copy_system(fake_repo, sid):
    for u in fake_repo["utts"]:
        dst = fake_repo["results"] / sid / "eval_audio" / f"{u['utt_id']}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(fake_repo["root"] / u["path"], dst)


def test_v1_file_migrates_and_sets_do_not_mix(fake_repo, fake_models, monkeypatch):
    from shared.eval import run
    relabel_v2(fake_repo["sets"], "spk0", "female")                      # test: 2 M / 4 F in v2
    _copy_system(fake_repo, "sysB")
    sysdir = fake_repo["results"] / "sysB"
    _run(monkeypatch, run, "--system", "sysB", "--metrics", "asv,cer,f0", "--eval-set", "eval_v1")
    v1_only = sysdir / "metrics_eval_v1.json"
    assert v1_only.exists() and not (sysdir / "metrics.json").exists()
    # simulate a pre-1.1 layout: the eval_v1 numbers sit in metrics.json
    v1_only.rename(sysdir / "metrics.json")
    before = (sysdir / "metrics.json").read_bytes()
    _run(monkeypatch, run, "--system", "sysB", "--metrics", "asv,cer,f0")    # headline = eval_v2
    assert (sysdir / "metrics_eval_v1.json").read_bytes() == before        # moved byte-identical
    v1 = json.loads((sysdir / "metrics_eval_v1.json").read_text())
    v2 = json.loads((sysdir / "metrics.json").read_text())
    assert v1["eval_set"] == "khm_eval_v1" and v2["eval_set"] == "khm_eval_v2"
    assert v2["harness"]["version"] == "1.1"
    assert v1["cer"] == v2["cer"] and v1["rho_f0"] == v2["rho_f0"]       # set-independent
    assert v2["n_trials"] != v1["n_trials"]                               # same-gender flags changed
    assert "provisional" not in v2                                        # sysB is not gender-dependent


def test_provisional_flag_for_gender_dependent_outputs(fake_repo, fake_models, monkeypatch):
    from shared.eval import evalsets, run
    sid = "b_km_knnvc_kmpool_samegender"
    assert sid in evalsets.GENDER_DEPENDENT
    relabel_v2(fake_repo["sets"], "spk0", "female")
    evalsets.gender_changed_utts.cache_clear()
    _copy_system(fake_repo, sid)
    past = time.time() - 3600                                             # outputs made before the v2 freeze
    for f in (fake_repo["results"] / sid / "eval_audio").glob("*.wav"):
        os.utime(f, (past, past))
    _run(monkeypatch, run, "--system", sid, "--metrics", "asv")
    assert "eval_v1 gender labels" in json.loads((fake_repo["results"] / sid / "metrics.json").read_text())["provisional"]
    for f in (fake_repo["results"] / sid / "eval_audio").glob("*.wav"):  # re-run after the freeze → not provisional
        os.utime(f, None)
    _run(monkeypatch, run, "--system", sid, "--metrics", "asv")
    assert "provisional" not in json.loads((fake_repo["results"] / sid / "metrics.json").read_text())


def test_attacker_writes_both_sets_and_rescore_matches(fake_repo, fake_ecapa, fake_harness_models, monkeypatch):
    from shared.eval import attacker, run
    relabel_v2(fake_repo["sets"], "spk0", "female")
    root = fake_repo["root"]
    for a in fake_repo["attacker"]:                                      # 'original' attacker: unmodified audio
        assert (root / a["path"]).exists()
    (fake_repo["results"] / "original").mkdir(parents=True)
    _run(monkeypatch, run, "--system", "original", "--metrics", "asv", "--eval-set", "eval_v1")
    _run(monkeypatch, run, "--system", "original", "--metrics", "asv")
    _run(monkeypatch, attacker, "--system", "original", "--epochs", "1", "--device", "cpu")
    d = fake_repo["results"] / "original"
    v1 = json.loads((d / "metrics_eval_v1.json").read_text())
    v2 = json.loads((d / "metrics.json").read_text())
    assert v1["eer_semi"] is not None and v2["eer_semi"] is not None
    assert v2["details"]["test"]["asv"]["semi"]["attacker"]["train_set"] == "attacker_train_v2"
    c = json.loads((d / "eval_cache" / "semi_emb_test.json").read_text())
    assert "audio_sig" in c
    for f in (d / "metrics.json", d / "metrics_eval_v1.json"):            # wipe, then re-score without the model
        m = json.loads(f.read_text()); m["eer_semi"] = None; f.write_text(json.dumps(m))
    _run(monkeypatch, attacker, "--system", "original", "--rescore", "--device", "cpu")
    assert json.loads((d / "metrics.json").read_text())["eer_semi"] == v2["eer_semi"]
    assert json.loads((d / "metrics_eval_v1.json").read_text())["eer_semi"] == v1["eer_semi"]


def test_fork_v2_copies_only_unchanged_and_provisional_counts_relabelled(fake_repo, fake_models, monkeypatch):
    """fork_v2: <id>_v2 gets every output of unchanged-gender speakers (same bytes + mtime, cache entries valid),
    none of the relabelled speaker; `provisional` counts only relabelled speakers' outputs."""
    from shared.eval import evalsets, fork_v2, run
    relabel_v2(fake_repo["sets"], "spk0", "female")
    evalsets.gender_changed_utts.cache_clear()          # relabelled after the fixture cleared it
    sid = "b_km_knnvc_kmpool_samegender"
    _copy_system(fake_repo, sid)
    past = time.time() - 3600
    for f in (fake_repo["results"] / sid / "eval_audio").glob("*.wav"):
        os.utime(f, (past, past))
    _run(monkeypatch, run, "--system", sid, "--metrics", "asv,cer", "--splits", "dev,test")
    m = json.loads((fake_repo["results"] / sid / "metrics.json").read_text())
    assert m["provisional"].startswith("5 eval outputs")              # spk0's 5 test utts only
    monkeypatch.setattr(fork_v2, "RESULTS", fake_repo["results"])
    _run(monkeypatch, fork_v2, sid)
    dst = fake_repo["results"] / f"{sid}_v2" / "eval_audio"
    names = {f.stem for f in dst.glob("*.wav")}
    assert not any(n.startswith("spk0_") for n in names) and len(names) == len(fake_repo["utts"]) - 5
    # the owner now converts only spk0 (here: a copy made "after the freeze"), and the harness reuses the cache
    for u in (u for u in fake_repo["utts"] if u["speaker"] == "spk0"):
        shutil.copy(fake_repo["root"] / u["path"], dst / f"{u['utt_id']}.wav")
    calls = []
    from shared.eval import models
    orig = models.ecapa_embed
    monkeypatch.setattr(models, "ecapa_embed", lambda ps: (calls.append(len(ps)), orig(ps))[1])
    _run(monkeypatch, run, "--system", f"{sid}_v2", "--metrics", "asv", "--splits", "dev,test")
    assert sum(calls) == 5                                             # only spk0's outputs were embedded
    assert "provisional" not in json.loads((fake_repo["results"] / f"{sid}_v2" / "metrics.json").read_text())


def test_partial_rerun_keeps_headline_precision(fake_repo, fake_models, monkeypatch):
    """A partial rerun (--metrics asv) must not re-round the 4-digit details into the headline (ρF0 0.6275 → 0.627)."""
    from shared.eval import run
    _copy_system(fake_repo, "sysB")
    _run(monkeypatch, run, "--system", "sysB", "--metrics", "asv,cer,f0")
    p = fake_repo["results"] / "sysB" / "metrics.json"
    m = json.loads(p.read_text())
    m["rho_f0"] = 0.628                                                   # the true 3-digit headline …
    m["details"]["test"]["rho_f0"] = 0.6275                               # … of a value stored as 0.6275
    p.write_text(json.dumps(m))
    _run(monkeypatch, run, "--system", "sysB", "--metrics", "asv")
    assert json.loads(p.read_text())["rho_f0"] == 0.628
