"""shared/eval/run.py end to end on the tiny set, with the ECAPA and ASR models replaced by fakes (no download).
F0 (pyworld) is real. Checks the metrics.json contract (TASKS §1.4), the dev-only mode used by the B5 sweep,
and the partial-coverage guard."""

import json
import shutil
import sys

import pytest

pytest.importorskip("torch")


def _run(monkeypatch, *argv):
    from shared.eval import run
    monkeypatch.setattr(sys, "argv", ["run", *argv])
    run.main()


def _copy_system(fake_repo, sid):
    for u in fake_repo["utts"]:
        dst = fake_repo["results"] / sid / "eval_audio" / f"{u['utt_id']}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(fake_repo["root"] / u["path"], dst)


def test_metrics_contract_original_and_system(fake_repo, fake_models, monkeypatch):
    from shared.eval.scoring import corpus_cer
    (fake_repo["results"] / "original").mkdir(parents=True)
    _run(monkeypatch, "--system", "original", "--metrics", "asv,cer,f0")
    o = json.loads((fake_repo["results"] / "original" / "metrics.json").read_text())
    for k in ("system_id", "eval_set", "date", "n_speakers", "n_trials", "eer_ignorant", "eer_lazy", "eer_semi",
              "eer_ci95", "cer", "cer_original", "utmos", "rho_f0", "demo_similarity", "demo_similarity_against",
              "notes", "details", "harness"):
        assert k in o, k
    assert o["eer_ignorant"] == o["eer_lazy"] and o["cer"] == o["cer_original"] == 0.0 and o["rho_f0"] == 1.0
    assert o["n_speakers"] == 6 and o["n_trials"] == 3 * 6 * 3 and o["eer_semi"] is None
    assert o["utmos"] is None and "eer_semi pending task B7." in o["notes"]

    _copy_system(fake_repo, "sysB")          # identical audio, but the fake ASR drops one char per utterance
    _run(monkeypatch, "--system", "sysB", "--metrics", "asv,cer,f0")
    m = json.loads((fake_repo["results"] / "sysB" / "metrics.json").read_text())
    refs = [u["text"] for u in fake_repo["utts"] if u["split"] == "test" and u["role"] == "trial"]
    assert m["cer"] == pytest.approx(round(corpus_cer(refs, [t[1:] for t in refs]), 2))
    assert m["cer_original"] == 0.0 and m["eer_ignorant"] == o["eer_ignorant"]
    assert m["rho_f0"] == pytest.approx(1.0) and m["details"]["test"]["rho_f0_dtw_fraction"] == 0.0
    assert set(m["details"]["test"]["cer_by_dataset"]) == {"iany", "slr42"}
    assert m["eer_ci95"]["eer_ignorant"] is not None and "eer_semi" not in m["eer_ci95"]


def test_dev_only_run_fills_details_not_headline(fake_repo, fake_models, monkeypatch):
    """What the B5 sweep relies on: --splits dev writes details.dev.{asv.*.eer, cer, cer_original}, headline null."""
    _copy_system(fake_repo, "sweep/pt")      # nested system ids work (results/<a>/<b>/)
    _run(monkeypatch, "--system", "sweep/pt", "--splits", "dev", "--metrics", "asv,cer")
    m = json.loads((fake_repo["results"] / "sweep" / "pt" / "metrics.json").read_text())
    assert m["split"] is None and m["eer_ignorant"] is None and m["cer"] is None
    d = m["details"]["dev"]
    assert d["n_speakers"] == 4 and "test" not in m["details"]
    assert isinstance(d["asv"]["lazy"]["eer"], float) and isinstance(d["cer"], float) and d["cer_original"] == 0.0


def test_missing_outputs_stop_unless_allow_partial(fake_repo, fake_models, monkeypatch):
    _copy_system(fake_repo, "sysC")
    (fake_repo["results"] / "sysC" / "eval_audio" / "spk0_u4.wav").unlink()
    with pytest.raises(SystemExit, match="1/30 eval files missing"):
        _run(monkeypatch, "--system", "sysC", "--metrics", "asv")
    _run(monkeypatch, "--system", "sysC", "--metrics", "asv", "--allow-partial")
    m = json.loads((fake_repo["results"] / "sysC" / "metrics.json").read_text())
    assert m["details"]["test"]["coverage"] == "29/30" and "PARTIAL" in m["notes"]
