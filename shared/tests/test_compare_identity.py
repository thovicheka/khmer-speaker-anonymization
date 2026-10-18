"""shared/eval/compare.py (paired speaker-bootstrap deltas from the eval caches) and shared/eval/identity.py."""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import fake_embedding, synth_voice, write_wav


def _write_cache(results, sid, emb, hyp):
    d = {f"asv:{u}": {"sig": "0:0", "v": [float(x) for x in v]} for u, v in emb.items()}
    d.update({f"asr:{u}": {"sig": "0:0", "v": t} for u, t in hyp.items()})
    p = results / sid / "eval_cache" / "features.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False))


@pytest.fixture
def caches(fake_repo):
    """original + 'good' (≈ original voice, perfect text) + 'anon' (random voices, one char lost per utt)."""
    root, res = fake_repo["root"], fake_repo["results"]
    utts = [u for u in fake_repo["utts"] if u["split"] == "test"]
    rng = np.random.default_rng(0)
    orig = {u["utt_id"]: fake_embedding(str(root / u["path"])) for u in utts}
    good = {}
    for k, v in orig.items():
        w = v + 0.05 * rng.standard_normal(v.size)
        good[k] = w / np.linalg.norm(w)
    anon = {k: (lambda w: w / np.linalg.norm(w))(rng.standard_normal(192)) for k in orig}
    texts = {u["utt_id"]: u["text"] for u in utts if u["role"] == "trial"}
    _write_cache(res, "original", orig, texts)
    _write_cache(res, "good", good, texts)
    _write_cache(res, "anon", anon, {k: t[1:] for k, t in texts.items()})
    return {"orig": orig, "good": good, "anon": anon, "texts": texts}


def _run_compare(monkeypatch, capsys, a, b, n_boot=200, *extra):
    from shared.eval import compare
    monkeypatch.setattr(sys, "argv", ["compare", a, b, "--split", "test", "--n-boot", str(n_boot), *extra])
    compare.main()
    return json.loads(capsys.readouterr().out)


def test_observed_deltas_match_harness_numbers(fake_repo, caches, monkeypatch, capsys):
    from shared.eval import run
    from shared.eval.scoring import corpus_cer
    sets = fake_repo["sets"] / "eval_v1"
    utts = pd.read_csv(sets / "utts.csv")
    utts = utts[utts.split == "test"]
    trials = pd.read_csv(sets / "trials_test.csv")
    cer_set = pd.read_csv(sets / "cer_test.csv")

    def harness_eer(sys_emb, enroll_emb):
        return run.eer_block(trials, run.score_trials(trials, run.speaker_models(enroll_emb, utts), sys_emb), ci=False)["eer"]

    out = _run_compare(monkeypatch, capsys, "good", "anon")
    for att, enr in (("ignorant", lambda s: caches["orig"]), ("lazy", lambda s: caches[s])):
        exp = harness_eer(caches["anon"], enr("anon")) - harness_eer(caches["good"], enr("good"))
        assert out[f"delta_eer_{att}"]["observed"] == pytest.approx(round(exp, 2), abs=0.011)
    refs = list(cer_set.text)
    exp_cer = corpus_cer(refs, [t[1:] for t in refs]) - corpus_cer(refs, refs)
    assert out["delta_cer"]["observed"] == pytest.approx(round(exp_cer, 2), abs=0.011)
    # clear effect → CI excludes 0 on the right side, and the share of resamples with Δ ≤ 0 is ~0
    assert out["delta_eer_ignorant"]["ci95"][0] > 0 and out["delta_cer"]["ci95"][0] > 0
    assert out["delta_cer"]["share_le_0"] == 0.0
    assert out["n_speakers"] == 6


def test_compare_is_deterministic(fake_repo, caches, monkeypatch, capsys):
    a = _run_compare(monkeypatch, capsys, "good", "anon")
    assert a == _run_compare(monkeypatch, capsys, "good", "anon")


def test_system_vs_itself_gives_zero(fake_repo, caches, monkeypatch, capsys):
    out = _run_compare(monkeypatch, capsys, "anon", "anon", n_boot=50)
    for k in ("eer_ignorant", "eer_lazy", "cer"):      # ΔCER used to be left out when a == b (fixed 2026-10-03)
        assert out[f"delta_{k}"]["observed"] == 0.0 and out[f"delta_{k}"]["ci95"] == [0.0, 0.0]
    assert "coverage" not in out


# ------------------------------------------------------------------ partial coverage (run.py --allow-partial)

def _drop(results, sid, utt_ids, keys=("asv", "asr")):
    p = results / sid / "eval_cache" / "features.json"
    d = json.loads(p.read_text())
    for u in utt_ids:
        for k in keys:
            d.pop(f"{k}:{u}", None)
    p.write_text(json.dumps(d, ensure_ascii=False))


def test_partial_system_fails_with_clear_message(fake_repo, caches, monkeypatch, capsys):
    _drop(fake_repo["results"], "anon", ["spk0_u4", "spk3_u0"])
    with pytest.raises(SystemExit, match=r"anon: 2/30 test utterances without an ECAPA embedding.*--allow-partial"):
        _run_compare(monkeypatch, capsys, "good", "anon")


def test_system_without_cer_keeps_eer_and_leaves_out_cer(fake_repo, caches, monkeypatch, capsys):
    _drop(fake_repo["results"], "anon", list(caches["texts"]), keys=("asr",))   # evaluated with --metrics asv
    out = _run_compare(monkeypatch, capsys, "good", "anon", n_boot=50)
    assert "delta_eer_lazy" in out and "delta_cer" not in out and "anon" in out["note"]


def test_common_coverage_is_runpy_partial_rule(fake_repo, fake_models, monkeypatch, capsys):
    """'part' misses 1 trial and 1 enrollment utterance (evaluated by run.py with --allow-partial). compare
    --allow-partial must score both systems on part's coverage, so Δ = part's run.py value − original's value
    on that coverage."""
    import pandas as pd

    from conftest import synth_voice, write_wav
    from shared.eval import run
    from shared.eval.scoring import corpus_cer
    res, root = fake_repo["results"], fake_repo["root"]
    (res / "original").mkdir(parents=True)
    for u in fake_repo["utts"]:                   # each utterance gets another speaker's voice → EER well above 0
        i, j = int(u["speaker"][3:]), int(u["utt_id"].rsplit("_u", 1)[1])
        write_wav(res / "part" / "eval_audio" / f"{u['utt_id']}.wav", synth_voice((i + j) % 6, 2.0, seed=j))
    gone = ["spk0_u4", "spk3_u0"]                 # a trial utt and an enrollment utt
    for g in gone:
        (res / "part" / "eval_audio" / f"{g}.wav").unlink()

    def harness(*argv):
        monkeypatch.setattr(sys, "argv", ["run", *argv])
        run.main()
    harness("--system", "original", "--metrics", "asv,cer")
    harness("--system", "part", "--metrics", "asv,cer", "--allow-partial")
    part = json.loads((res / "part" / "metrics.json").read_text())["details"]["test"]
    assert part["coverage"] == "28/30"
    capsys.readouterr()

    with pytest.raises(SystemExit, match="part: 2/30"):
        _run_compare(monkeypatch, capsys, "original", "part")
    out = _run_compare(monkeypatch, capsys, "original", "part", 100, "--allow-partial")

    # the original row restricted to part's coverage, computed independently with run.py's own functions
    sets = fake_repo["sets"] / "eval_v1"
    utts = pd.read_csv(sets / "utts.csv")
    utts = utts[(utts.split == "test") & ~utts.utt_id.isin(gone)]
    trials = pd.read_csv(sets / "trials_test.csv")
    trials = trials[trials.trial_utt.isin(utts.utt_id) & trials.enroll_speaker.isin(utts[utts.role == "enroll"].speaker)]
    emb = {u: fake_embedding(str(root / p)) for u, p in zip(utts.utt_id, utts.path)}
    orig_eer = run.eer_block(trials, run.score_trials(trials, run.speaker_models(emb, utts), emb), ci=False)["eer"]
    cer_set = pd.read_csv(sets / "cer_test.csv")
    cer_set = cer_set[~cer_set.utt_id.isin(gone)]
    orig_cer = corpus_cer(list(cer_set.text), list(cer_set.text))
    assert part["asv"]["ignorant"]["eer"] > 10            # the scenario is not degenerate
    for att in ("ignorant", "lazy"):
        assert out[f"delta_eer_{att}"]["observed"] == pytest.approx(round(part["asv"][att]["eer"] - orig_eer, 2), abs=0.011)
    assert out["delta_cer"]["observed"] == pytest.approx(round(part["cer"] - orig_cer, 2), abs=0.011)
    cov = out["coverage"]
    assert cov["n_utts"] == 28 and cov["n_cer_utts"] == 17 and cov["missing"] == {"part": {"ecapa": gone, "asr": ["spk0_u4"]}}
    assert cov["n_same_gender_trials"] == part["n_trials"]


def test_identity_copies_bytes(tmp_path):
    from shared.eval.identity import anonymize
    src = write_wav(tmp_path / "a.wav", synth_voice(0, 0.5))
    anonymize(str(src), str(tmp_path / "b.wav"))
    assert (tmp_path / "b.wav").read_bytes() == src.read_bytes()
