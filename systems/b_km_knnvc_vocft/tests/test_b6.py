"""B6 tests on synthetic tensors/audio (no data/ except the kNN-VC code clone, no weights, no network).

    .venvs/eval/bin/python -m pytest systems/b_km_knnvc_vocft/tests -q

Upstream modules come from the kNN-VC clone at data/b_agent/knn-vc (c616845, B1's location; tests needing it
are skipped if it is absent). All networks are randomly initialized.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
KNNVC = REPO / "data" / "b_agent" / "knn-vc"
sys.path.insert(0, str(REPO))
needs_knnvc = pytest.mark.skipif(not (KNNVC / "hifigan" / "models.py").exists(), reason="kNN-VC clone missing")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"b6_{name}_test", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pack, pm, ft, b6 = _load("pack_bundle"), _load("prematch"), _load("finetune"), _load("anonymize")


# ------------------------------------------------------------------ pack_bundle: speakers, split, shard choice

def test_speaker_roles_with_the_real_role_map():
    roles = pd.read_csv(REPO / "shared" / "sets" / "roles.csv")
    evals = set(pd.read_csv(REPO / "shared" / "sets" / "eval_v1" / "speakers.csv").speaker)
    pool = {r.speaker.removeprefix("ddd-"): r.gender for r in roles[roles.role == "target_pool_km"].itertuples()}
    pack.check_speakers(pool, roles, evals)                          # all DDD pool speakers pass
    an_eval = sorted(evals)[0]
    with pytest.raises(SystemExit, match="refusing"):
        pack.check_speakers({**pool, an_eval: "male"}, roles, evals)  # an eval speaker is refused
    with pytest.raises(SystemExit, match="refusing"):
        pack.check_speakers({"x-unknown": "male"}, roles, evals)      # not target_pool_km


def test_split_is_deterministic_and_order_free():
    ids = [f"spk/{i:05d}" for i in range(100)]
    a = pack.split_clips(ids)
    assert a == pack.split_clips(list(reversed(ids)))
    assert sum(v == "val" for v in a.values()) == 5
    small = pack.split_clips(["s/1", "s/2", "s/3"])
    assert sum(v == "val" for v in small.values()) == 2 and sum(v == "train" for v in small.values()) == 1


def test_next_shard_rarest_speaker_first():
    idx = pd.DataFrame({"shard": ["a", "b", "c", "c"], "speaker_id": ["s1", "s1", "s2", "s1"],
                        "seconds": [100.0, 300.0, 50.0, 20.0]})
    need = {"s1": 10.0, "s2": 10.0}
    assert pack.next_shard(idx, need, set()) == ("s2", "c")          # s2 has the least audio in total
    assert pack.next_shard(idx, {"s1": 10.0, "s2": 0}, set()) == ("s1", "b")
    need = {"s1": 0, "s2": 5.0}
    assert pack.next_shard(idx, need, {"c"}) == (None, None) and need["s2"] == 0   # exhausted → stop


# ------------------------------------------------------------------ prematch

def test_pad_to_hop_matches_upstream():
    for n, padded in ((16000, 16320), (16001, 16320), (319, 320), (320, 640)):
        assert pm.pad_to_hop(torch.zeros(1, n)).shape[-1] == padded


def test_fast_cosine_dist_is_one_minus_cosine():
    a, b = torch.randn(7, 16), torch.randn(11, 16)
    ref = 1 - torch.nn.functional.cosine_similarity(a[:, None], b[None], dim=-1)
    assert torch.allclose(pm.fast_cosine_dist(a, b), ref, atol=1e-5)


def test_prematch_uses_other_clips_only_and_topk_mean():
    g = torch.Generator().manual_seed(0)
    feats = {"s/a": torch.randn(20, 8, generator=g), "s/c": torch.randn(15, 8, generator=g)}
    feats["s/b"] = feats["s/a"] + 0.01 * torch.randn(20, 8, generator=g)   # near-copy of a
    out = pm.prematch_speaker(feats, topk=4)
    for cid, f in feats.items():
        others = torch.cat([feats[o] for o in sorted(feats) if o != cid])
        sim = torch.nn.functional.cosine_similarity(f[:, None], others[None], dim=-1)
        expect = others[sim.topk(4, dim=-1).indices].mean(1)
        assert out[cid].shape == f.shape and torch.allclose(out[cid], expect, atol=1e-5)
    # a's own frames are excluded: its nearest neighbours are b's near-copies, never a itself
    assert not torch.allclose(out["s/a"], feats["s/a"], atol=1e-3)
    with pytest.raises(ValueError):
        pm.prematch_speaker({"s/a": feats["s/a"]})


@needs_knnvc
def test_layer6_frame_count_with_upstream_wavlm():
    """Random-init WavLM (upstream class, small config): frames = padded_len/320 − 1 = floor(len/320), the
    alignment MelDataset assumes (frame i ↔ samples [320 i, 320 i + 320))."""
    sys.path.insert(0, str(KNNVC))
    from wavlm.WavLM import WavLM, WavLMConfig
    w = WavLM(WavLMConfig({"encoder_layers": 6, "encoder_embed_dim": 64, "encoder_ffn_embed_dim": 128,
                           "encoder_attention_heads": 4, "conv_pos": 16, "conv_pos_groups": 4})).eval()
    for n in (16000, 16001, 23999, 7040):
        f = pm.layer6(w, torch.randn(n))
        assert f.shape == (n // 320, 64)


# ------------------------------------------------------------------ dataset pairing + fine-tuning loop

def _tiny_corpus(root: Path, n_spk=2, n_clips=3, seconds=1.2, dim=1024, ramp=False):
    rows = []
    for s in range(n_spk):
        for c in range(n_clips):
            cid = f"spk{s}/{c:03d}"
            n = int(seconds * 16000)
            wav = (np.arange(n) / n).astype(np.float32) * 0.5 if ramp else \
                (0.3 * np.sin(2 * np.pi * (150 + 40 * s) * np.arange(n) / 16000)).astype(np.float32)
            (root / "clips" / f"spk{s}").mkdir(parents=True, exist_ok=True)
            sf.write(root / "clips" / f"{cid}.flac", wav, 16000, format="FLAC", subtype="PCM_16")
            frames = n // 320
            feat = torch.arange(frames, dtype=torch.float32)[:, None].repeat(1, dim) if ramp else torch.randn(frames, dim)
            (root / "feats" / f"spk{s}").mkdir(parents=True, exist_ok=True)
            torch.save(feat.half(), root / "feats" / f"{cid}.pt")
            rows.append({"clip_id": cid, "speaker": f"spk{s}", "gender": "male", "seconds": n / 16000,
                         "split": "val" if c == 0 else "train", "source": "test",
                         "audio_path": f"{cid}.flac", "feat_path": f"{cid}.pt"})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root


@needs_knnvc
def test_upstream_meldataset_pairs_frames_with_samples(tmp_path):
    models, meldataset, h = ft.upstream(KNNVC)
    _tiny_corpus(tmp_path, ramp=True)                 # feature of frame i = i; audio = sample ramp
    train, val, _ = ft.datasets(meldataset, h, tmp_path, tmp_path / "feats", 24)
    for k in range(5):
        x, y, _, y_mel = train[k % len(train)]
        start = int(x[0, 0])                            # first frame index of the crop
        assert x.shape == (22, 1024) and y.shape == (7040,) and y_mel.shape == (80, 22)
        assert torch.equal(x[:, 0], torch.arange(start, start + 22, dtype=torch.float32))
        n = int(1.2 * 16000)
        np.testing.assert_allclose(y.numpy(), (np.arange(start * 320, start * 320 + 7040) / n) * 0.5, atol=1e-4)
    x, y, _, y_mel = val[0]                              # validation: whole clip, frames = floor(len/320)
    assert x.shape[0] == y_mel.shape[-1] == len(y) // 320


def _released_g(path, h, models, seed=0):
    torch.manual_seed(seed)
    torch.save({"generator": models.Generator(h).state_dict()}, path)
    return path


@needs_knnvc
def test_finetune_runs_saves_selects_and_resumes(tmp_path, capsys):
    models, _, h = ft.upstream(KNNVC)
    _tiny_corpus(tmp_path)
    g0 = _released_g(tmp_path / "prematch_g_test.pt", h, models)
    args = ["--knnvc_dir", str(KNNVC), "--data_dir", str(tmp_path), "--feat_dir", str(tmp_path / "feats"),
            "--ckpt_dir", str(tmp_path / "ck"), "--released_g", str(g0), "--device", "cpu", "--batch_size", "2",
            "--num_workers", "0", "--eval_every", "1", "--log_every", "1"]
    rep = ft.main(args + ["--max_steps", "2"])
    assert rep["steps_done"] == 2 and set(rep["history"]) == {"0", "1", "2"}
    assert all(np.isfinite(v) for v in rep["history"].values())
    assert rep["init_discriminators"] == "fresh" and rep["data"]["train_clips"] == 4 and rep["data"]["val_clips"] == 2
    log = [json.loads(l) for l in (tmp_path / "ck" / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [1, 2] and all(np.isfinite(r["gen_total"]) for r in log)
    best = torch.load(tmp_path / "ck" / "best_g.pt", weights_only=False)
    assert best["step"] == rep["best_step"] and best["val_mel_l1"] == rep["best_val_mel_l1"]
    last = torch.load(tmp_path / "ck" / "last.pt", weights_only=False)
    init = torch.load(g0, weights_only=False)["generator"]
    changed = [k for k in init if not torch.equal(init[k], last["G"][k])]
    assert len(changed) > 0.9 * len(init)                # the generator really trained
    rep2 = ft.main(args + ["--max_steps", "3"])          # resume from last.pt
    assert "resumed at step 2" in capsys.readouterr().out
    assert rep2["steps_done"] == 3 and set(rep2["history"]) == {"0", "1", "2", "3"}


@needs_knnvc
def test_finetune_with_released_discriminators(tmp_path):
    models, _, h = ft.upstream(KNNVC)
    _tiny_corpus(tmp_path)
    g0 = _released_g(tmp_path / "g.pt", h, models)
    nets, _ = ft.build(models, h, torch.device("cpu"), g0)       # an upstream-format do_ file
    torch.save({"mpd": nets["mpd"].state_dict(), "msd": nets["msd"].state_dict(), "optim_g": nets["optim_g"].state_dict(),
                "optim_d": nets["optim_d"].state_dict(), "steps": 2500000, "epoch": 1401}, tmp_path / "do.pt")
    rep = ft.main(["--knnvc_dir", str(KNNVC), "--data_dir", str(tmp_path), "--feat_dir", str(tmp_path / "feats"),
                   "--ckpt_dir", str(tmp_path / "ck"), "--released_g", str(g0), "--released_do", str(tmp_path / "do.pt"),
                   "--device", "cpu", "--batch_size", "2", "--num_workers", "0", "--max_steps", "1"])
    assert rep["init_discriminators"].startswith("released (upstream steps 2500000")


# ------------------------------------------------------------------ anonymize: vocoder swap (no B1 data needed)

@needs_knnvc
def test_swap_vocoder_loads_the_checkpoint(tmp_path):
    models, _, h = ft.upstream(KNNVC)
    torch.manual_seed(1)
    released = models.Generator(h)
    released.remove_weight_norm()
    knn = SimpleNamespace(hifigan=released, h=h)
    ck = _released_g(tmp_path / "best_g.pt", h, models, seed=7)
    ref = models.Generator(h)
    ref.load_state_dict(torch.load(ck, weights_only=False)["generator"])
    ref.eval(), ref.remove_weight_norm()
    b6.swap_vocoder(knn, ck)
    x = torch.randn(1, 10, 1024)
    with torch.no_grad():
        assert torch.allclose(knn.hifigan(x), ref(x), atol=1e-6)
        assert not torch.allclose(knn.hifigan(x), released(x), atol=1e-3)
    first = knn.hifigan
    b6.swap_vocoder(knn, ck)
    assert knn.hifigan is first                           # loaded once per checkpoint


def test_missing_checkpoint_fails_before_loading_models(tmp_path):
    with pytest.raises(FileNotFoundError, match="fine-tuned vocoder missing"):
        b6.anonymize(str(tmp_path / "in.wav"), str(tmp_path / "out.wav"), checkpoint=str(tmp_path / "none.pt"))
