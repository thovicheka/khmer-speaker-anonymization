"""systems/a_en_vpc_b5/anonymize.py (A10, VPC B5): target selection and wrapper I/O, without SA-toolkit or weights.

The SA-toolkit model is replaced by a stand-in with the same attributes/methods the VPC module uses (`spk`, `get_f0`,
`set_f0`, `convert`); these tests say nothing about the real model.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import soundfile as sf

from conftest import load_module

b5 = load_module("a_en_vpc_b5_anon", "systems/a_en_vpc_b5/anonymize.py")    # no torch/satools at import

SPEAKERS = sorted(str(s) for s in range(1000, 1247))                       # 247 one-hot classes, like the VPC comment


def test_vpc_tags_are_the_configured_ones():
    # VPC 2024 configs/anon_asrbn.yaml and VPC 2026 configs/track1/anon_asrbn.yaml: "This is B5" / "This is B6"
    assert b5.TAG_B5 == "hifigan_bn_tdnnf_wav2vec2_vq_48_v1"
    assert b5.TAG_B6 == "hifigan_bn_tdnnf_600h_vq_48_v1"
    assert b5.RELEASE_URL.format(tag=b5.TAG_B5) == \
        "https://github.com/deep-privacy/SA-toolkit/releases/download/hifigan_bn_tdnnf_wav2vec2_vq_48_v1/final.pt"


def test_random_per_utt_selection_is_seeded_uniform_and_from_the_model():
    from a_common.runner import stable_seed
    picks = [b5.pick_target(stable_seed(f"utt_{i}"), SPEAKERS) for i in range(5000)]
    assert set(picks) <= set(SPEAKERS)
    counts = Counter(picks)
    assert len(counts) > 0.95 * len(SPEAKERS)                            # covers (almost) every class
    assert max(counts.values()) < 60                                     # ~20 expected per class: no strong bias
    assert picks[:50] == [b5.pick_target(stable_seed(f"utt_{i}"), SPEAKERS) for i in range(50)]   # deterministic
    assert b5.pick_target(1, SPEAKERS) == b5.pick_target(1, tuple(SPEAKERS))


class _StandInB5:
    """Same surface as the released model as used by VPC's anonymise_dir.py: spk, get_f0(Wav), set_f0, convert."""

    def __init__(self):
        self.spk = SPEAKERS
        self.calls = []
        self.f0 = None

    def to(self, device):
        return self

    def eval(self):
        return self

    def get_f0(self, wavinfo):
        import torch
        self.calls.append(("get_f0", tuple(wavinfo.wav.shape)))
        return torch.ones(1, 1, wavinfo.wav.shape[-1] // 320)            # (1, 1, frames), squeezed by the wrapper

    def set_f0(self, f0):
        self.calls.append(("set_f0", tuple(f0.shape)))
        self.f0 = f0

    def convert(self, x, target):
        import torch
        self.calls.append(("convert", tuple(x.shape), list(target)))
        n = x.shape[-1] + 77                                             # vocoder output a bit longer than the input
        return 0.1 * torch.randn(1, n)                                   # observable seeding


@pytest.fixture
def stand_in():
    pytest.importorskip("torch")
    m = _StandInB5()
    old = dict(b5._models)
    b5._models.clear()
    b5._models[(b5.TAG_B5, "")] = m
    yield m
    b5._models.clear()
    b5._models.update(old)


@pytest.mark.parametrize("sr,channels", [(16000, 1), (44100, 2), (22050, 1)])
def test_b5_wrapper_io(stand_in, make_wav, tmp_path, sr, channels):
    from a_common.runner import stable_seed
    src = make_wav(sr, 2.0, channels)
    r = b5.anonymize(str(src), str(tmp_path / "a.wav"), utt_id="iany_x_1")
    assert r == {"target": b5.pick_target(stable_seed("iany_x_1"), SPEAKERS), "n_targets": 247}
    n16 = int(np.ceil(sf.info(src).frames * 16000 / sr))
    info = sf.info(tmp_path / "a.wav")
    assert (info.samplerate, info.channels, info.subtype, info.frames) == (16000, 1, "PCM_16", n16)   # trimmed
    assert stand_in.calls[:3] == [("get_f0", (1, n16)), ("set_f0", (1, n16 // 320)),
                                  ("convert", (1, n16), [r["target"]])]
    b5.anonymize(str(src), str(tmp_path / "b.wav"), utt_id="iany_x_1")
    b5.anonymize(str(src), str(tmp_path / "c.wav"), item={"utt_id": "iany_x_2"}, target="1069")
    a, b, c = (sf.read(tmp_path / f"{n}.wav")[0] for n in "abc")
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert stand_in.calls[-1][2] == ["1069"]                             # explicit target passed through


def test_b5_live_call_without_utt_id_is_seeded_from_audio(stand_in, make_wav, tmp_path):
    src = make_wav(16000, 1.5, seed=3)
    r1 = b5.anonymize(str(src), str(tmp_path / "a.wav"))
    r2 = b5.anonymize(str(src), str(tmp_path / "b.wav"))
    assert r1 == r2 and (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()
