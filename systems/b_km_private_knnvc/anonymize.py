"""b_km_private_knnvc: Private kNN-VC with a KHMER phone predictor + KHMER duration predictor (RQ3b).
Baseline = A4 `a_en_private_knnvc` (English predictors, 4 English LibriTTS targets).

Private kNN-VC (Franzreb et al., Interspeech 2025, https://arxiv.org/abs/2505.17584, MIT,
github.com/carlosfranzreb/private_knnvc @ 39e7570) anonymizes two things kNN-VC leaves untouched:
  * rhythm: each phone's duration becomes 0.7 × predicted + 0.3 × real (duration_prediction_weight 0.7)
  * phonetic detail: each frame is replaced by the nearest of 16 k-means centres of the SAME phone
    in the target voice (n_phone_clusters 16)
Both rely on a frame-level phone predictor (WavLM layer 24 → phone) and a duration predictor (phone →
frames). The released ones are ENGLISH (SUPERB LibriSpeech phones, LJSpeech durations), so on Khmer
they anonymize English phone guesses with English durations. B3 replaces them with Khmer ones trained on
kfa forced alignments of DDD speech (prepare_data.py, train_predictors.py).

Everything else is the authors' code unchanged (WavLM-Large layers 6 + 24, their HiFi-GAN, their
`convert_vecs`), with A4's settings: dur_w 0.7, 16 clusters, same-gender random target per utterance.

Variants (params):
  predictors="km" | "en"   Khmer (B3) | the released English ones (ablation: isolates the predictor change)
  targets="km"             17 Khmer DDD pool speakers (systems/b_km_knnvc_kmpool), phone-clustered with the
                           SAME predictor that is used at inference (as the authors do)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[2]
PKNN = REPO / "data" / "b_agent" / "private_knnvc"                 # authors' repo @ 39e7570 + v1.0.0 checkpoints
KM = REPO / "data" / "b_agent" / "private_knnvc_km"                # Khmer predictors (train_predictors.py)
POOL = REPO / "data" / "b_agent" / "ddd_pool"                      # Khmer target pool (B1 build_pool.py)
PKNN_COMMIT = "39e7570834534ab7ee3e30a15047ee6ba67a9e9e"
DUR_W, N_CLUSTERS, SR = 0.7, 16, 16000
N_KM_CLASSES = 32

_conv: dict = {}


@contextmanager
def _in_repo():
    old = os.getcwd()
    os.chdir(PKNN)
    try:
        yield
    finally:
        os.chdir(old)


class _Model:
    """Holds the authors' modules; `convert_vecs` is borrowed unchanged from demo_model.Converter."""

    def __init__(self, predictors: str, device: str = "cpu"):
        sys.path.insert(0, str(PKNN))
        import demo_model
        from hifigan import AttrDict, Generator
        from private_knnvc.conv_decoder import load_model
        from wavlm.wavlm_model import WavLM, WavLMConfig
        self.convert_vecs = demo_model.Converter.convert_vecs.__get__(self)
        self.device, self.dur_w, self.n_phone_clusters = device, DUR_W, N_CLUSTERS
        with _in_repo():
            ck = torch.load(demo_model.WAVLM_CKPT, map_location=device, weights_only=False)
            self.wavlm = WavLM(WavLMConfig(ck["cfg"]))
            self.wavlm.load_state_dict(ck["model"])
            self.wavlm.eval()
            self.hifigan = Generator(AttrDict(json.load(open(demo_model.HIFIGAN_CFG))))
            self.hifigan.load_state_dict(torch.load(demo_model.HIFIGAN_CKPT, map_location=device,
                                                    weights_only=False)["generator"])
            self.hifigan.eval()
            self.hifigan.remove_weight_norm()
            if predictors == "en":
                self.phone_predictor = load_model(demo_model.PHONE_DECODER_CKPT, device)
                self.duration_predictor = load_model(demo_model.DURATION_DECODER_CKPT, device)
                self.n_classes = self.phone_predictor.proj.out_features
            else:
                pm = load_model(str(KM / "phone_decoder_km.pt"), device)
                # class 32 is the CTC blank used in training; never output it as a phone
                self.phone_predictor = lambda x: pm(x)[..., :N_KM_CLASSES]
                self.duration_predictor = load_model(str(KM / "duration_decoder_km.pt"), device)
                self.n_classes = N_KM_CLASSES
        self.predictors = predictors
        self.targets, self.target_gender = self._load_targets()

    @torch.inference_mode()
    def layers(self, wav: torch.Tensor):
        _, all_f = self.wavlm.extract_features(wav, ret_layer_results=True, output_layer=24)[0]
        return torch.stack([all_f[l][0].transpose(0, 1) for l in (6, 24)])   # 2 x 1 x T x 1024

    def _load_targets(self):
        """Per pool speaker: (n_classes, 16, 1024) k-means centres of layer-6 frames per predicted phone."""
        from sklearn.cluster import KMeans
        pool = json.loads((POOL / "pool.json").read_text())["speakers"]
        cache = KM / f"target_feats_{self.predictors}pred"
        cache.mkdir(parents=True, exist_ok=True)
        feats = {}
        for spk in sorted(pool):
            p = cache / f"{spk}.pt"
            if p.exists():
                feats[spk] = torch.load(p)
                continue
            per_phone = [[] for _ in range(self.n_classes)]
            for f in sorted((POOL / spk).glob("*.wav")):
                wav, _ = sf.read(f, dtype="float32")
                l6, l24 = self.layers(torch.from_numpy(wav)[None])
                with torch.inference_mode():
                    ph = self.phone_predictor(l24).argmax(-1)[0]
                for i, c in enumerate(ph.tolist()):
                    per_phone[c].append(l6[0, i])
            centres = []
            for c, fs in enumerate(per_phone):   # same handling as the authors' Converter
                if not fs:
                    centres.append(torch.zeros(N_CLUSTERS, 1024))
                    continue
                x = torch.stack(fs)
                if x.shape[0] < N_CLUSTERS:
                    x = torch.cat([x] * (N_CLUSTERS // x.shape[0] + 1))
                km = KMeans(n_clusters=N_CLUSTERS, n_init="auto", random_state=0).fit(x.numpy())
                centres.append(torch.tensor(km.cluster_centers_, dtype=torch.float))
            feats[spk] = torch.stack(centres)
            torch.save(feats[spk], p)
            print(f"  target {spk}: {sum(len(f) for f in per_phone)} frames clustered", flush=True)
        return feats, pool

    @torch.inference_mode()
    def run(self, wav: np.ndarray, target: str) -> np.ndarray:
        src = self.layers(torch.from_numpy(wav)[None])
        conv = self.convert_vecs(src, [src.shape[2]], [self.targets[target]])[0]
        return self.hifigan(conv.unsqueeze(0)).squeeze().numpy()


def model(predictors: str) -> _Model:
    if predictors not in _conv:
        torch.manual_seed(0)
        _conv[predictors] = _Model(predictors)
    return _conv[predictors]


def pick_target(m: _Model, seed_text: str, gender: str | None) -> str:
    cands = sorted(s for s, g in m.target_gender.items() if g == gender) or sorted(m.target_gender)
    seed = int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16)
    return cands[int(np.random.default_rng(seed).integers(len(cands)))]


def anonymize(in_wav: str, out_wav: str, predictors: str = "km", target: str | None = None,
              utt: dict | None = None) -> dict:
    m = model(predictors)
    wav, sr = sf.read(in_wav, dtype="float32")
    assert sr == SR and wav.ndim == 1
    seed_text = (utt or {}).get("utt_id") or hashlib.sha256(wav.tobytes()).hexdigest()
    target = target or pick_target(m, seed_text, (utt or {}).get("gender"))
    out = m.run(wav, target)
    out = 0.95 * out / (np.abs(out).max() + 1e-9)          # peak-normalize, as A4 (write_16k mode="peak")
    sf.write(out_wav, out.astype(np.float32), SR, subtype="PCM_16")
    return {"target": target, "target_gender": m.target_gender[target]}
