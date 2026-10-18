"""Batch-run a_zh_seedvc (Seed-VC v1, random LibriSpeech target) on demo_v1 + eval_v1 → results/a_zh_seedvc/.

  .venvs/a_zh_seedvc/bin/python systems/a_zh_seedvc/run.py [--set demo_v1] [--overwrite]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import SEEDVC_COMMIT, V1, _load, anonymize, device  # noqa: E402

CARD = {
    "id": "a_zh_seedvc",
    "name": "Seed-VC v1 (zero-shot VC to a random English voice)",
    "track": "A",
    "origin_language": "zh",
    "family": "voice-conversion",
    "how_it_works": "A Whisper-small encoder extracts what is said; a diffusion transformer then 'paints' "
                    "the speech again in the voice of a 20-second sample of a randomly chosen English "
                    "speaker, and a BigVGAN vocoder turns it into audio.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2411.09943",
               "code": "https://github.com/Plachtaa/seed-vc",
               "weights": "https://huggingface.co/Plachta/Seed-VC"},
    "license": "GPL-3.0 (code + weights); targets from LibriSpeech (CC-BY-4.0)",
    "params": {**V1, "model": "seed-uvit-whisper-small-wavenet (DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth)",
               "target_pool": "LibriSpeech test-clean, 40 speakers (20F/20M), first ~20 s of each speaker",
               "target_selection": "random speaker per utterance (any gender), seeded with hash(utt_id)",
               "seed": "torch/numpy seeded with hash(utt_id) per utterance", "code_commit": SEEDVC_COMMIT},
    "device_tested": None,
    "rtf": None,
    "live_demo": False,
    "entrypoint": "systems/a_zh_seedvc/anonymize.py:anonymize",
    "status": "done",
    "notes": "Official SeedVCWrapper with the README v1 settings (25 diffusion steps, cfg 0.7, no F0 "
             "conditioning). Repo archived 2025; pinned commit. Output 22.05 kHz resampled to 16 kHz. "
             "The authors publish no VPC-style privacy numbers.",
}


def setup(args):
    _load("v1")
    CARD["device_tested"] = f"Apple M3 Pro ({device().type.upper()})"


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup)
