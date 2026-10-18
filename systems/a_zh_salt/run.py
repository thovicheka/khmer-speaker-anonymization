"""Batch-run a_zh_salt on demo_v1 + eval_v1 → results/a_zh_salt/.

  .venvs/a_zh_salt/bin/python systems/a_zh_salt/run.py [--splits test] [--overwrite]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import N_SPEAKERS, SALT_COMMIT, TOPK, anonymize, anonymizer  # noqa: E402

CARD = {
    "id": "a_zh_salt",
    "name": "SALT (kNN-VC with a mix of 4 random English voices)",
    "track": "A",
    "origin_language": "zh",
    "family": "voice-conversion",
    "how_it_works": "Like kNN-VC, each 20 ms of speech is rebuilt from other people's speech, but from a "
                    "weighted mix of 4 randomly chosen English speakers at once. The result is a made-up "
                    "voice that belongs to nobody.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2310.05051",
               "code": "https://github.com/BakerBunker/SALT",
               "weights": "https://github.com/BakerBunker/SALT/releases/tag/1.0.0"},
    "license": "no license file in the repo (all rights reserved by default) [verify]; kNN-VC parts MIT; "
               "LibriSpeech pool CC-BY-4.0",
    "params": {"wavlm": "WavLM-Base (base=True, README quick start)", "topk": TOPK,
               "pool": "authors' prebuilt LibriSpeech speaker packs (librispeech-pack.zip)",
               "pseudo_speaker": f"get_random_speaker(speakers={N_SPEAKERS}, preservation_factor=0): "
                                 "softmax(randn) weights, new mix per utterance seeded with hash(utt_id)",
               "code_commit": SALT_COMMIT},
    "device_tested": "Apple M3 Pro (CPU)",
    "rtf": None,
    "live_demo": True,   # 5 s 44.1 kHz stereo clip, M3 Pro CPU: cold 3.5 s, warm 0.7 s (2026-10-03)
    "entrypoint": "systems/a_zh_salt/anonymize.py:anonymize",
    "status": "done",
    "notes": "README / web-demo defaults (WavLM-Base, LibriSpeech packs, 4-speaker random mix, k=4). "
             "Mix weights per clip are in run_log.json. Paper: ASRU 2023 (NWPU / ByteDance authors [verify]).",
}


def setup(args):
    anonymizer()


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup)
