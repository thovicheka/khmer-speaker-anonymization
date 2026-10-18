"""Batch-run a_en_knnvc on demo_v1 + eval_v1 → results/a_en_knnvc/.

  .venvs/a_en_knnvc/bin/python systems/a_en_knnvc/run.py [--set demo_v1] [--overwrite]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import KNNVC_COMMIT, TOPK, anonymize, build_pool  # noqa: E402

CARD = {
    "id": "a_en_knnvc",
    "name": "kNN-VC (English LibriSpeech target pool)",
    "track": "A",
    "origin_language": "en",
    "family": "voice-conversion",
    "how_it_works": "A large speech model (WavLM) turns the Khmer recording into one vector every 20 ms. "
                    "Each vector is replaced by the average of the 4 most similar vectors from about 8 "
                    "minutes of an English speaker's speech, and a vocoder turns the result back into "
                    "audio: the same sounds, rebuilt from someone else's voice.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2305.18975",
               "code": "https://github.com/bshall/knn-vc",
               "weights": "https://github.com/bshall/knn-vc/releases/tag/v0.1"},
    "license": "MIT (code + weights), CC-BY-4.0 (LibriSpeech target pool)",
    "params": {"topk": TOPK, "wavlm_layer": 6, "vocoder": "prematched HiFi-GAN",
               "target_pool": "LibriSpeech test-clean, 40 speakers (20F/20M), all of a speaker's "
                              "test-clean speech (~8 min) as matching set",
               "target_selection": "random speaker per utterance (any gender), seeded with hash(utt_id)",
               "code_commit": KNNVC_COMMIT},
    "device_tested": "Apple M3 Pro (CPU)",
    "rtf": None,
    "live_demo": True,
    "entrypoint": "systems/a_en_knnvc/anonymize.py:anonymize",
    "status": "done",
    "notes": "Official code and weights, default settings. kNN-VC does not define a target-selection "
             "policy; we draw a random LibriSpeech test-clean speaker per utterance, like VPC 2024's "
             "utterance-level random pseudo-speakers. Target per clip is in run_log.json. RTF excludes "
             "the one-off pool feature extraction. Reference (English VPC 2024 setup, semi-informed, as "
             "tabulated in arXiv 2505.17584): EER 10.4%, WER 2.9%.",
}


def setup(args):
    print("Building the LibriSpeech test-clean matching sets (cached in data/a_agent/) ...")
    build_pool()


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup)
