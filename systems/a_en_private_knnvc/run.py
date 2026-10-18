"""Batch-run a_en_private_knnvc on demo_v1 + eval_v1 → results/a_en_private_knnvc/.

  .venvs/a_en_private_knnvc/bin/python systems/a_en_private_knnvc/run.py [--set demo_v1] [--overwrite]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import DUR_W, N_CLUSTERS, PKNNVC_COMMIT, anonymize, converter  # noqa: E402

CARD = {
    "id": "a_en_private_knnvc",
    "name": "Private kNN-VC (English phone + duration models)",
    "track": "A",
    "origin_language": "en",
    "family": "voice-conversion",
    "how_it_works": "Like kNN-VC, every 20 ms of speech is rebuilt from a target speaker's voice, but two "
                    "extra steps hide more: a phone recognizer splits the speech into sounds and their "
                    "lengths are replaced by 'average' lengths (rhythm also identifies people), and the "
                    "target's frames are reduced to 16 typical versions per sound. The phone and duration "
                    "models were trained on English.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2505.17584",
               "code": "https://github.com/carlosfranzreb/private_knnvc",
               "weights": "https://github.com/carlosfranzreb/private_knnvc/releases/tag/v1.0.0"},
    "license": "MIT (code + weights); targets from LibriTTS (CC-BY-4.0)",
    "params": {"duration_prediction_weight": DUR_W, "n_phone_clusters": N_CLUSTERS,
               "targets": "4 LibriTTS train-other-500 speakers released by the authors (7585 F, 6967 F, "
                          "6077 M, 517 M)",
               "target_selection": "random per utterance, same gender as the source, seeded with "
                                   "hash(utt_id) (authors' vpc2024/spane_cfg.yaml)",
               "kmeans_seed": 0, "code_commit": PKNNVC_COMMIT},
    "device_tested": "Apple M3 Pro (CPU)",
    "rtf": None,
    "live_demo": True,
    "entrypoint": "systems/a_en_private_knnvc/anonymize.py:anonymize",
    "status": "done",
    "notes": "Authors' self-contained demo_model.Converter + release v1.0.0 weights, settings from their "
             "VPC 2024 reproduction config (0.7 duration weight, 16 clusters, same-gender targets). "
             "Output duration differs from the input by design (anonymized phone durations). Phone and "
             "duration predictors are English-trained: on Khmer they segment into English phone guesses. "
             "Published English result for this configuration (VPC 2024 setup, from the repo's "
             "vpc_results.csv, '7-16, same-gender'): WER 5.0%, EER 48.7%; with random-gender targets "
             "EER 23.6%.",
}


def setup(args):
    print("Loading Private kNN-VC and clustering the 4 target speakers ...")
    converter()


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup)
