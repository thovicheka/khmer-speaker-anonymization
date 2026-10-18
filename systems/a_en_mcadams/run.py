"""Batch-run a_en_mcadams on the demo set → results/a_en_mcadams/.

  .venvs/a_en_mcadams/bin/python systems/a_en_mcadams/run.py            # demo_v1 + eval_v1
  .venvs/a_en_mcadams/bin/python systems/a_en_mcadams/run.py --set demo_v1 --overwrite
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import anonymize  # noqa: E402

CARD = {
    "id": "a_en_mcadams",
    "name": "McAdams coefficient (VoicePrivacy 2024 baseline B2)",
    "track": "A",
    "origin_language": "en",
    "family": "signal-processing",
    "how_it_works": "Signal processing, no neural network and no training. Each 20 ms frame is "
                    "described by an LPC filter; the angles of the filter's poles (the formants, "
                    "i.e. the resonances of the vocal tract) are raised to a power alpha between 0.5 "
                    "and 0.9, which shifts the formants and changes how the voice sounds.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2404.02677",
               "code": "https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024",
               "weights": None},
    "license": "GPL-3.0 (VPC 2024 code)",
    "params": {"lp_order": 20, "win_ms": 20, "shift_ms": 10,
               "mcadams_coefficient": "U(0.5, 0.9) per utterance, seeded with hash(utt_id)"},
    "device_tested": "Apple M3 Pro (CPU)",
    "rtf": None,
    "live_demo": True,
    "entrypoint": "systems/a_en_mcadams/anonymize.py:anonymize",
    "status": "done",
    "notes": "Official VPC 2024 B2 code, verbatim. Only deviation: per-utterance RNG seeded with "
             "the utterance id (official: one RNG over the whole wav.scp), so a clip's output does "
             "not depend on the rest of the set. Per-clip coefficients are in run_log.json. "
             "Reference (English VPC 2024 setup, semi-informed attacker, as tabulated in "
             "arXiv 2505.17584): EER 4.5%, WER 10.0%. VPC 2026 Track 1 official results (LibriSpeech "
             "test, mixed-gender): lazy-informed EER 5.6%, semi-informed 3.7%, WER 1.8 -> 9.1%. "
             "I.e. weak privacy against a strong attacker.",
}

if __name__ == "__main__":
    run_cli(CARD, anonymize)
