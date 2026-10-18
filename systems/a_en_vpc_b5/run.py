"""Batch-run a_en_vpc_b5 (VoicePrivacy 2024/2026 baseline B5, ASR-BN + VQ) on demo_v1 + eval_v1 → results/a_en_vpc_b5/.

Code ready, untested with weights: see README.md (Mac run commands, smoke test first).
  .venvs/a_en_vpc_b5/bin/python systems/a_en_vpc_b5/run.py [--splits test] [--limit 3 --out /tmp/b5_smoke]
"""

import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import SA_COMMIT, TAG_B5, anonymize, device, model  # noqa: E402

CARD = {
    "id": "a_en_vpc_b5",
    "name": "VoicePrivacy baseline B5: English ASR bottleneck + VQ + HiFi-GAN",
    "track": "A",
    "origin_language": "en",
    "family": "ssl-disentanglement",
    "how_it_works": "An English speech recognizer's internal features (squeezed into 48 'sound codes') keep what was "
                    "said; the pitch curve is kept; a vocoder then speaks those codes in the voice of one of its "
                    "English training speakers, chosen at random for every recording.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2308.04455",
               "code": "https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024 (configs/anon_asrbn.yaml); "
                       "https://github.com/deep-privacy/SA-toolkit",
               "weights": "https://github.com/deep-privacy/SA-toolkit/releases/tag/" + TAG_B5},
    "license": "GPL-3.0 (VPC pipeline code), Apache-2.0 (SA-toolkit code); weights: see the SA-toolkit release [verify]",
    "params": {"model_tag_version": TAG_B5,
               "target_selection": "anon_level_random_per_utt: one of the model's one-hot training speakers per "
                                   "utterance, uniform, seeded with hash(utt_id)",
               "f0": "YAAPT, unchanged", "batch_size": 1,
               "sa_toolkit_commit": SA_COMMIT},
    "device_tested": None,
    "rtf": None,
    "live_demo": False,   # set to true only after a measured CPU run (< ~30 s for a 5 s clip)
    "entrypoint": "systems/a_en_vpc_b5/anonymize.py:anonymize",
    "status": "done",
    "notes": "VPC 2024 B5 as configured (also VPC 2026 Track 1 B5). Content is carried by an ENGLISH ASR bottleneck "
             "quantized to 48 codes, so Khmer content loss is expected [hypothesis]. Targets are the model's own "
             "training speakers (one-hot), as released.",
}


def setup(args):
    model()
    CARD["device_tested"] = f"{platform.machine()} {platform.system()} ({device().upper()})"


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup)
