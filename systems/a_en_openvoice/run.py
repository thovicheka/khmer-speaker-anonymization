"""Batch-run a_en_openvoice (OpenVoice V2 tone-color converter) on demo_v1 + eval_v1 → results/a_en_openvoice/.

Code ready, untested with weights: see README.md (Mac run commands, smoke test first).
  .venvs/a_en_openvoice/bin/python systems/a_en_openvoice/run.py [--splits test] [--limit 3 --out /tmp/ov_smoke]
"""

import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import OPENVOICE_COMMIT, REF_SECONDS, TAU, anonymize, build_targets, converter, device  # noqa: E402

CARD = {
    "id": "a_en_openvoice",
    "name": "OpenVoice V2 tone-color converter (random English LibriSpeech voice)",
    "track": "A",
    "origin_language": "en",
    "family": "voice-conversion",
    "how_it_works": "A small neural model measures the 'tone color' (timbre) of the Khmer recording and of a randomly "
                    "chosen English speaker, then re-renders the recording with the English speaker's timbre. "
                    "Rhythm, pitch movement and the words are kept from the original.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2312.01479",
               "code": "https://github.com/myshell-ai/OpenVoice",
               "weights": "https://huggingface.co/myshell-ai/OpenVoiceV2"},
    "license": "MIT (code + weights); targets from LibriSpeech (CC-BY-4.0)",
    "params": {"tau": TAU, "model": "OpenVoice V2 converter (checkpoints_v2/converter)",
               "target_pool": "LibriSpeech test-clean, 40 speakers (20F/20M), first ~%d s of each speaker" % REF_SECONDS,
               "target_selection": "random speaker per utterance (any gender), seeded with hash(utt_id) "
                                   "(same rule and seed as a_en_knnvc and a_zh_seedvc)",
               "target_embedding": "se_extractor.get_se(reference, vad=True), as in demo_part3.ipynb",
               "source_embedding": "ToneColorConverter.extract_se on the whole input clip",
               "watermark": "on (released default, message 'default')",
               "seed": "torch seeded with hash(utt_id) per utterance", "code_commit": OPENVOICE_COMMIT},
    "device_tested": None,
    "rtf": None,
    "live_demo": False,   # set to true only after a measured CPU run (< ~30 s for a 5 s clip)
    "entrypoint": "systems/a_en_openvoice/anonymize.py:anonymize",
    "status": "done",
    "notes": "Official V2 converter, demo_part3 settings (tau 0.3, watermark on). OpenVoice keeps the source rhythm and "
             "intonation and changes only the timbre, so informed attackers may still link speakers. The source "
             "tone-color embedding is extracted from the whole clip with the converter's extract_se, because "
             "se_extractor.get_se needs >= ~5 s of speech. Output resampled from the model rate to 16 kHz.",
}


def setup(args):
    converter()
    CARD["device_tested"] = f"{platform.machine()} {platform.system()} ({device().split(':')[0].upper()})"
    print("Building the 40 target references + tone-color embeddings (cached in data/a_agent/openvoice_targets/) ...")
    build_targets()


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup)
