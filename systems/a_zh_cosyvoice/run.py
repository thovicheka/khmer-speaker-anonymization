"""Batch-run a_zh_cosyvoice (CosyVoice-300M voice conversion) on demo_v1 + eval_v1 → results/a_zh_cosyvoice/.

Code ready, untested with weights: see README.md (Mac run commands, smoke test first).
  .venvs/a_zh_cosyvoice/bin/python systems/a_zh_cosyvoice/run.py [--splits test] [--limit 3 --out /tmp/cv_smoke]
"""

import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import COSYVOICE_COMMIT, anonymize, model  # noqa: E402

CARD = {
    "id": "a_zh_cosyvoice",
    "name": "CosyVoice-300M voice conversion (random English LibriSpeech voice)",
    "track": "A",
    "origin_language": "zh",
    "family": "voice-conversion",
    "how_it_works": "A speech tokenizer trained for recognition turns the Khmer recording into 'what was said' tokens. "
                    "A flow-matching model then paints new speech from those tokens in the voice of a 20-second "
                    "sample of a randomly chosen English speaker, and a vocoder turns it into audio.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://funaudiollm.github.io/pdf/CosyVoice_v1.pdf",
               "code": "https://github.com/FunAudioLLM/CosyVoice",
               "weights": "https://huggingface.co/FunAudioLLM/CosyVoice-300M"},
    "license": "Apache-2.0 (code; weights per model card [verify]); targets from LibriSpeech (CC-BY-4.0)",
    "params": {"model": "CosyVoice-300M (25 Hz speech_tokenizer_v1, flow matching, HiFT, 22.05 kHz)",
               "api": "CosyVoice.inference_vc(source_speech_16k, prompt_speech_16k, stream=False), speed 1.0",
               "target_pool": "LibriSpeech test-clean, 40 speakers (20F/20M), first ~20 s of each speaker as prompt",
               "target_selection": "random speaker per utterance (any gender), seeded with hash(utt_id) "
                                   "(systems/a_common/targets.py; same target as a_en_knnvc, a_zh_seedvc, a_en_openvoice)",
               "seed": "torch seeded with hash(utt_id) per utterance",
               "code_commit": COSYVOICE_COMMIT + " (tag v2.0)"},
    "device_tested": None,
    "rtf": None,
    "live_demo": False,   # set to true only after a measured CPU run (< ~30 s for a 5 s clip)
    "entrypoint": "systems/a_zh_cosyvoice/anonymize.py:anonymize",
    "status": "done",
    "notes": "Release v2.0 VC mode of CosyVoice 1.0 (the only CosyVoice model whose VC function the README lists), "
             "release defaults. Content passes through CosyVoice's supervised speech tokenizer, whose training "
             "languages do not include Khmer [verify], so expect content loss. Output 22.05 kHz resampled to 16 kHz.",
}


def setup(args):
    import torch
    model()
    CARD["device_tested"] = f"{platform.machine()} {platform.system()} ({'CUDA' if torch.cuda.is_available() else 'CPU'})"


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup)
