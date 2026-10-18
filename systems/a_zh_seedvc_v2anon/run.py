"""Batch-run a_zh_seedvc_v2anon (Seed-VC v2, --anonymization-only) on demo_v1 + eval_v1.

  .venvs/a_zh_seedvc/bin/python systems/a_zh_seedvc_v2anon/run.py [--set demo_v1] [--overwrite]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import _impl  # noqa: E402  (this folder's thin module → a_zh_seedvc implementation)

SEEDVC_COMMIT, V2, V2_FIXED_REF_SPK = _impl.SEEDVC_COMMIT, _impl.V2, _impl.V2_FIXED_REF_SPK
_load, anonymize_v2anon, device = _impl._load, _impl.anonymize_v2anon, _impl.device

CARD = {
    "id": "a_zh_seedvc_v2anon",
    "name": "Seed-VC v2, anonymization-only mode ('average voice')",
    "track": "A",
    "origin_language": "zh",
    "family": "voice-conversion",
    "how_it_works": "Speech is turned into compact content tokens; an autoregressive model regenerates "
                    "rhythm and accent without any reference voice, and a diffusion transformer paints "
                    "the result in an 'average' voice instead of a real person's.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://github.com/Plachtaa/seed-vc (v2: no paper; ASTRAL quantization: "
                        "https://github.com/Plachtaa/ASTRAL-quantization)",
               "code": "https://github.com/Plachtaa/seed-vc",
               "weights": "https://huggingface.co/Plachta/Seed-VC/tree/main/v2"},
    "license": "GPL-3.0 (code + weights)",
    "params": {**V2, "model": "v2 hubert-bsqvae-small (cfm_small.pth + ar_base.pth)",
               "reference": f"fixed (LibriSpeech {V2_FIXED_REF_SPK}, ~20 s); zeroed inside the model in "
                            "anonymization mode",
               "seed": "torch/numpy seeded with hash(utt_id) per utterance", "code_commit": SEEDVC_COMMIT},
    "device_tested": None,
    "rtf": None,
    "live_demo": False,
    "entrypoint": "systems/a_zh_seedvc_v2anon/anonymize.py:anonymize",
    "status": "done",
    "notes": "Official v2 VoiceConversionWrapper with the README flags convert_style=true, "
             "anonymization_only=true (25 diffusion steps, cfg 0.7/0.7, top_p 0.9, temperature 1.0). "
             "The README says this mode 'will ignore reference audio but only anonymize source speech to "
             "an average voice'. Same 'average voice' for every speaker. Output 22.05 kHz resampled to 16 kHz.",
}


def setup(args):
    _load("v2")
    CARD["device_tested"] = f"Apple M3 Pro ({device().type.upper()})"


if __name__ == "__main__":
    run_cli(CARD, anonymize_v2anon, setup=setup)
