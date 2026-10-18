"""Batch-run a_zh_streamvoiceanon on demo_v1 + eval_v1 → results/a_zh_streamvoiceanon/ (CUDA only).

On Colab/Kaggle (see colab_streamvoiceanon.ipynb), from the unpacked bundle root:
  python systems/a_zh_streamvoiceanon/run.py [--splits test] [--compile]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import ALPHA, CROP_S, DELAY, HF_REV, N_REFS, SVA_COMMIT, anonymize, refs, wrapper  # noqa: E402

CARD = {
    "id": "a_zh_streamvoiceanon",
    "name": "StreamVoiceAnon (codec language model, random English reference voices)",
    "track": "A",
    "origin_language": "zh",
    "family": "codec-lm",
    "how_it_works": "Speech is turned into 'what was said' tokens. A language model then re-speaks those tokens "
                    "while continuing a short prompt made of 4 random strangers' voices, and the voice "
                    "fingerprint is blurred with random noise, so the output belongs to nobody.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2601.13948",
               "code": "https://github.com/Plachtaa/StreamVoiceAnon",
               "weights": "https://huggingface.co/Plachta/StreamVoiceAnon"},
    "license": "Apache-2.0 (code), MIT (HF weights card); VCTK reference voices CC-BY-4.0",
    "params": {"alpha": ALPHA, "delay_frames": DELAY,
               "references": f"vctk-4rnd: {N_REFS} random VCTK speakers per utterance, {CROP_S:.0f} s random crop "
                             "each (paper's VCTK-only variant of cross-ds-4rnd)",
               "ref_pool": "359 silence-trimmed VCTK utts >= 3 s from 107 speakers (61 F), 700 evenly spaced rows; systems/a_zh_streamvoiceanon/build_refs.py",
               "inference": "offline InferenceWrapper.infer (whole utterance), released sampling defaults",
               "code_commit": SVA_COMMIT, "weights_revision": HF_REV},
    "device_tested": None,
    "rtf": None,
    "live_demo": False,
    "entrypoint": "systems/a_zh_streamvoiceanon/anonymize.py:anonymize",
    "status": "done",
    "notes": "Released model with the paper's alpha/delay/reference settings. CUDA-only inference, run on "
             "Colab/Kaggle. Origin: NTU Singapore / A*STAR / PolyU; trained on Emilia (multilingual, mostly "
             "zh + en [verify]). Per-utterance references are in run_log.json.",
}


def setup(args):
    import torch
    assert torch.cuda.is_available(), "StreamVoiceAnon inference needs a CUDA GPU (Colab/Kaggle)"
    CARD["device_tested"] = torch.cuda.get_device_name(0) + " (CUDA)"
    refs()
    wrapper(compile_ar=args.compile)


def extra(ap):
    ap.add_argument("--compile", action="store_true", help="torch.compile the AR decoder (README option)")


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup, extra_args=extra)
