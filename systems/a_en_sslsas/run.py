"""Batch-run a_en_sslsas on demo_v1 + eval_v1 → results/a_en_sslsas/.

  .venvs/a_en_sslsas/bin/python systems/a_en_sslsas/build_pool.py      # once (pseudo-speakers)
  .venvs/a_en_sslsas/bin/python systems/a_en_sslsas/run.py [--splits test] [--overwrite]
  A11 sanity set: [--set data/a_agent/sanity_libri/utts.csv --pseudo-path <table from build_pool.py --set ... --out ...>]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import run_cli  # noqa: E402
from anonymize import VOCODER, _port, anonymize, pseudo_table  # noqa: E402

CARD = {
    "id": "a_en_sslsas",
    "name": "SSL-SAS (NII, English LibriTTS pseudo-voices)",
    "track": "A",
    "origin_language": "en",
    "family": "ssl-disentanglement",
    "how_it_works": "A self-supervised model (HuBERT) turns speech into 'what was said' units, the original "
                    "pitch is kept, and the speaker identity is replaced by an average of 100 English voices "
                    "that sound least like the speaker. A neural vocoder then speaks the units in that voice.",
    "khmer_adaptation": "none",
    "source": {"paper": "https://arxiv.org/abs/2202.13097",
               "code": "https://github.com/nii-yamagishilab/SSL-SAS",
               "weights": "https://zenodo.org/records/6529898",
               "pool": "https://github.com/nii-yamagishilab/SSL-SAS/releases/tag/provided_xvector"},
    "license": "code CC-BY-NC-4.0 (research only), weights CC-BY-4.0; LibriTTS pool CC-BY-4.0",
    "params": {"model": "HuBERT-soft + HiFi-GAN libri_tts_clean_100_fbank_xv_ssl_freeze (g_00100000)",
               "pool": "LibriTTS train-other-500 x-vectors released by the authors",
               "selection": "same gender, 200 farthest (cosine) -> 100 random averaged, speaker level, seed '2020'",
               "f0": "original YAAPT contour (released default)",
               "inference": "AGENT-B's fairseq-free port (systems/b_km_sslsas/anonymize.py:convert)",
               "code_commit": "07e51d369f2b8e592fb9b02949d59592cf08222a"},
    "device_tested": "Apple M3 Pro (CPU)",
    "rtf": None,
    "live_demo": True,   # 5 s 44.1 kHz stereo clip, M3 Pro CPU: cold 4.5 s, warm 1.0 s (2026-10-03)
    "entrypoint": "systems/a_en_sslsas/anonymize.py:anonymize",
    "status": "done",
    "notes": "Released model + released pool + released selection settings. Only deviation: the HuBERT front "
             "end runs in torchaudio instead of fairseq (same architecture and weights). Pseudo-voice per "
             "speaker; chosen pool speakers are in data/a_agent/sslsas_pool/pseudo_libritts500.json.",
}


def setup(args):
    pseudo_table(args.pseudo_path)
    _port().model(VOCODER)


if __name__ == "__main__":
    run_cli(CARD, anonymize, setup=setup,
            extra_args=lambda ap: ap.add_argument("--pseudo-path", default=None,
                                                  help="pseudo-voice table JSON (default: the Khmer sets' table)"))
