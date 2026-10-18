"""a_en_openvoice: OpenVoice V2 tone-color converter (MyShell; Qin et al., arXiv 2312.01479), run as released.

STATUS: code ready, UNTESTED WITH WEIGHTS (written in a cloud session without the checkpoint). Run it on the Mac.

Code: https://github.com/myshell-ai/OpenVoice @ 74a1d147b17a8c3092dd5430504bd83ef6c7eb23 (2025-04-19, MIT), cloned to
data/a_agent/OpenVoice. Weights: the V2 converter `checkpoints_v2/converter/{config.json,checkpoint.pth}`. The zip
linked in docs/USAGE.md (myshell-public-repo-host.s3.amazonaws.com/openvoice/checkpoints_v2_0417.zip) is gone: S3 answers
"NoSuchBucket" (checked 2026-10-03). The same files are on HF myshell-ai/OpenVoiceV2 under converter/ [verify on the Mac].

Pipeline = demo_part3.ipynb (the official V2 example), tone-color converter only (MeloTTS is the demo's TTS front end
and is not needed for voice conversion):
  ToneColorConverter(<converter>/config.json, device) + load_ckpt(<converter>/checkpoint.pth), device "cuda:0" if
  available else "cpu" (as in the demo), watermark on (the released default; `enable_watermark=False` cannot be
  passed: ToneColorConverter forwards **kwargs to a base __init__ that rejects it);
  target_se = se_extractor.get_se(reference, converter, vad=True)       (the demo's target embedding);
  converter.convert(audio_src_path, src_se, tgt_se, tau=0.3, message="default")   (released defaults).
Anonymization choices (OpenVoice is a VC tool and does not define them), identical to A2 kNN-VC and Seed-VC v1:
  * target pool: the 40 LibriSpeech test-clean speakers (20 F / 20 M, CC-BY-4.0); one target per utterance, uniform
    over the 40 (any gender), RNG seeded with hash(utt_id). Same rule and seed as A2, so every utterance gets the SAME
    target speaker as in A2 and Seed-VC v1 (unit-tested against results/a_en_knnvc/run_log.json);
  * reference: that speaker's first ~20 s of test-clean speech (sorted utterances), the same rule as Seed-VC v1.
Source embedding: the demo converts TTS output whose embedding ships with the checkpoint. For real input speech we call
the converter's own `extract_se` on the whole input clip. `se_extractor.get_se` (a wrapper around extract_se) cuts the
audio into ~10 s VAD segments and asserts "input audio is too short" below ~5 s of speech, and our clips are 2-8 s.
Randomness: the posterior encoder samples z with noise scaled by tau, so torch is seeded per utterance (hash(utt_id),
or the audio content in the live demo).
Only I/O changes: input written as a 16 kHz float WAV after shared.io loading (convert() resamples it to the model rate
with librosa), output resampled to 16 kHz.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from a_common import targets  # noqa: E402  (shared target rule: same target per utt as A2 / Seed-VC v1)
from a_common.runner import REPO, audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

OPENVOICE_DIR = REPO / "data" / "a_agent" / "OpenVoice"          # git clone @ OPENVOICE_COMMIT + checkpoints_v2/
OPENVOICE_COMMIT = "74a1d147b17a8c3092dd5430504bd83ef6c7eb23"
CONVERTER = "checkpoints_v2/converter"                            # relative to OPENVOICE_DIR
LIBRI = REPO / "data" / "a_agent" / "LibriSpeech"                 # test-clean from openslr.org/12 (as A2)
TARGET_DIR = REPO / "data" / "a_agent" / "openvoice_targets"      # refs/<spk>.wav, se/<spk>.pth, processed/
REF_SECONDS = 20.0
TAU = 0.3                                                         # ToneColorConverter.convert default

_conv = None
_se: dict = {}


def configure(openvoice_dir=None, librispeech_dir=None, target_dir=None):
    """Override data/model locations (defaults under data/a_agent/, sizes in the README)."""
    global OPENVOICE_DIR, LIBRI, TARGET_DIR
    if openvoice_dir and _conv is None:
        OPENVOICE_DIR = Path(openvoice_dir)
    if librispeech_dir:
        LIBRI = Path(librispeech_dir)
    if target_dir and Path(target_dir) != TARGET_DIR:
        TARGET_DIR = Path(target_dir)
        _se.clear()


def device() -> str:
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"     # demo_part3.ipynb


def converter():
    """The released ToneColorConverter, loaded once (lazy)."""
    global _conv
    if _conv is None:
        if str(OPENVOICE_DIR) not in sys.path:
            sys.path.insert(0, str(OPENVOICE_DIR))
        from openvoice.api import ToneColorConverter              # authors' code
        ckpt = OPENVOICE_DIR / CONVERTER
        c = ToneColorConverter(str(ckpt / "config.json"), device=device())
        c.load_ckpt(str(ckpt / "checkpoint.pth"))
        _conv = c
    return _conv


# ---------------------------------------------------------------- target voices (same pool + rule as A2 / Seed-VC v1)

def pool_speakers() -> dict:
    """{speaker_id: 'F'|'M'} for LibriSpeech test-clean (systems/a_common/targets.py)."""
    return targets.pool_speakers(LIBRI)


def pick_target(utt_id=None, wav=None) -> str:
    return targets.pick_target(utt_id, wav, LIBRI)


def reference(spk: str) -> Path:
    """~20 s of a LibriSpeech test-clean speaker (utterances in sorted order), cached as 16 kHz WAV."""
    return targets.reference(spk, TARGET_DIR / "refs", LIBRI, REF_SECONDS)


def target_se(spk: str):
    """Tone-color embedding of a target speaker: official se_extractor.get_se(vad=True), cached on disk."""
    import torch
    if spk not in _se:
        path = TARGET_DIR / "se" / f"{spk}.pth"
        if not path.exists():
            from openvoice import se_extractor                     # authors' code (needs ffmpeg CLI + silero VAD)
            conv = converter()
            se, _ = se_extractor.get_se(str(reference(spk)), conv, target_dir=str(TARGET_DIR / "processed"), vad=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(se.cpu(), path)
        _se[spk] = torch.load(path, map_location=device())
    return _se[spk]


def build_targets():
    """Precompute the 40 target references + embeddings (one-off, CPU)."""
    for i, spk in enumerate(pool_speakers(), 1):
        if not (TARGET_DIR / "se" / f"{spk}.pth").exists():
            target_se(spk)
            print(f"  target {i}/40 speaker {spk}: embedding cached", flush=True)


def _to_16k(audio, sr: int) -> np.ndarray:
    sys.path.insert(0, str(REPO))
    from shared.io import resample
    return resample(np.asarray(audio, dtype=np.float32).squeeze(), sr, 16000)


# ---------------------------------------------------------------- plug-in interface (TASKS.md §1.1)

def anonymize(in_wav: str, out_wav: str, target: str = None, utt_id: str = None, item: dict = None,
              tau: float = TAU, openvoice_dir: str = None, librispeech_dir: str = None, target_dir: str = None,
              **_) -> dict:
    """Any sample rate / channels in, 16 kHz mono out.

    target=None draws a LibriSpeech test-clean speaker per utterance (seeded by utt_id, or by the audio content when no
    utt_id is given, e.g. in the live demo). Path params override the defaults: openvoice_dir (code + checkpoints_v2,
    ~0.3 GB [verify]), librispeech_dir (test-clean, 357 MB), target_dir (cached target references + embeddings).
    """
    import torch
    configure(openvoice_dir, librispeech_dir, target_dir)
    utt_id = utt_id or (item or {}).get("utt_id")
    wav = load_16k_mono(in_wav)
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    target = target or pick_target(utt_id, wav)
    conv = converter()
    tgt = target_se(target)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "src.wav")
        sf.write(src, wav, 16000, subtype="FLOAT")
        src_se = conv.extract_se([src])
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        y = conv.convert(audio_src_path=src, src_se=src_se, tgt_se=tgt, output_path=None, tau=tau)
    out = _to_16k(y, conv.hps.data.sampling_rate)
    write_16k(out_wav, out, mode="limit")
    return {"target": target, "target_gender": pool_speakers()[target],
            "out_dur_ratio": round(len(out) / len(wav), 3)}
