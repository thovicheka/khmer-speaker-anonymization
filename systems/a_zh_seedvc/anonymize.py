"""a_zh_seedvc (v1) and a_zh_seedvc_v2anon (v2, anonymization-only): Seed-VC as released.

Code: https://github.com/Plachtaa/seed-vc (archived), pinned to commit
51383efd921027683c89e5348211d93ff12ac2a8, cloned to data/a_agent/seed-vc. Weights auto-download from
https://huggingface.co/Plachta/Seed-VC (+ Plachta/ASTRAL-quantization, funasr/campplus, BigVGAN).

v1  = `seed_vc_wrapper.SeedVCWrapper.convert_voice` (model seed-uvit-whisper-small-wavenet, 22.05 kHz),
      README settings: diffusion_steps 25, length_adjust 1.0, inference_cfg_rate 0.7, f0_condition False.
      Target ("reference") = a random LibriSpeech test-clean speaker per utterance (seeded by utt_id),
      ~20 s of that speaker's speech (Seed-VC uses at most 25 s of reference).
v2  = `modules.v2.vc_wrapper.VoiceConversionWrapper.convert_voice_with_streaming` with the README
      flags: diffusion_steps 25, length_adjust 1.0, intelligibility/similarity cfg 0.7, convert_style true,
      anonymization_only true ("ignore reference audio, anonymize to an average voice"), top_p 0.9,
      temperature 1.0, repetition_penalty 1.0. A fixed reference file is still required by the API; in
      anonymization mode its prompt and style vector are zeroed inside the CFM.
Device: whatever the official scripts pick (MPS on Apple Silicon), fp16 autocast as in the scripts,
except the BigVGAN vocoder, which runs on CPU on Macs (MPS rejects one of its ops; see _CPUVocoder).
Randomness (diffusion noise, AR sampling) is seeded per utterance with hash(utt_id).
Only I/O changes: input written as 16 kHz WAV after shared.io loading; 22.05 kHz output resampled to 16 kHz.
"""

import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import REPO, audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

SEEDVC_DIR = REPO / "data" / "a_agent" / "seed-vc"
SEEDVC_COMMIT = "51383efd921027683c89e5348211d93ff12ac2a8"
LIBRI = REPO / "data" / "a_agent" / "LibriSpeech"
REF_DIR = REPO / "data" / "a_agent" / "seedvc_refs"
REF_SECONDS = 20.0
V2_FIXED_REF_SPK = "1089"
V1 = dict(diffusion_steps=25, length_adjust=1.0, inference_cfg_rate=0.7, f0_condition=False)
V2 = dict(diffusion_steps=25, length_adjust=1.0, intelligebility_cfg_rate=0.7, similarity_cfg_rate=0.7,
          top_p=0.9, temperature=1.0, repetition_penalty=1.0, convert_style=True, anonymization_only=True)

_models = {}


class _NoMP3:
    """Stand-in for pydub.AudioSegment inside Seed-VC v2's streaming loop.

    The v2 anonymization path exists only in `convert_voice_with_streaming`, and with stream_output=False
    it drops the audio (the loop breaks and the generator returns None). The official CLI
    (inference_v2.py) therefore streams, which MP3-encodes every chunk for the web GUI via pydub/ffmpeg.
    We keep the official streaming path and only skip that MP3 preview (I/O): the waveform comes back
    separately as `full_audio`.
    """

    def __init__(self, *a, **k):
        pass

    def export(self, *a, **k):
        import io
        return io.BytesIO(b"")


class _CPUVocoder(torch.nn.Module):
    """Run a vocoder on CPU inside an otherwise-MPS pipeline (device placement only, same weights).

    BigVGAN's anti-aliased upsampling calls conv_transpose1d with > 65536 output channels, which MPS
    rejects in torch 2.5.1 ("Output channels > 65536 not supported at the MPS device"), and
    PYTORCH_ENABLE_MPS_FALLBACK does not cover it because the kernel exists but refuses the shape.
    """

    def __init__(self, vocoder):
        super().__init__()
        self.vocoder = vocoder.cpu().float()

    def forward(self, x):
        dev = x.device
        with torch.autocast(device_type="cpu", enabled=False):
            return self.vocoder(x.detach().float().cpu()).to(dev)


@contextmanager
def _in_repo():
    """Seed-VC loads configs with paths relative to its repo root."""
    old = os.getcwd()
    os.chdir(SEEDVC_DIR)
    try:
        yield
    finally:
        os.chdir(old)


def device():
    if os.environ.get("SEEDVC_DEVICE"):  # override for speed tests only (default = official choice)
        return torch.device(os.environ["SEEDVC_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _load(version):
    if version in _models:
        return _models[version]
    if str(SEEDVC_DIR) not in sys.path:
        sys.path.insert(0, str(SEEDVC_DIR))
    with _in_repo():
        if version == "v1":
            from seed_vc_wrapper import SeedVCWrapper  # authors' code
            m = SeedVCWrapper(device=device())
            if device().type == "mps":
                m.bigvgan_model = _CPUVocoder(m.bigvgan_model)
        else:
            import yaml
            from hydra.utils import instantiate
            from omegaconf import DictConfig
            m = instantiate(DictConfig(yaml.safe_load(open("configs/v2/vc_wrapper.yaml"))))
            m.load_checkpoints()
            import modules.v2.vc_wrapper as v2mod
            v2mod.AudioSegment = _NoMP3  # see _NoMP3: skip the GUI's MP3 preview, keep the audio
            m.to(device()).eval()
            if device().type == "mps":
                m.vocoder = _CPUVocoder(m.vocoder)
            m.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=torch.float16, device=device())
    _models[version] = m
    return m


def pool_speakers():
    spk = {}
    for line in (LIBRI / "SPEAKERS.TXT").read_text().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if not line.startswith(";") and len(parts) >= 3 and parts[2] == "test-clean":
            spk[parts[0]] = parts[1]
    return dict(sorted(spk.items()))


def reference(spk):
    """~20 s of a LibriSpeech test-clean speaker (utterances in sorted order), cached as 16 kHz WAV."""
    path = REF_DIR / f"{spk}.wav"
    if not path.exists():
        chunks, total = [], 0
        for f in sorted((LIBRI / "test-clean" / spk).glob("*/*.flac")):
            x, _ = sf.read(f, dtype="float32")
            chunks.append(x)
            total += len(x)
            if total >= REF_SECONDS * 16000:
                break
        REF_DIR.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.concatenate(chunks)[: int(REF_SECONDS * 16000)], 16000, subtype="PCM_16")
    return path


def pick_target(utt_id=None, wav=None):
    spks = list(pool_speakers())
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    return spks[int(np.random.default_rng(seed).integers(len(spks)))]


def _drain(gen):
    """The official convert functions are generators; with stream_output=False the audio is the return value."""
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value


def _to_16k(audio, sr):
    sys.path.insert(0, str(REPO))
    from shared.io import resample
    return resample(np.asarray(audio, dtype=np.float32).squeeze(), sr, 16000)


def _convert(version, in_wav, ref_path, seed):
    m = _load(version)
    wav = load_16k_mono(in_wav)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.wav"
        sf.write(src, wav, 16000, subtype="PCM_16")
        torch.manual_seed(seed)
        np.random.seed(seed % 2**32)
        with _in_repo(), torch.inference_mode():
            if version == "v1":
                out = _drain(m.convert_voice(str(src), str(ref_path), stream_output=False, **V1))
                sr = 22050
            else:
                out, sr = None, m.sr
                for _, full_audio in m.convert_voice_with_streaming(
                        str(src), str(ref_path), device=device(), dtype=torch.float16, stream_output=True, **V2):
                    if full_audio is not None:  # (sr, waveform), set on the last chunk
                        out = full_audio
    if isinstance(out, tuple):
        sr, out = out
    return wav, _to_16k(out, sr)


def configure(seedvc_dir=None, librispeech_dir=None):
    """Override locations: Seed-VC repo + checkpoints (~3 GB incl. HF caches), LibriSpeech test-clean (357 MB)."""
    global SEEDVC_DIR, LIBRI
    if seedvc_dir and not _models:
        SEEDVC_DIR = Path(seedvc_dir)
    if librispeech_dir:
        LIBRI = Path(librispeech_dir)


def anonymize(in_wav: str, out_wav: str, target: str = None, utt_id: str = None,
              item: dict = None, seedvc_dir: str = None, librispeech_dir: str = None, **_) -> dict:
    """Seed-VC v1: convert to a random LibriSpeech test-clean speaker (per utterance)."""
    configure(seedvc_dir, librispeech_dir)
    utt_id = utt_id or (item or {}).get("utt_id")
    seed = stable_seed(utt_id) if utt_id else audio_seed(load_16k_mono(in_wav))
    target = target or pick_target(utt_id, load_16k_mono(in_wav))
    wav, out = _convert("v1", in_wav, reference(target), seed)
    write_16k(out_wav, out, mode="limit")
    return {"target": target, "target_gender": pool_speakers()[target],
            "out_dur_ratio": round(len(out) / len(wav), 3)}


def anonymize_v2anon(in_wav: str, out_wav: str, utt_id: str = None, item: dict = None,
                     seedvc_dir: str = None, librispeech_dir: str = None, **_) -> dict:
    """Seed-VC v2 with anonymization_only=True (reference ignored inside the model)."""
    configure(seedvc_dir, librispeech_dir)
    utt_id = utt_id or (item or {}).get("utt_id")
    seed = stable_seed(utt_id) if utt_id else audio_seed(load_16k_mono(in_wav))
    wav, out = _convert("v2", in_wav, reference(V2_FIXED_REF_SPK), seed)
    write_16k(out_wav, out, mode="limit")
    return {"out_dur_ratio": round(len(out) / len(wav), 3)}
