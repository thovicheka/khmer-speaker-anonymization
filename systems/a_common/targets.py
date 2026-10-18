"""Random English pseudo-target voices for the Track A voice-conversion systems (AGENT-A).

One rule for every zero-shot VC system that needs a target voice, so they can be compared utterance by utterance:
  * pool   = the 40 speakers of LibriSpeech test-clean (20 F / 20 M, CC-BY-4.0, https://www.openslr.org/12);
  * target = one speaker per utterance, uniform over the pool (any gender), numpy RNG seeded with hash(utt_id)
             (or with the audio content when there is no utt_id, e.g. the live demo);
  * reference audio (for systems that take a voice prompt) = the speaker's first ~20 s of test-clean speech,
    utterances in sorted order, as 16 kHz WAV.
This is exactly A2 `a_en_knnvc`'s rule (results/a_en_knnvc/run_log.json) and Seed-VC v1's reference rule. A2 and
Seed-VC keep their own copies of this code (their runs are finished or queued); new systems import it from here:
A7 `a_en_openvoice`, A8 `a_zh_cosyvoice`. systems/a_common/tests/ checks all of them against A2's run log.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from a_common.runner import REPO, audio_seed, stable_seed

LIBRI = REPO / "data" / "a_agent" / "LibriSpeech"     # contains SPEAKERS.TXT and test-clean/
REF_SECONDS = 20.0


def pool_speakers(libri_dir=None) -> dict:
    """{speaker_id: 'F'|'M'} for LibriSpeech test-clean, from SPEAKERS.TXT, sorted by id (as strings)."""
    spk = {}
    for line in (Path(libri_dir or LIBRI) / "SPEAKERS.TXT").read_text().splitlines():
        parts = [p.strip() for p in line.split("|")]
        if not line.startswith(";") and len(parts) >= 3 and parts[2] == "test-clean":
            spk[parts[0]] = parts[1]
    return dict(sorted(spk.items()))


def pick_target(utt_id=None, wav=None, libri_dir=None) -> str:
    spks = list(pool_speakers(libri_dir))
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    return spks[int(np.random.default_rng(seed).integers(len(spks)))]


def reference(spk: str, ref_dir, libri_dir=None, seconds: float = REF_SECONDS) -> Path:
    """First ~`seconds` of a test-clean speaker (sorted utterances), cached as <ref_dir>/<spk>.wav (16 kHz PCM16)."""
    path = Path(ref_dir) / f"{spk}.wav"
    if not path.exists():
        chunks, total = [], 0
        for f in sorted((Path(libri_dir or LIBRI) / "test-clean" / spk).glob("*/*.flac")):
            x, _ = sf.read(f, dtype="float32")
            chunks.append(x)
            total += len(x)
            if total >= seconds * 16000:
                break
        if not chunks:
            raise FileNotFoundError(f"no LibriSpeech test-clean audio for speaker {spk} under {libri_dir or LIBRI}")
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.concatenate(chunks)[: int(seconds * 16000)], 16000, subtype="PCM_16")
    return path
