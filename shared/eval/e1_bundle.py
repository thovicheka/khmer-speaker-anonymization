"""E1 (semi-informed attacker) → one zip per system for the Colab/Kaggle notebook shared/eval/colab_e1_attacker.ipynb.

    .venvs/eval/bin/python -m shared.eval.e1_bundle --systems original b_km_knnvc_kmpool a_en_knnvc [--train-set attacker_train_v1]
    → data/e_agent/colab/e1_<system>_bundle.zip   (~150 MB each: 1,558 clips, 2.53 h as 16-bit FLAC)

Each zip holds the attacker's training audio for that system, i.e. attacker_train_v1 anonymized by the system
(data/attacker/anon/<id>/, written by `python -m shared.batch --system <id> --sets attacker_train_v1`; for
`original` the unmodified data/attacker/libri100/), plus the code and manifest the training needs:
shared/io.py, shared/eval/{attacker,models,run,scoring}.py, shared/sets/<train set>.csv, bundle_info.json.
Audio is stored as FLAC (lossless; the notebook decodes it back to the same 16-bit WAV samples), only to halve
the upload. No evaluation speaker is in the bundle: the notebook trains only; scoring runs on the Mac.

The script refuses to pack a system whose anonymized training set is incomplete.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import soundfile as sf

from shared.eval.attacker import anon_train_dir
from shared.io import REPO, SETS

OUT = REPO / "data" / "e_agent" / "colab"
CODE = ["shared/__init__.py", "shared/io.py", "shared/eval/__init__.py", "shared/eval/attacker.py",
        "shared/eval/models.py", "shared/eval/run.py", "shared/eval/scoring.py"]


def pack(system: str, train_set: str) -> Path:
    manifest = SETS / f"{train_set}.csv"
    tr = pd.read_csv(manifest)
    src = anon_train_dir(system)
    wavs = [src / Path(p).name for p in tr.path]
    missing = [w for w in wavs if not w.exists()]
    if missing:
        raise SystemExit(f"{system}: {len(missing)}/{len(wavs)} attacker-training files missing in {src} "
                         f"(run shared.batch --sets {train_set} first)")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"e1_{system}_bundle.zip"
    tmp = out.with_suffix(".zip.part")
    rel = src.relative_to(REPO)
    seconds = 0.0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:       # FLAC is already compressed
        for f in CODE:
            z.write(REPO / f, f)
        z.write(manifest, f"shared/sets/{manifest.name}")
        for w in wavs:
            x, sr = sf.read(w, dtype="int16")
            seconds += len(x) / sr
            buf = io.BytesIO()
            sf.write(buf, x, sr, format="FLAC", subtype="PCM_16")
            z.writestr(f"{rel}/{w.stem}.flac", buf.getvalue())
        info = {"system": system, "train_set": train_set,
                "train_set_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "n_clips": len(wavs), "n_speakers": int(tr.speaker.nunique()), "hours": round(seconds / 3600, 3),
                "audio_dir": str(rel), "created": dt.datetime.now().isoformat(timespec="seconds")}
        z.writestr("bundle_info.json", json.dumps(info, indent=2))
    tmp.replace(out)
    print(f"{out.relative_to(REPO)}  {out.stat().st_size / 1e6:.0f} MB  {info['n_clips']} clips, {info['hours']} h")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--train-set", default="attacker_train_v1")
    args = ap.parse_args()
    for s in args.systems:
        pack(s, args.train_set)


if __name__ == "__main__":
    main()
