"""B6 step 1 (Mac, reads data/): Khmer vocoder-training audio → one zip for the Colab notebook.

    .venvs/eval/bin/python systems/b_km_knnvc_vocft/pack_bundle.py [--hours 5] [--no-download]
    → data/b_agent/vocft/{clips/<speaker>/<sentence_id>.flac, manifest.csv, bundle_info.json}
    → data/b_agent/colab/b_km_knnvc_vocft_bundle.zip  (+ the B6 code the notebook runs)

Speakers: ONLY the 17 Khmer DDD target-pool speakers of B1 (data/b_agent/ddd_pool/pool.json, role
`target_pool_km` in shared/sets/roles.csv). The script refuses any speaker that is not target_pool_km, and any
eval_v1 / attacker_train_v1 speaker. These voices are what the B1/B6 converter synthesizes at inference
(the kNN matching sets), so the vocoder is fine-tuned on exactly the voices it must render.
Audio, per speaker, until hours·3600/17 seconds:
  1. the speaker's B1 pool clips (already 16 kHz, trimmed, loudness-normalized by shared.io; ~8 min each), then
  2. more 3–15 s clips of the same speaker from Digital-Divide-Data/khmer-speech-dataset (CC-BY-SA-4.0) shards,
     in sentence_id order, processed with shared.io exactly like build_pool.py (shards deleted after use).
     Needs data/raw/ddd/shard_index.csv (shared/data_prep/ddd_inventory.py). --no-download skips this step
     (pool clips only, ~2.3 h).
Split: per speaker, max(2, 5 %) of the clips (lowest sha256(clip_id)) are validation (vocoder mel-L1 for the
pre-registered checkpoint choice), the rest training. Resumable: existing FLAC files and used shards are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shared.io import load_audio  # noqa: E402

SID = "b_km_knnvc_vocft"
POOL = REPO / "data" / "b_agent" / "ddd_pool"
OUT = REPO / "data" / "b_agent" / "vocft"
SHARDS = REPO / "data" / "b_agent" / "ddd_shards"
ZIP = REPO / "data" / "b_agent" / "colab" / f"{SID}_bundle.zip"
DATASET = "Digital-Divide-Data/khmer-speech-dataset"
MIN_CLIP, MAX_CLIP = 3.0, 15.0            # as build_pool.py
VAL_FRAC, MIN_VAL = 0.05, 2
CODE = ["prematch.py", "finetune.py", "README.md"]


# ------------------------------------------------------------------ pure helpers (unit-tested)

def check_speakers(speakers: dict, roles: pd.DataFrame, forbidden: set) -> None:
    """Every vocoder speaker must be a DDD target-pool speaker and never an eval/attacker speaker."""
    role = dict(zip(roles.speaker, roles.role))
    bad = {s: role.get(f"ddd-{s}") for s in speakers if role.get(f"ddd-{s}") != "target_pool_km"}
    clash = sorted(set(speakers) & forbidden | {f"ddd-{s}" for s in speakers} & forbidden)
    if bad or clash:
        raise SystemExit(f"refusing vocoder speakers: not target_pool_km {bad}, eval/attacker {clash}")


def split_clips(clip_ids: list[str], frac: float = VAL_FRAC, min_val: int = MIN_VAL) -> dict[str, str]:
    """Deterministic per-speaker split, independent of file order: lowest sha256(clip_id) → validation."""
    order = sorted(clip_ids, key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    n_val = min(len(order) - 1, max(min_val, round(frac * len(order))))
    return {c: ("val" if i < n_val else "train") for i, c in enumerate(order)}


def next_shard(index: pd.DataFrame, need: dict[str, float], done: set):
    """build_pool.py's greedy rule: the rarest speaker that still needs audio, its richest unused shard."""
    for spk in sorted((s for s, v in need.items() if v > 0),
                      key=lambda s: (index[index.speaker_id == s].seconds.sum(), s)):
        cand = index[(index.speaker_id == spk) & ~index.shard.isin(done)].sort_values(["seconds", "shard"], ascending=[False, True])
        if len(cand):
            return spk, cand.shard.iloc[0]
        need[spk] = 0                      # nothing left for this speaker: take what we have
    return None, None


# ------------------------------------------------------------------ steps

def have_seconds(spk: str) -> float:
    return sum(sf.info(str(p)).duration for p in (OUT / "clips" / spk).glob("*.flac"))


def save_flac(path: Path, wav) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, 16000, format="FLAC", subtype="PCM_16")


def from_pool(speakers: dict, target: float) -> None:
    for spk in speakers:
        for w in sorted((POOL / spk).glob("*.wav")):
            if have_seconds(spk) >= target:
                break
            out = OUT / "clips" / spk / f"{w.stem}.flac"
            if not out.exists():
                save_flac(out, load_audio(str(w), normalize=False))     # already shared.io-processed: no 2nd pass


def from_shards(speakers: dict, target: float) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    index = pd.read_csv(REPO / "data" / "raw" / "ddd" / "shard_index.csv")
    index = index[index.speaker_id.isin(speakers)]
    done_file = OUT / "_done_shards.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    need = {s: target - have_seconds(s) for s in speakers}
    while True:
        spk, shard = next_shard(index, need, done)
        if shard is None:
            break
        f = hf_hub_download(DATASET, f"data/{shard}", repo_type="dataset", local_dir=SHARDS)
        for r in sorted(pq.read_table(f).to_pylist(), key=lambda r: (r["speaker_id"], r["sentence_id"])):
            s = r["speaker_id"]
            out = OUT / "clips" / str(s) / f"{r['sentence_id']}.flac"
            if s not in need or need[s] <= 0 or out.exists() or not (MIN_CLIP <= r["duration"] <= MAX_CLIP):
                continue
            wav = load_audio(io.BytesIO(r["audio"]["bytes"]), trim=True, normalize=True)   # = build_pool.py
            save_flac(out, wav)
            need[s] -= len(wav) / 16000
        Path(f).unlink()
        done.add(shard)
        done_file.write_text("\n".join(sorted(done)))
        print(f"shard {shard}: " + ", ".join(f"{k} {max(v, 0) / 60:.1f}m left" for k, v in need.items() if v > 0), flush=True)


def write_manifest(speakers: dict) -> pd.DataFrame:
    pool_ids = {(s, w.stem) for s in speakers for w in (POOL / s).glob("*.wav")}
    rows = []
    for spk, gender in sorted(speakers.items()):
        files = sorted((OUT / "clips" / spk).glob("*.flac"))
        split = split_clips([f"{spk}/{f.stem}" for f in files])
        for f in files:
            cid = f"{spk}/{f.stem}"
            rows.append({"clip_id": cid, "speaker": spk, "gender": gender, "split": split[cid],
                         "seconds": round(sf.info(str(f)).duration, 3),
                         "source": "ddd_pool" if (spk, f.stem) in pool_ids else "ddd_shard",
                         "audio_path": f"{cid}.flac", "feat_path": f"{cid}.pt"})
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "manifest.csv", index=False)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    speakers = json.loads((POOL / "pool.json").read_text())["speakers"]
    sets = REPO / "shared" / "sets"
    forbidden = set(pd.read_csv(sets / "eval_v1" / "speakers.csv").speaker)
    if (sets / "attacker_train_v1.csv").exists():
        forbidden |= set(pd.read_csv(sets / "attacker_train_v1.csv").speaker)
    check_speakers(speakers, pd.read_csv(sets / "roles.csv"), forbidden)
    target = args.hours * 3600 / len(speakers)
    print(f"{len(speakers)} speakers, target {target / 60:.1f} min each ({args.hours} h)")
    from_pool(speakers, target)
    if not args.no_download:
        from_shards(speakers, target)
    m = write_manifest(speakers)
    per = m.groupby("speaker").seconds.sum().div(60).round(1).to_dict()
    info = {"speakers": len(speakers), "role": "target_pool_km (DDD, CC-BY-SA-4.0)", "hours_target": args.hours,
            "hours": round(m.seconds.sum() / 3600, 3), "hours_train": round(m[m.split == "train"].seconds.sum() / 3600, 3),
            "hours_val": round(m[m.split == "val"].seconds.sum() / 3600, 3), "clips": len(m),
            "clips_by_source": m.source.value_counts().to_dict(), "minutes_by_speaker": per,
            "downloads": not args.no_download}
    (OUT / "bundle_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    files = [OUT / "manifest.csv", OUT / "bundle_info.json"] + sorted((OUT / "clips").rglob("*.flac"))
    files += [REPO / "systems" / SID / c for c in CODE] + [REPO / "systems" / SID / "colab_b6_vocft.ipynb"]
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:          # FLAC is already compressed
        for p in files:
            z.write(p, p.relative_to(REPO))
    print(f"{len(files)} files, {ZIP.stat().st_size / 1e6:.0f} MB → {ZIP.relative_to(REPO)}")


if __name__ == "__main__":
    main()
