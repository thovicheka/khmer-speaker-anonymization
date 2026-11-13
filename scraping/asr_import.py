"""Bring the GPU's transcripts (scraping/modal_asr.py) back into the database on Kali.

    python -m scraping.asr_import --run 2026-11-06 --compare-only   # after the smoke test: GPU text vs Kali text
    python -m scraping.asr_import --run 2026-11-06                  # fill transcript_asr for every finished pack

Steps: copy <prefix>/asr/<run>/out/ from R2 (rclone copy, never deletes), compare the GPU's text with Kali's on the
pieces both have transcribed, then write the GPU's text into `transcript_asr` only where it is still empty (Kali's own
text and every teammate's `transcript_human` are never touched). The model name is stored with a "@modal-<gpu>" tag
so the thesis can say which pieces were made where. When every pack of the run is imported, asr/<run>/IMPORTED is
written and Kali's `transcribe` stops skipping that run's pieces.

The comparison is only a check that the GPU runs the model the same way as Kali. It is not an accuracy number:
accuracy (CER) needs a human transcript (rule: never measure CER against an ASR's own text).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402
from scraping.asr_pack import read_clips, remote, run_dir  # noqa: E402

ASR_MODEL = "seanghay/Qwen3-ASR-0.6B-Khmer"   # = shared.eval.models.ASR_MODEL (not imported: it loads torch)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def compare(pairs: list[tuple[str, str]]) -> dict:
    """pairs = (kali_text, gpu_text). Character difference rate = edits / Kali's characters, spaces ignored."""
    if not pairs:
        return {"pieces": 0}
    edits = chars = same = 0
    for k, g in pairs:
        k2, g2 = k.replace(" ", ""), g.replace(" ", "")
        d = edit_distance(k2, g2)
        edits, chars, same = edits + d, chars + len(k2), same + (d == 0)
    return {"pieces": len(pairs), "identical": same, "identical_pct": round(100 * same / len(pairs), 1),
            "char_diff_pct": round(100 * edits / max(chars, 1), 2)}


def read_out(run: str) -> tuple[dict[str, str], dict[str, dict]]:
    texts, stats = {}, {}
    out = run_dir(run) / "out"
    for p in sorted(out.glob("pack_*.csv")) if out.is_dir() else []:
        with p.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                texts[r["clip_id"]] = r["transcript_asr"]
        js = p.with_suffix(".json")
        if js.exists():
            stats[p.stem] = json.loads(js.read_text())
    return texts, stats


def gpu_tag(stats: dict[str, dict]) -> str:
    gpus = {s.get("gpu", "") for s in stats.values()}
    name = next(iter(gpus)) if len(gpus) == 1 else "gpu"
    if "CPU" in name:                      # packs transcribed on a CPU (scraping/cpu_asr.py), e.g. "Apple M3 Pro CPU"
        return f"{ASR_MODEL}@cpu-{name.replace(' CPU', '').replace(' ', '')}"
    return f"{ASR_MODEL}@modal-{name.replace('NVIDIA ', '').replace(' ', '')}"


def pack_of(run: str) -> dict[str, str]:
    """clip_id -> pack name, so each transcript is tagged with the machine that made it."""
    out = run_dir(run) / "out"
    res = {}
    for p in sorted(out.glob("pack_*.csv")) if out.is_dir() else []:
        with p.open(encoding="utf-8") as f:
            res.update({r["clip_id"]: p.stem for r in csv.DictReader(f)})
    return res


def run_import(run: str, compare_only: bool, download: bool = True) -> dict:
    clips = read_clips(run)
    if not clips:
        raise SystemExit(f"no run {run}: {run_dir(run) / 'clips.csv'} not found")
    if download:
        from scraping.backup_r2 import rclone
        rclone("copy", remote(run, "out"), str(run_dir(run) / "out"))
    texts, stats = read_out(run)
    tag = gpu_tag(stats)
    with db.connect() as con:
        rows =con.execute("SELECT clip_id, transcript_asr, asr_model FROM segments WHERE clip_id IN "
                           "(SELECT value FROM json_each(?))", (json.dumps(list(texts)),)).fetchall()
        have = {r["clip_id"]: r["transcript_asr"] for r in rows
                if r["transcript_asr"] is not None and "@modal" not in (r["asr_model"] or "")}
        result = {"packs_with_text": len(stats), "pieces_with_text": len(texts),
                  "vs_kali": compare([(have[c], t) for c, t in texts.items() if c in have])}
        audio = sum(s.get("audio_s", 0) for s in stats.values())
        asr = sum(s.get("asr_s", 0) for s in stats.values())
        if asr:
            result["speed_x_real_time"] = round(audio / asr, 1)
        if not compare_only:
            packs = pack_of(run)
            tags = {k: gpu_tag({k: v}) for k, v in stats.items()}     # per pack: GPU and CPU packs can be mixed
            n = con.executemany("UPDATE segments SET transcript_asr=?, asr_model=? WHERE clip_id=? AND transcript_asr IS NULL",
                                [(t, tags.get(packs.get(c), tag), c) for c, t in texts.items() if c not in have]).rowcount
            result["filled"] = n
            all_packs = {r["pack"] for r in clips}
            if all_packs <= set(stats):
                (run_dir(run) / "IMPORTED").write_text(json.dumps(result) + "\n")
                result["run_complete"] = True
            v = result["vs_kali"]
            db.say(con, "asr_import", f"run {run}: {n} GPU transcripts saved from {len(stats)} packs"
                                      + (f"; vs Kali on {v['pieces']} pieces: {v['identical_pct']}% identical, "
                                         f"{v['char_diff_pct']}% characters differ" if v["pieces"] else ""))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--compare-only", action="store_true", help="only compare with Kali's text, change nothing")
    ap.add_argument("--no-download", action="store_true", help="use the files already in asr/<run>/out")
    a = ap.parse_args()
    print(json.dumps(run_import(a.run, a.compare_only, not a.no_download), indent=1))


if __name__ == "__main__":
    main()
