"""Build website/mock_results/ from the first local demo (notebooks/examples/first_week_demo/outputs/), in the TASKS.md §1 format.

Only REAL numbers from notebooks/examples/first_week_demo/outputs/results.json go into the mock: the per-clip ECAPA similarities.
Everything the demo did not measure (EER, CER, UTMOS, ρF0, RTF) stays null, as the contract allows.
Note the demo measured similarity against a separate ENROLLMENT clip of the same speaker, not
against the same utterance; metrics.json says so in `demo_similarity_against`.

    .venvs/website/bin/python website/make_mock.py              # → website/mock_results/
    .venvs/website/bin/python website/make_mock.py --synthetic  # + website/build/synthetic_results/

--synthetic adds fake systems with RANDOM numbers so the leaderboard and scatter plot can be
developed before shared/eval exists. They are flagged `"mock": true` and named "SYNTHETIC", the app
shows a warning banner, and they are written under website/build/ (gitignored), never published.
"""

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

WEBSITE = Path(__file__).resolve().parent
DEMO = WEBSITE.parent / "notebooks" / "examples" / "first_week_demo" / "outputs"
MOCK = WEBSITE / "mock_results"
SYNTH = WEBSITE / "build" / "synthetic_results"

MOCK_NOTE = "MOCK built by website/make_mock.py from notebooks/examples/first_week_demo/outputs/ (4 SLR42 clips, 2 speakers). Not an evaluation."

CARDS = {
    "original": {
        "id": "original",
        "name": "Original (no anonymization)",
        "track": "REF",
        "origin_language": "km",
        "family": "none",
        "how_it_works": "The unmodified Khmer recording. Every system is compared against it.",
        "khmer_adaptation": "none",
        "source": {"data": "https://www.openslr.org/42/"},
        "license": "CC-BY-SA-4.0 (OpenSLR SLR42 audio)",
        "params": {},
        "device_tested": None,
        "rtf": None,
        "live_demo": False,
        "entrypoint": None,
        "status": "done",
    },
    "a_en_mcadams": {
        "id": "a_en_mcadams",
        "name": "McAdams coefficient (VPC B2-style)",
        "track": "A",
        "origin_language": "en",
        "family": "signal-processing",
        "how_it_works": "Moves the resonances of the vocal tract (formants) with a simple formula, frame by "
                        "frame. No training and no neural network.",
        "khmer_adaptation": "none",
        "source": {
            "paper": "https://arxiv.org/abs/2011.01130",
            "code": "https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024",
        },
        "license": "demo re-implementation in notebooks/examples/first_week_demo/khmer_anonymization_demo.py",
        "params": {"alpha": 0.8, "lp_order": 20, "winlen_s": 0.02, "shift_s": 0.01},
        "device_tested": "Apple M3 Pro (CPU)",
        "rtf": None,
        "live_demo": True,
        "entrypoint": "systems/a_en_mcadams/anonymize.py:anonymize",
        "status": "done",
    },
    "a_en_knnvc": {
        "id": "a_en_knnvc",
        "name": "kNN-VC (target pool: SLR42 speaker 6753)",
        "track": "A",
        "origin_language": "en",
        "family": "voice-conversion",
        "how_it_works": "Turns each 20 ms of speech into WavLM features, swaps every frame for the closest-"
                        "matching frames of another speaker, then turns the result back into audio with a "
                        "HiFi-GAN vocoder.",
        "khmer_adaptation": "none (but this mock's target pool is a Khmer speaker, unlike Agent A's English pool)",
        "source": {
            "paper": "https://arxiv.org/abs/2305.18975",
            "code": "https://github.com/bshall/knn-vc",
        },
        "license": "MIT (code)",
        "params": {"k": 4, "prematched": True, "target_pool": "SLR42 speaker 6753, 100 clips, ~4.9 min"},
        "device_tested": "Apple M3 Pro (CPU)",
        "rtf": None,
        "live_demo": False,
        "entrypoint": None,
        "status": "done",
    },
}
DEMO_KEY = {"original": "orig", "a_en_mcadams": "mcadams", "a_en_knnvc": "knnvc"}
FILE_PREFIX = {"original": "orig_", "a_en_mcadams": "mcadams_", "a_en_knnvc": "knnvc_"}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_mock():
    demo = json.loads((DEMO / "results.json").read_text(encoding="utf-8"))
    rows = demo["results"]
    if MOCK.exists():
        shutil.rmtree(MOCK)

    for sid, card in CARDS.items():
        d = MOCK / sid
        write_json(d / "system.json", {**card, "mock": True, "notes": MOCK_NOTE})
        metrics = {
            "system_id": sid, "eval_set": "mock_demo_slr42_4clips", "date": "2026-10-01",
            "n_speakers": len({r["speaker"] for r in rows}), "n_trials": None,
            "eer_ignorant": None, "eer_lazy": None, "eer_semi": None, "eer_ci95": {},
            "cer": None, "cer_original": None, "utmos": None, "rho_f0": None,
            "demo_similarity": {r["clip"]: round(r[DEMO_KEY[sid]], 4) for r in rows},
            "demo_similarity_against": "enrollment",
            "notes": MOCK_NOTE + " Similarity = ECAPA cosine to a different (enrollment) clip of the same speaker.",
        }
        if sid == "original":
            # Cosine between enrollment clips of the two demo speakers: the "stranger" level.
            metrics["demo_stranger_similarity"] = round(demo["impostor"], 4)
        write_json(d / "metrics.json", metrics)
        for r in rows:
            src = DEMO / f"{FILE_PREFIX[sid]}{r['clip']}.wav"
            if src.exists():
                (d / "audio").mkdir(exist_ok=True)
                shutil.copy2(src, d / "audio" / f"{r['clip']}.wav")
            else:
                print(f"  warning: {src.name} not found, {sid} will show 'no audio' for {r['clip']}")

    with (MOCK / "demo_v1.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "speaker", "gender", "dataset", "text", "path"])
        for r in rows:
            # SLR42 speaker gender is not in the HF mirror's metadata → left empty.
            w.writerow([r["clip"], r["speaker"], "", "SLR42", r["text"], f"notebooks/examples/first_week_demo/outputs/orig_{r['clip']}.wav"])
    print(f"mock written to {MOCK} ({len(CARDS)} systems, {len(rows)} clips)")


def build_synthetic(n=6, seed=0):
    """Copy the mock and add systems with RANDOM metrics (UI testing only, never real)."""
    rng = random.Random(seed)
    if SYNTH.exists():
        shutil.rmtree(SYNTH)
    shutil.copytree(MOCK, SYNTH)
    clips = [r["utt_id"] for r in csv.DictReader((MOCK / "demo_v1.csv").open(encoding="utf-8"))]
    for sid in CARDS:  # give the copied systems fake numbers too
        m = json.loads((SYNTH / sid / "metrics.json").read_text(encoding="utf-8"))
        m.update(_fake_metrics(rng, reference=(sid == "original")))
        write_json(SYNTH / sid / "metrics.json", m)
    for i in range(n):
        track = "AB"[i % 2]
        sid = f"{track.lower()}_xx_synthetic{i + 1}"
        failed = i == n - 1
        write_json(SYNTH / sid / "system.json", {
            "id": sid, "name": f"SYNTHETIC test system {i + 1}", "track": track, "origin_language": "xx",
            "family": rng.choice(["voice-conversion", "ssl-disentanglement", "asr-tts", "codec-lm"]),
            "how_it_works": "Fake entry for website testing.", "khmer_adaptation": "none",
            "source": {}, "license": "n/a", "params": {}, "rtf": round(rng.uniform(0.05, 3), 2),
            "live_demo": False, "status": "failed" if failed else "done", "mock": True,
            "notes": "SYNTHETIC NUMBERS FOR UI TESTING. NOT A RESULT.",
        })
        if failed:
            continue  # a failed system has a card but no metrics/audio: tests the tolerant loader
        m = {"system_id": sid, "demo_similarity": {c: round(rng.uniform(0.05, 0.45), 4) for c in clips}}
        m.update(_fake_metrics(rng))
        if i == 1:
            m["cer"] = None  # partial metrics: must not crash the scatter plot
        write_json(SYNTH / sid / "metrics.json", m)
    print(f"synthetic test data written to {SYNTH}  (run with RESULTS_DIR={SYNTH})")


def _fake_metrics(rng, reference=False):
    eer = rng.uniform(1, 6) if reference else rng.uniform(10, 48)
    return {
        "n_speakers": 22, "n_trials": 1000,
        "eer_ignorant": round(eer + rng.uniform(0, 10), 2) if not reference else round(eer, 2),
        "eer_lazy": round(eer, 2), "eer_semi": None if reference else round(eer * rng.uniform(0.4, 0.9), 2),
        "eer_ci95": {"eer_lazy": [round(eer - 2, 2), round(eer + 2, 2)]},
        "cer": round(rng.uniform(8, 12) if reference else rng.uniform(10, 60), 2),
        "utmos": round(rng.uniform(1.5, 4.0), 2), "rho_f0": round(rng.uniform(0.3, 0.9), 2),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="also build fake-number test data in website/build/")
    args = ap.parse_args()
    build_mock()
    if args.synthetic:
        build_synthetic()
