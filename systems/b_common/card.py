"""Write results/<id>/system.json for Track B systems; RTF and output counts come from run_log.json.

    python systems/b_common/card.py <system_id>       (cards are defined in CARDS below)
"""

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KNNVC = {"paper": "https://arxiv.org/abs/2305.18975", "code": "https://github.com/bshall/knn-vc",
         "weights": "https://github.com/bshall/knn-vc/releases/tag/v0.1"}
DDD_POOL = ("Digital-Divide-Data/khmer-speech-dataset (CC-BY-SA-4.0): 17 speakers (7 F / 10 M), "
            "~8 min each, systems/b_km_knnvc_kmpool/build_pool.py")
KNNVC_COMMON = {"topk": 4, "wavlm_layer": 6, "vocoder": "prematched HiFi-GAN",
                "code_commit": "c616845c4e309e24d5927f15adbdf277a3d65358"}

CARDS = {
    "b_km_knnvc_kmpool": dict(
        name="kNN-VC (Khmer target pool)", family="voice-conversion",
        how_it_works="Same as kNN-VC with the English pool, but the new voices are 17 Khmer speakers. "
                     "Every 20 ms of speech is rebuilt from the 4 most similar 20 ms pieces of a Khmer stranger's voice.",
        khmer_adaptation="Target pool = 17 Khmer DDD speakers (~8 min each) instead of 40 English LibriSpeech "
                         "speakers. Everything else identical to a_en_knnvc (baseline).",
        baseline="a_en_knnvc", source=KNNVC,
        license="MIT (code + weights), CC-BY-SA-4.0 (DDD target voices: outputs are derivatives, attribute DDD)",
        params={**KNNVC_COMMON, "target_pool": DDD_POOL,
                "target_selection": "random speaker per utterance (any gender), seeded with sha256(utt_id)"},
        entrypoint="systems/b_km_knnvc_kmpool/anonymize.py:anonymize",
        run_params={"pool": "km", "selection": "random"}),
    "b_km_knnvc_kmpool_samegender": dict(
        name="kNN-VC (Khmer target pool, same-gender target)", family="voice-conversion",
        how_it_works="kNN-VC with the Khmer pool, but a woman's speech is always rebuilt from another Khmer "
                     "woman's voice and a man's from another man's.",
        khmer_adaptation="Khmer DDD target pool + same-gender target selection (research/01 §1 caveat).",
        baseline="b_km_knnvc_kmpool (random selection); a_en_knnvc (English pool)", source=KNNVC,
        license="MIT (code + weights), CC-BY-SA-4.0 (DDD target voices)",
        params={**KNNVC_COMMON, "target_pool": DDD_POOL,
                "target_selection": "random SAME-GENDER speaker per utterance, seeded with sha256(utt_id)"},
        entrypoint="systems/b_km_knnvc_kmpool/anonymize.py:anonymize",
        run_params={"pool": "km", "selection": "same_gender"}),
    "b_en_knnvc_samegender": dict(
        name="kNN-VC (English pool, same-gender target) — control", family="voice-conversion",
        how_it_works="Control experiment: kNN-VC with the English LibriSpeech voices, but always a same-gender voice. "
                     "Together with the other kNN-VC rows it separates the effect of the pool language from the "
                     "effect of the target-selection rule.",
        khmer_adaptation="none (control for B1: English pool of a_en_knnvc + same-gender selection)",
        baseline="a_en_knnvc", source=KNNVC,
        license="MIT (code + weights), CC-BY-4.0 (LibriSpeech target voices)",
        params={**KNNVC_COMMON, "target_pool": "LibriSpeech test-clean, 40 speakers (20 F / 20 M), "
                                               "AGENT-A's matching sets (read-only)",
                "target_selection": "random SAME-GENDER speaker per utterance, seeded with sha256(utt_id)"},
        entrypoint="systems/b_km_knnvc_kmpool/anonymize.py:anonymize",
        run_params={"pool": "en", "selection": "same_gender"}),
    "b_km_asr_tts": dict(
        name="ASR → TTS cascade (Khmer ASR + Khmer TTS)", family="asr-tts",
        how_it_works="A Khmer speech recognizer writes down the words, then a Khmer text-to-speech voice reads "
                     "them aloud. Only the words survive; every speaker comes out with the same synthetic voice.",
        khmer_adaptation="Both components are Khmer models: Qwen3-ASR-0.6B-Khmer → MMS-TTS-khm (VITS). "
                         "Maximum-privacy baseline (VPC 2024 B3 idea).",
        baseline="original; a_en_mcadams / a_en_knnvc for the trade-off",
        source={"paper": "https://arxiv.org/abs/2305.13516 (MMS)",
                "code": "https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer + https://huggingface.co/facebook/mms-tts-khm",
                "weights": "https://huggingface.co/facebook/mms-tts-khm"},
        license="Apache-2.0 (Qwen3-ASR-Khmer), CC-BY-NC-4.0 (MMS-TTS: research / non-commercial only)",
        params={"asr": "seanghay/Qwen3-ASR-0.6B-Khmer, CPU fp32", "tts": "facebook/mms-tts-khm, single voice",
                "tts_seed": "sha256(utt_id)"},
        entrypoint="systems/b_km_asr_tts/anonymize.py:anonymize", run_params={}),
    "b_km_private_knnvc": dict(
        name="Private kNN-VC with Khmer phone + duration predictors", family="voice-conversion",
        how_it_works="Like kNN-VC, but it also hides the speaker's rhythm: every Khmer phone gets a new length "
                     "(mostly predicted, partly real), and each sound is replaced by one of 16 typical versions of "
                     "that Khmer phone in a Khmer stranger's voice.",
        khmer_adaptation="Phone predictor (WavLM-24 → 32 Khmer phone classes) and duration predictor retrained on "
                         "~5 h of DDD speech with kfa forced alignments, replacing the English (SUPERB/LJSpeech) ones; "
                         "Khmer DDD target pool (17 speakers).",
        baseline="a_en_private_knnvc (English predictors, 4 LibriTTS targets); b_km_private_knnvc_enpred (ablation)",
        source={"paper": "https://arxiv.org/abs/2505.17584", "code": "https://github.com/carlosfranzreb/private_knnvc",
                "weights": "https://github.com/carlosfranzreb/private_knnvc/releases/tag/v1.0.0 + own Khmer predictors"},
        license="MIT (code + weights), CC-BY-SA-4.0 (DDD data for predictors and target voices)",
        params={"duration_prediction_weight": 0.7, "n_phone_clusters": 16, "predictors": "Khmer (kfa, DDD)",
                "target_pool": DDD_POOL, "target_selection": "random SAME-GENDER per utterance, sha256(utt_id)",
                "code_commit": "39e7570834534ab7ee3e30a15047ee6ba67a9e9e"},
        entrypoint="systems/b_km_private_knnvc/anonymize.py:anonymize", run_params={"predictors": "km"}),
    "b_km_private_knnvc_enpred": dict(
        name="Private kNN-VC, English predictors + Khmer targets (ablation)", family="voice-conversion",
        how_it_works="Ablation: the released English phone and duration predictors, but the same 17 Khmer target "
                     "voices as the Khmer version. Comparing the two isolates the effect of the Khmer predictors.",
        khmer_adaptation="Khmer DDD target pool only; predictors as released (English).",
        baseline="a_en_private_knnvc",
        source={"paper": "https://arxiv.org/abs/2505.17584", "code": "https://github.com/carlosfranzreb/private_knnvc",
                "weights": "https://github.com/carlosfranzreb/private_knnvc/releases/tag/v1.0.0"},
        license="MIT (code + weights), CC-BY-SA-4.0 (DDD target voices)",
        params={"duration_prediction_weight": 0.7, "n_phone_clusters": 16, "predictors": "English (released)",
                "target_pool": DDD_POOL, "target_selection": "random SAME-GENDER per utterance, sha256(utt_id)",
                "code_commit": "39e7570834534ab7ee3e30a15047ee6ba67a9e9e"},
        entrypoint="systems/b_km_private_knnvc/anonymize.py:anonymize", run_params={"predictors": "en"}),
}

SSLSAS_SRC = {"paper": "https://arxiv.org/abs/2202.13097", "code": "https://github.com/nii-yamagishilab/SSL-SAS",
              "weights": "https://zenodo.org/records/6529898"}
SSLSAS_COMMON = {"content": "HuBERT-base soft units (200)", "f0": "YAAPT, original contour kept",
                 "speaker": "selection-based pseudo x-vector, speaker-level (systems/b_km_sslsas/build_pseudo.py)",
                 "selection_rule": "WORLD=ceil(n_same_gender/2) farthest, REGION=ceil(WORLD/2) averaged (released: 200/100 of ~1,160)",
                 "code_commit": "07e51d369f2b8e592fb9b02949d59592cf08222a",
                 "port": "fairseq-free inference port (torchaudio HuBERT-base + released Generator/YAAPT code)"}
SSLSAS_HOW = ("A self-supervised model keeps WHAT is said (soft speech units) and the pitch melody; the voice "
              "is replaced by an artificial 'pseudo-speaker' made by averaging several voices that sound most "
              "unlike the speaker, and a neural vocoder synthesizes the result.")
CARDS.update({
    "b_en_sslsas": dict(
        name="SSL-SAS (English pseudo-speaker pool, LibriTTS vocoder) — control", family="ssl-disentanglement",
        how_it_works=SSLSAS_HOW, khmer_adaptation="none (control for B4: small English pool = A2's 40 LibriSpeech voices, same size class and rule as the Khmer pool)",
        baseline="A3 a_en_sslsas (released 1,160-voice LibriTTS-500 pool, run by AGENT-A through this port)",
        source=SSLSAS_SRC, license="CC-BY-NC-4.0 (code), CC-BY-4.0 (weights), CC-BY-4.0 (LibriSpeech pool)",
        params={**SSLSAS_COMMON, "pool": "40 LibriSpeech test-clean speakers (20 F / 20 M)", "vocoder": "LibriTTS-100 HiFi-GAN"},
        entrypoint="systems/b_km_sslsas/anonymize.py:anonymize", run_params={"pool": "en", "vocoder": "libritts"}),
    "b_km_sslsas_kmpool": dict(
        name="SSL-SAS (Khmer pseudo-speaker pool)", family="ssl-disentanglement",
        how_it_works=SSLSAS_HOW + " Here the voices averaged are Khmer speakers.",
        khmer_adaptation="Pseudo-speakers built from the 17 Khmer DDD pool voices instead of an English pool.",
        baseline="b_en_sslsas (same-size English pool); A3 a_en_sslsas (released pool)", source=SSLSAS_SRC,
        license="CC-BY-NC-4.0 (code), CC-BY-4.0 (weights), CC-BY-SA-4.0 (DDD pool)",
        params={**SSLSAS_COMMON, "pool": DDD_POOL, "vocoder": "LibriTTS-100 HiFi-GAN"},
        entrypoint="systems/b_km_sslsas/anonymize.py:anonymize", run_params={"pool": "km", "vocoder": "libritts"}),
    "b_km_sslsas_multilan_kmpool": dict(
        name="SSL-SAS (Khmer pool, multilingual vocoder)", family="ssl-disentanglement",
        how_it_works=SSLSAS_HOW + " Khmer pseudo-voices, and a vocoder trained on 8 languages instead of English only.",
        khmer_adaptation="Khmer DDD pseudo-speaker pool + the released multilingual HiFi-GAN (Multilingual LibriSpeech).",
        baseline="b_km_sslsas_kmpool (English vocoder)", source=SSLSAS_SRC,
        license="CC-BY-NC-4.0 (code), CC-BY-4.0 (weights), CC-BY-SA-4.0 (DDD pool)",
        params={**SSLSAS_COMMON, "pool": DDD_POOL, "vocoder": "multilingual HiFi-GAN (MLS)"},
        entrypoint="systems/b_km_sslsas/anonymize.py:anonymize", run_params={"pool": "km", "vocoder": "multilan"}),
})


def card_def(system_id: str) -> dict:
    """CARDS entry; `<id>_v2` (slot ⑪ eval_v2 re-run, shared.eval.fork_v2) is derived from `<id>`."""
    if system_id in CARDS:
        return dict(CARDS[system_id])
    base = system_id[:-3] if system_id.endswith("_v2") else None
    if base not in CARDS:
        raise SystemExit(f"no card for {system_id}")
    c = dict(CARDS[base])
    c["name"] += " [eval_v2 labels]"
    c["khmer_adaptation"] += (f" Re-run of {base} with the eval_v2 gender labels (SLR42 speakers = female; LEAD "
                              "2026-10-07, slot ⑪): only the relabelled speakers' utterances were converted again; "
                              "all other outputs are byte-identical copies from the v1 run (shared.eval.fork_v2).")
    c["baseline"] += " (compare with the baseline's own _v2 re-run where it is gender-dependent)"
    return c


def write(system_id: str, status: str = "done", notes: str = "", extra: dict | None = None):
    c = card_def(system_id)
    run = json.loads((REPO / "results" / system_id / "run_log.json").read_text())
    sets = run["sets"]
    # the full eval run's RTF (a slot ⑪ eval_v2 re-run may cover only the relabelled utterances)
    rtf = next((sets[k]["rtf"] for k in ("eval_v1", "eval_v2", "demo_v1", "demo_v2") if sets.get(k, {}).get("rtf")),
               None)
    # what ran last (shared.batch logs its --params); equals CARDS[...]["run_params"] for every v1 run
    run_params = run["params"] if run.get("params") is not None else c.get("run_params")
    # TASKS §6 rule: live only if a 5 s clip takes < ~30 s on CPU. All Track B systems run on CPU and the RTF
    # is measured warm (shared.batch leaves the warm-up call out), so 5·RTF is the warm time per 5 s clip.
    live = rtf is not None and 5 * rtf < 30
    card = {"id": system_id, "name": c["name"], "track": "B", "origin_language": system_id.split("_")[1],
            "family": c["family"], "how_it_works": c["how_it_works"], "khmer_adaptation": c["khmer_adaptation"],
            "baseline": c["baseline"], "source": c["source"], "license": c["license"],
            "params": {**c["params"], "run_params": run_params},
            "device_tested": "Apple M3 Pro (CPU)", "rtf": rtf, "live_demo": live,
            "live_demo_basis": f"warm CPU time for a 5 s clip ≈ 5 × RTF = {5 * rtf:.1f} s" if rtf else None,
            "entrypoint": c["entrypoint"], "status": status, "notes": notes,
            "input_sets": [f"shared/sets/{k}.csv" if k.startswith("demo") else f"shared/sets/{k}/utts.csv"
                           for k in sets],
            "n_outputs": {k: v["done"] + v["skipped_existing"] for k, v in sets.items()},
            "date_run": run["date"][:10], **(extra or {})}
    (REPO / "results" / system_id / "system.json").write_text(json.dumps(card, ensure_ascii=False, indent=2))
    print(json.dumps(card, ensure_ascii=False, indent=1)[:600])


if __name__ == "__main__":
    write(sys.argv[1], *(sys.argv[2:3] or []))
