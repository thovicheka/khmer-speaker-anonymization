"""A11: sanity check of our pipeline on English (LibriSpeech dev-clean). Plan + pass criteria: research/05 §6.

Same attacker as the Khmer harness (shared/eval: SpeechBrain ECAPA, speaker model = mean of 3 enrollment
embeddings, same-gender trials, ignorant + lazy-informed EER with speaker-bootstrap CI), plus English WER with
Whisper-small (Whisper English normalizer), because the Khmer CER model cannot score English.

  1. .venvs/eval/bin/python -m systems.a_common.sanity_libri make-set
       → data/a_agent/sanity_libri/{utts.csv, trials.csv}  (40 speakers × (3 enroll + 10 trial), ≥ 3 s)
  2. each system with its own unchanged runner, outputs kept apart from the Khmer results:
       .venvs/a_en_mcadams/bin/python systems/a_en_mcadams/run.py --set data/a_agent/sanity_libri/utts.csv \
           --splits test --out results/a_sanity_libri/a_en_mcadams
  3. .venvs/eval/bin/python -m systems.a_common.sanity_libri score --system a_en_mcadams   (and --system original)
       → results/a_sanity_libri/<id>/sanity_metrics.json, results/a_sanity_libri/summary.json
Data: LibriSpeech dev-clean (https://www.openslr.org/12, CC-BY-4.0) in data/a_agent/LibriSpeech/dev-clean.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
LIBRI = REPO / "data" / "a_agent" / "LibriSpeech"
SET_DIR = REPO / "data" / "a_agent" / "sanity_libri"
OUT = REPO / "results" / "a_sanity_libri"
N_ENROLL, N_TRIAL, MIN_S = 3, 10, 3.0
WER_MODEL = "openai/whisper-small"


def make_set():
    gender = {}
    for line in (LIBRI / "SPEAKERS.TXT").read_text().splitlines():
        p = [x.strip() for x in line.split("|")]
        if not line.startswith(";") and len(p) >= 3 and p[2] == "dev-clean":
            gender[p[0]] = {"F": "female", "M": "male"}[p[1]]
    texts = {}
    for t in (LIBRI / "dev-clean").glob("*/*/*.trans.txt"):
        for line in t.read_text().splitlines():
            u, txt = line.split(" ", 1)
            texts[u] = txt
    rows = []
    for spk in sorted(gender, key=int):
        files = sorted((LIBRI / "dev-clean" / spk).glob("*/*.flac"))
        files = [f for f in files if sf.info(f).duration >= MIN_S]
        assert len(files) >= N_ENROLL + N_TRIAL, spk
        step = len(files) // (N_ENROLL + N_TRIAL)
        pick = files[::step][: N_ENROLL + N_TRIAL]           # spread over chapters, deterministic
        for i, f in enumerate(pick):
            rows.append({"utt_id": f"libri_{f.stem}", "speaker": f"libri_{spk}", "gender": gender[spk],
                         "dataset": "librispeech_dev_clean", "text": texts[f.stem],
                         "path": str(f.relative_to(REPO)), "role": "enroll" if i < N_ENROLL else "trial",
                         "split": "test"})
    utts = pd.DataFrame(rows)
    spk_g = dict(zip(utts.speaker, utts.gender))
    tr = utts[utts.role == "trial"]
    trials = [{"enroll_speaker": s, "trial_utt": u, "trial_speaker": ts, "gender": spk_g[s],
               "label": "target" if s == ts else "nontarget", "same_gender": spk_g[s] == spk_g[ts]}
              for s in sorted(spk_g) for u, ts in zip(tr.utt_id, tr.speaker)]
    SET_DIR.mkdir(parents=True, exist_ok=True)
    utts.to_csv(SET_DIR / "utts.csv", index=False)
    pd.DataFrame(trials).to_csv(SET_DIR / "trials.csv", index=False)
    t = pd.DataFrame(trials)
    print(f"{utts.speaker.nunique()} speakers ({(pd.Series(spk_g).value_counts()).to_dict()}), {len(utts)} utts, "
          f"{int(t.same_gender.sum())} same-gender trials ({int(((t.label == 'target') & t.same_gender).sum())} target)")


_asr = {}


def transcribe(paths):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from shared.io import load_audio
    if not _asr:
        _asr["p"] = WhisperProcessor.from_pretrained(WER_MODEL)
        _asr["m"] = WhisperForConditionalGeneration.from_pretrained(WER_MODEL).eval()
    p, m = _asr["p"], _asr["m"]
    out = []
    for i in range(0, len(paths), 8):
        wavs = [load_audio(x, normalize=False) for x in paths[i:i + 8]]
        feats = p(wavs, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            ids = m.generate(feats, language="en", task="transcribe")
        out += p.batch_decode(ids, skip_special_tokens=True)
    return out


def score(system: str):
    import jiwer
    from shared.eval import models
    from shared.eval.run import eer_block, score_trials, speaker_models
    utts = pd.read_csv(SET_DIR / "utts.csv")
    trials = pd.read_csv(SET_DIR / "trials.csv")
    ref = {u: REPO / p for u, p in zip(utts.utt_id, utts.path)}
    sysdir = OUT / system
    anon = ref if system == "original" else {u: sysdir / "eval_audio" / f"{u}.wav" for u in utts.utt_id}
    missing = [u for u, p in anon.items() if not p.exists()]
    assert not missing, f"{len(missing)} outputs missing in {sysdir}/eval_audio (e.g. {missing[:3]})"

    def cached(name, sysd, items, fn):
        cp = sysd / f"sanity_cache_{name}.json"
        c = json.loads(cp.read_text()) if cp.exists() else {}
        todo = [u for u in items if u not in c]
        if todo:
            for u, v in zip(todo, fn([str(items[u]) for u in todo])):
                c[u] = v.tolist() if hasattr(v, "tolist") else v
            sysd.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(c))
        return c

    e_ref = cached("ecapa", OUT / "original", ref, models.ecapa_embed)
    e_sys = e_ref if system == "original" else cached("ecapa", sysdir, anon, models.ecapa_embed)
    ign = eer_block(trials, score_trials(trials, speaker_models(e_ref, utts), e_sys), ci=True)
    lazy = eer_block(trials, score_trials(trials, speaker_models(e_sys, utts), e_sys), ci=True)

    tr = utts[utts.role == "trial"]
    h_ref = cached("whisper", OUT / "original", {u: ref[u] for u in tr.utt_id}, transcribe)
    h_sys = h_ref if system == "original" else cached("whisper", sysdir, {u: anon[u] for u in tr.utt_id}, transcribe)
    norm = _asr["p"].tokenizer.normalize if _asr else _norm()
    refs_txt = [norm(t) for t in tr.text]
    wer = 100 * jiwer.wer(refs_txt, [norm(h_sys[u]) for u in tr.utt_id])
    wer_orig = 100 * jiwer.wer(refs_txt, [norm(h_ref[u]) for u in tr.utt_id])
    res = {"system_id": system, "set": "librispeech dev-clean, 40 spk, 3 enroll + 10 trial each",
           "n_trials": int(trials.same_gender.sum()), "eer_ignorant": ign["eer"], "eer_lazy": lazy["eer"],
           "eer_ci95": {"eer_ignorant": ign.get("ci95"), "eer_lazy": lazy.get("ci95")},
           "details": {"ignorant": ign, "lazy": lazy}, "wer": wer, "wer_original": wer_orig,
           "asr": WER_MODEL + " (Whisper English normalizer)", "asv": models.ASV_MODEL}
    res = json.loads(json.dumps(res, default=float))
    (sysdir if system != "original" else OUT / "original").mkdir(parents=True, exist_ok=True)
    ((sysdir if system != "original" else OUT / "original") / "sanity_metrics.json").write_text(json.dumps(res, indent=2))
    summ_p = OUT / "summary.json"
    summ = json.loads(summ_p.read_text()) if summ_p.exists() else {}
    summ[system] = {k: (round(v, 2) if isinstance(v, float) else v)
                    for k, v in res.items() if k in ("eer_ignorant", "eer_lazy", "wer", "wer_original")}
    summ_p.write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ[system]))


def _norm():
    from transformers import WhisperTokenizer
    return WhisperTokenizer.from_pretrained(WER_MODEL).normalize


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make-set", "score"])
    ap.add_argument("--system", default="original")
    a = ap.parse_args()
    make_set() if a.cmd == "make-set" else score(a.system)
