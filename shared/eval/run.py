"""Shared evaluation harness: one command → results/<system_id>/metrics.json.

    .venvs/eval/bin/python -m shared.eval.run --system a_en_mcadams
    .venvs/eval/bin/python -m shared.eval.run --system a_en_mcadams --splits dev,test --metrics asv,cer
    .venvs/eval/bin/python -m shared.eval.run --system a_en_mcadams --eval-set eval_v1     # reference appendix

Eval sets (shared/eval/evalsets.py): --eval-set eval_v2 (default, headline) → results/<id>/metrics.json;
eval_v1 (original SLR42 labels, appendix) → results/<id>/metrics_eval_v1.json. Same utterances, so the caches
serve both. A metrics.json still holding eval_v1 numbers is moved to metrics_eval_v1.json (byte-identical) the
first time the headline set is evaluated.

Expects the system's outputs (16 kHz mono WAV, one file per utt_id):
    results/<id>/eval_audio/<utt_id>.wav   for every row of shared/sets/eval_v2/utts.csv (= eval_v1 utts)
    results/<id>/audio/<utt_id>.wav        for every row of shared/sets/demo_v2.csv (= demo_v1 clips; website)
The reference row `--system original` reads the unmodified clips straight from the manifests.

Metrics (research/01 §3, research/02 §4). Units: EER and CER in %, UTMOS on 1–5, rho_f0 in [-1, 1].
  eer_ignorant  enrollment = ORIGINAL audio, trials = anonymized         (pretrained ECAPA, cosine)
  eer_lazy      enrollment = anonymized (same system), trials = anonymized (pretrained ECAPA, cosine)
  eer_semi      written by shared/eval/attacker.py (B7, ECAPA fine-tuned on anonymized speech); kept on reruns
  Headline EERs use same-gender trials (VPC convention), pooled over genders; per-gender + mixed in details.
  eer_ci95      speaker-level bootstrap (1000×) over trial speakers
  cer           Qwen3-ASR-0.6B-Khmer, corpus CER, space/punctuation-insensitive, on cer_<split>.csv
  utmos         UTMOSv2 mean over a fixed subset (first --mos-per-speaker trial utts per speaker)
  rho_f0        mean per-utterance Pearson F0 correlation original vs anonymized (DTW if durations differ)
  demo_similarity  ECAPA cosine(speaker's ORIGINAL enrollment model, anonymized demo clip) for every demo_v1 clip
Per-utterance features are cached in results/<id>/eval_cache/ (keyed on file size + mtime), so reruns are cheap.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from shared.eval import evalsets, models
from shared.eval.scoring import bootstrap_eer_ci, corpus_cer, eer
from shared.io import REPO, RESULTS, SETS

HARNESS_VERSION = "1.1"     # 1.1 (2026-10-07): --eval-set; eval_v1 numbers byte-identical to 1.0
ALL_METRICS = ("asv", "cer", "mos", "f0", "demo")
OPTIONAL_METRICS = ("cer_alt",)   # independent Whisper-Khmer CER on iAny clips (needed for B2's circularity)


# ------------------------------------------------------------------ cache

class Cache:
    """Per-utterance cache {key: {"sig": "<size>:<mtime_ns>", "v": value}} stored as JSON."""

    def __init__(self, path: Path, force: bool = False):
        self.path = path
        self.data = {} if force or not path.exists() else json.loads(path.read_text())

    @staticmethod
    def sig(p: Path) -> str:
        s = p.stat()
        return f"{s.st_size}:{s.st_mtime_ns}"

    def get_many(self, items: dict[str, Path], fn, label: str):
        """items: key → audio path. fn(list[paths]) → list[values]. Computes only stale/missing keys."""
        todo = [k for k, p in items.items() if self.data.get(k, {}).get("sig") != self.sig(p)]
        if todo:
            print(f"  {label}: computing {len(todo)}/{len(items)} ...", flush=True)
            chunk = 32
            for i in range(0, len(todo), chunk):
                ks = todo[i:i + chunk]
                vals = fn([str(items[k]) for k in ks])
                for k, v in zip(ks, vals):
                    self.data[k] = {"sig": self.sig(items[k]), "v": v}
                self.save()
        return {k: self.data[k]["v"] for k in items}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        gi = self.path.parent / ".gitignore"
        if not gi.exists():
            gi.write_text("*\n")
        self.path.write_text(json.dumps(self.data, ensure_ascii=False))


# ------------------------------------------------------------------ helpers

def _ver(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), n)


def find_output(sysdir: Path, utt_id: str) -> Path:
    """Eval outputs live in eval_audio/ (shared.batch layout); audio/ is accepted as a fallback."""
    p = sysdir / "eval_audio" / f"{utt_id}.wav"
    if p.exists():
        return p
    q = sysdir / "audio" / f"{utt_id}.wav"
    return q if q.exists() else p


def speaker_models(emb: dict[str, list], utts: pd.DataFrame) -> dict[str, np.ndarray]:
    """Speaker model = mean of the L2-normalized enrollment embeddings, renormalized."""
    out = {}
    for spk, g in utts[utts.role == "enroll"].groupby("speaker"):
        m = np.mean([emb[u] for u in g.utt_id], axis=0)
        out[spk] = m / np.linalg.norm(m)
    return out


def score_trials(trials: pd.DataFrame, enroll: dict, trial_emb: dict) -> np.ndarray:
    E = np.stack([enroll[s] for s in trials.enroll_speaker])
    T = np.stack([np.asarray(trial_emb[u]) for u in trials.trial_utt])
    return (E * T).sum(axis=1)


def eer_block(trials: pd.DataFrame, scores: np.ndarray, ci: bool) -> dict:
    lab = (trials.label == "target").to_numpy().astype(int)
    sg = trials.same_gender.to_numpy()
    out = {"eer": eer(scores[sg], lab[sg])}
    if ci:
        out["ci95"] = bootstrap_eer_ci(scores[sg], lab[sg], trials.trial_speaker.to_numpy()[sg])
    for g in ("male", "female"):
        m = (trials.gender == g).to_numpy()
        out[f"eer_{g}"] = eer(scores[m], lab[m])
    out["eer_all_trials"] = eer(scores, lab)   # incl. cross-gender non-targets (easier)
    return out


# ------------------------------------------------------------------ main

def evaluate_split(split, args, sysdir, ref_cache, sys_cache, is_orig):
    sd = evalsets.set_dir(args.eval_set)
    utts = pd.read_csv(sd / "utts.csv")
    utts = utts[utts.split == split]
    trials = pd.read_csv(sd / f"trials_{split}.csv")
    cer_set = pd.read_csv(sd / f"cer_{split}.csv")

    ref = {u: REPO / p for u, p in zip(utts.utt_id, utts.path)}
    anon = ref if is_orig else {u: find_output(sysdir, u) for u in utts.utt_id}
    missing = [u for u, p in anon.items() if not p.exists()]
    if missing and not args.allow_partial:
        sys.exit(f"[{split}] {len(missing)}/{len(anon)} eval files missing in {sysdir / 'eval_audio'} "
                 f"(e.g. {missing[:3]}). Run the system on shared/sets/{args.eval_set}/utts.csv or pass --allow-partial.")
    if missing:   # drop missing utts everywhere
        keep = set(anon) - set(missing)
        anon = {u: p for u, p in anon.items() if u in keep}
        utts = utts[utts.utt_id.isin(keep)]
        trials = trials[trials.trial_utt.isin(keep) & trials.enroll_speaker.isin(
            utts[utts.role == "enroll"].speaker.unique())]
        cer_set = cer_set[cer_set.utt_id.isin(keep)]

    res = {"n_speakers": int(utts.speaker.nunique()), "n_trials": int(trials.same_gender.sum()),
           "n_target_trials": int(((trials.label == "target") & trials.same_gender).sum()),
           "coverage": f"{len(anon)}/{len(ref)}"}
    if not is_orig:
        why = evalsets.provisional(args.system, args.eval_set, list(anon.values()))
        if why:
            res["provisional"] = why

    if "asv" in args.metrics:
        e_ref = ref_cache.get_many({f"asv:{u}": p for u, p in ref.items()}, lambda ps: models.ecapa_embed(ps).tolist(), "ECAPA (original)")
        e_ref = {k[4:]: v for k, v in e_ref.items()}
        if is_orig:
            e_sys = e_ref
        else:
            e_sys = sys_cache.get_many({f"asv:{u}": p for u, p in anon.items()}, lambda ps: models.ecapa_embed(ps).tolist(), "ECAPA (system)")
            e_sys = {k[4:]: v for k, v in e_sys.items()}
        ign = eer_block(trials, score_trials(trials, speaker_models(e_ref, utts), e_sys), ci=True)
        lazy = eer_block(trials, score_trials(trials, speaker_models(e_sys, utts), e_sys), ci=True)
        res["asv"] = {"ignorant": ign, "lazy": lazy}

    if "cer" in args.metrics:
        refs_txt = dict(zip(cer_set.utt_id, cer_set.text))
        h_ref = ref_cache.get_many({f"asr:{u}": ref[u] for u in cer_set.utt_id}, models.transcribe, "ASR (original)")
        h_sys = h_ref if is_orig else sys_cache.get_many({f"asr:{u}": anon[u] for u in cer_set.utt_id}, models.transcribe, "ASR (system)")
        ids = list(cer_set.utt_id)
        res["cer"] = corpus_cer([refs_txt[u] for u in ids], [h_sys[f"asr:{u}"] for u in ids])
        res["cer_original"] = corpus_cer([refs_txt[u] for u in ids], [h_ref[f"asr:{u}"] for u in ids])
        res["cer_by_dataset"] = {
            ds: _r(corpus_cer([refs_txt[u] for u in g.utt_id], [h_sys[f"asr:{u}"] for u in g.utt_id]))
            for ds, g in cer_set.groupby("dataset")}

    if "cer_alt" in args.metrics:
        alt = cer_set[cer_set.dataset == "iany"]
        refs_txt = dict(zip(alt.utt_id, alt.text))
        ids = list(alt.utt_id)
        a_ref = ref_cache.get_many({f"asr_alt:{u}": ref[u] for u in ids}, models.transcribe_alt, "ASR-alt (original)")
        a_sys = a_ref if is_orig else sys_cache.get_many({f"asr_alt:{u}": anon[u] for u in ids}, models.transcribe_alt, "ASR-alt (system)")
        res["cer_alt"] = corpus_cer([refs_txt[u] for u in ids], [a_sys[f"asr_alt:{u}"] for u in ids])
        res["cer_alt_original"] = corpus_cer([refs_txt[u] for u in ids], [a_ref[f"asr_alt:{u}"] for u in ids])
        res["cer_alt_n"] = len(ids)

    if "mos" in args.metrics:
        sub = utts[utts.role == "trial"].groupby("speaker").head(args.mos_per_speaker).utt_id.tolist()
        dev = models.mos_device()
        m_ref = ref_cache.get_many({f"mos:{dev}:{u}": ref[u] for u in sub}, lambda ps: models.utmos(ps, dev), f"UTMOSv2/{dev} (original)")
        m_sys = m_ref if is_orig else sys_cache.get_many({f"mos:{dev}:{u}": anon[u] for u in sub}, lambda ps: models.utmos(ps, dev), f"UTMOSv2/{dev} (system)")
        res["utmos"] = float(np.mean(list(m_sys.values())))
        res["utmos_original"] = float(np.mean(list(m_ref.values())))
        res["utmos_n"] = len(sub)
        res["utmos_device"] = dev

    if "f0" in args.metrics:
        tr = utts[utts.role == "trial"].utt_id.tolist()
        if is_orig:
            res["rho_f0"], res["rho_f0_dtw_fraction"] = 1.0, 0.0
        else:
            items = {f"f0:{u}": anon[u] for u in tr}
            vals = sys_cache.get_many(items, lambda ps: [list(models.rho_f0(str(ref[Path(p).stem]), p)) for p in ps], "rho F0")
            rhos = [v[0] for v in vals.values() if v[0] is not None and not math.isnan(v[0])]
            res["rho_f0"] = float(np.mean(rhos)) if rhos else None
            res["rho_f0_dtw_fraction"] = float(np.mean([bool(v[1]) for v in vals.values()]))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, help="system id = folder name under results/ ('original' = reference)")
    ap.add_argument("--splits", default="test", help="comma list of dev,test. 'test' gives the headline numbers")
    ap.add_argument("--metrics", default=",".join(ALL_METRICS), help=f"comma list of {ALL_METRICS}; opt-in: {OPTIONAL_METRICS}")
    ap.add_argument("--mos-per-speaker", type=int, default=5)
    ap.add_argument("--allow-partial", action="store_true", help="evaluate even if some eval files are missing")
    ap.add_argument("--force", action="store_true", help="ignore the cache of this system")
    ap.add_argument("--eval-set", default=evalsets.HEADLINE, choices=evalsets.EVAL_SETS,
                    help=f"default {evalsets.HEADLINE} (headline → metrics.json); eval_v1 → metrics_eval_v1.json")
    args = ap.parse_args()
    args.metrics = set(args.metrics.split(","))

    is_orig = args.system == "original"
    sysdir = RESULTS / args.system
    if not sysdir.exists():
        sys.exit(f"{sysdir} does not exist")
    ref_cache = Cache(RESULTS / "original" / "eval_cache" / "features.json", force=args.force and is_orig)
    sys_cache = ref_cache if is_orig else Cache(sysdir / "eval_cache" / "features.json", force=args.force)

    mpath = evalsets.metrics_path(sysdir, args.eval_set)
    old = json.loads(mpath.read_text()) if mpath.exists() else {}
    if old and old.get("eval_set") != evalsets.label(args.eval_set):
        # pre-1.1 metrics.json holds eval_v1 numbers: move it to its own file once, never mix two sets
        other = old.get("eval_set", "")[len("khm_"):]
        dst = evalsets.metrics_path(sysdir, other) if other in evalsets.EVAL_SETS else None
        if dst is None or dst == mpath or dst.exists():
            sys.exit(f"{mpath} holds {old.get('eval_set')!r}, not {evalsets.label(args.eval_set)!r}, and cannot be moved "
                     f"({dst} exists or unknown set); resolve by hand")
        dst.write_bytes(mpath.read_bytes())
        mpath.unlink()
        print(f"  moved {mpath.name} ({old.get('eval_set')}) → {dst.name}")
        old = {}
    details = old.get("details", {})
    per_split = {}
    for split in args.splits.split(","):
        print(f"[{args.system}] split={split}")
        per_split[split] = evaluate_split(split, args, sysdir, ref_cache, sys_cache, is_orig)
        prev_semi = details.get(split, {}).get("asv", {}).get("semi")   # written by shared.eval.attacker (B7)
        details[split] = {**details.get(split, {}), **per_split[split]}   # partial reruns keep other metrics
        if "provisional" not in per_split[split]:                          # re-run outputs: flag no longer true
            details[split].pop("provisional", None)
        if prev_semi is not None and "semi" not in details[split].get("asv", {}):
            details[split].setdefault("asv", {})["semi"] = prev_semi

    # demo similarity (website)
    # Demo similarity (website): cosine between the speaker's ORIGINAL enrollment model (3 eval_v1 enrollment
    # utts; all demo speakers are test speakers) and the system's version of the demo clip = what the
    # ignorant attacker sees. For `original` it is the "same person" level; demo_stranger_similarity is
    # the "someone else" level (original demo clip vs. the other same-gender test speakers' enrollment models).
    demo_sim, stranger = old.get("demo_similarity", {}), old.get("demo_stranger_similarity")
    if "demo" in args.metrics:
        demo = pd.read_csv(evalsets.demo_csv(args.eval_set))
        ev = pd.read_csv(evalsets.set_dir(args.eval_set) / "utts.csv")
        ev = ev[ev.speaker.isin(demo.speaker) | ((ev.split == "test") & (ev.role == "enroll"))]
        enr = ev[ev.role == "enroll"]
        e_enr = ref_cache.get_many({f"asv:{u}": REPO / p for u, p in zip(enr.utt_id, enr.path)},
                                   lambda ps: models.ecapa_embed(ps).tolist(), "ECAPA enrollment (original)")
        spk_model = speaker_models({k[4:]: v for k, v in e_enr.items()}, enr)
        ref = {u: REPO / p for u, p in zip(demo.utt_id, demo.path)}
        anon = ref if is_orig else {u: sysdir / "audio" / f"{u}.wav" for u in demo.utt_id}
        have = {u: p for u, p in anon.items() if p.exists()}
        if len(have) < len(anon):
            print(f"  demo: {len(anon) - len(have)} demo files missing in {sysdir / 'audio'}")
        e_sys = (ref_cache if is_orig else sys_cache).get_many(
            {f"asv:{u}": p for u, p in have.items()}, lambda ps: models.ecapa_embed(ps).tolist(), "ECAPA demo")
        spk_of = dict(zip(demo.utt_id, demo.speaker))
        demo_sim = {u: _r(np.dot(spk_model[spk_of[u]], e_sys[f"asv:{u}"]), 3) for u in have}
        if is_orig:
            g_of = dict(zip(ev.speaker, ev.gender))
            stranger = _r(np.mean([np.dot(spk_model[s], e_sys[f"asv:{u}"])
                                   for u in have for s in spk_model
                                   if s != spk_of[u] and g_of[s] == g_of[spk_of[u]]]), 4)

    head = details.get("test", {})
    asv = head.get("asv", {})
    fresh = per_split.get("test", {})

    def hv(key, nd=2, att=None):
        """Headline value: from this run's full-precision number if it computed it, else the stored headline,
        else the (rounded) details. Re-rounding the 4-digit details gave e.g. ρF0 0.6275 → 0.627 instead of 0.628
        on partial reruns (found 2026-10-07; harness 1.1)."""
        f = fresh.get("asv", {}).get(att, {}).get("eer") if att else fresh.get(key)
        if f is not None:
            return _r(f, nd)
        if old.get(key) is not None:
            return old[key]
        return _r(asv.get(att, {}).get("eer") if att else head.get(key), nd)
    metrics = {
        "system_id": args.system, "eval_set": evalsets.label(args.eval_set), "split": "test" if "test" in details else None,
        "date": dt.date.today().isoformat(),
        "n_speakers": head.get("n_speakers"), "n_trials": head.get("n_trials"),
        "eer_ignorant": hv("eer_ignorant", att="ignorant"), "eer_lazy": hv("eer_lazy", att="lazy"),
        "eer_semi": old.get("eer_semi"),
        "eer_ci95": {"eer_ignorant": asv.get("ignorant", {}).get("ci95"), "eer_lazy": asv.get("lazy", {}).get("ci95"),
                     **({"eer_semi": old.get("eer_ci95", {}).get("eer_semi")} if old.get("eer_semi") is not None else {})},
        "cer": hv("cer"), "cer_original": hv("cer_original"),
        **({"cer_alt": hv("cer_alt"), "cer_alt_original": hv("cer_alt_original")}
           if head.get("cer_alt") is not None else {}),
        "utmos": hv("utmos"), "utmos_original": hv("utmos_original"),
        "rho_f0": hv("rho_f0", 3),
        "demo_similarity": demo_sim,
        "demo_similarity_against": "enrollment",
        **({"demo_stranger_similarity": stranger} if is_orig else {}),
        **({"provisional": head["provisional"]} if head.get("provisional") else {}),
        "notes": "Units: EER/CER in %. Headline = test split, same-gender trials, pretrained ECAPA. "
                 + ("eer_semi = ECAPA fine-tuned on this system's anonymized LibriSpeech-100 subset (shared/eval/attacker.py)."
                    if old.get("eer_semi") is not None else "eer_semi pending task B7.") + (" PARTIAL coverage, see details." if
                                                head.get("coverage", "1/1").split("/")[0] != head.get("coverage", "1/1").split("/")[1] else ""),
        "details": _round_tree(details),
        "harness": {"version": HARNESS_VERSION, "asv": models.ASV_MODEL, "asr": models.ASR_MODEL, "asr_alt": models.ALT_ASR_MODEL,
                    "mos": "UTMOSv2 fusion_stage3 fold0", "f0": "pyworld dio+stonemask",
                    "python": platform.python_version(), "machine": platform.machine(),
                    "packages": {p: _ver(p) for p in ("torch", "speechbrain", "qwen-asr", "transformers", "utmosv2", "pyworld")}},
    }
    mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("details", "demo_similarity", "harness")},
                     ensure_ascii=False, indent=2))
    print(f"→ {mpath}")


def _round_tree(x):
    if isinstance(x, dict):
        return {k: _round_tree(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round_tree(v) for v in x]
    if isinstance(x, float):
        return _r(x, 4 if abs(x) < 1.5 else 2)
    return x


if __name__ == "__main__":
    main()
