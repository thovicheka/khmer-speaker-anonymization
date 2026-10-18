"""Leakage audit across every speaker set in use (TASKS D2). Results go into shared/sets/LEAKAGE_AUDIT.md.

    .venvs/eval/bin/python -m shared.data_prep.leakage_audit        # ~2 min CPU (ECAPA on 17 × 12 DDD clips), no lock

Checks (each prints PASS / NOTE / FLAG):
  A. Khmer speaker roles: eval dev/test, demo_v1, roles.csv, the DDD pool used by B1/B3/B4/B6, B4 Khmer pseudo pool.
  B. English speaker sets (LibriSpeech/LibriTTS share speaker IDs): attacker_train_v1 vs. every English target pool
     or reference set, each speaker mapped to its LibriSpeech subset via SPEAKERS.TXT.
  C. Same person under two IDs across Khmer corpora (DDD pool vs. eval; SLR42 vs. iAny): ECAPA speaker means of the
     original audio, compared with split-half same-speaker similarity.
  D. Exact-duplicate audio (int16 PCM hash) among eval, demo and DDD pool clips.
  E. Text: enrollment vs. trial sentences of the same speaker, demo clips vs. the same speaker's eval clips,
     dev vs. test sentences, and eval sentences found in DDD transcripts (needs data/d_agent/ddd_transcripts.parquet
     from shared.data_prep.ddd_transcripts; Qwen3-ASR-Khmer, the CER model, was trained on DDD).
Writes data/d_agent/leakage_audit.json (full detail). Reads everything, writes nothing under shared/sets.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SETS = REPO / "shared" / "sets"
DATA = REPO / "data"
OUT = DATA / "d_agent" / "leakage_audit.json"
REPORT: dict = {}


def rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def say(status: str, msg: str) -> None:
    print(f"[{status}] {msg}")
    REPORT.setdefault("lines", []).append(f"[{status}] {msg}")


def norm_km(t: str) -> str:
    """Compare Khmer text without spaces, zero-width characters and punctuation (SLR42 is word-segmented)."""
    return re.sub(r"[\s​‌‍។៕៖.,!?\"'()«»:;-]", "", t)


# ------------------------------------------------------------------ A. Khmer roles
def khmer_roles(utts, demo, roles) -> dict:
    sets = {
        "eval_dev": {u["speaker"] for u in utts if u["split"] == "dev"},
        "eval_test": {u["speaker"] for u in utts if u["split"] == "test"},
        "demo_v1": {d["speaker"] for d in demo},
        "ddd_pool_audio (B1/B3/B6)": {p.name for p in (DATA / "b_agent" / "ddd_pool").iterdir() if p.is_dir()},
        "knnvc_pool_ddd (B1 features)": {p.stem for p in (DATA / "b_agent" / "knnvc_pool_ddd").glob("*.pt")},
    }
    pk = DATA / "b_agent" / "sslsas" / "pseudo_km.json"
    if pk.exists():
        sets["sslsas pseudo_km pool (B4)"] = set(json.load(open(pk))["meta"]["pool_genders"])
    tr = DATA / "b_agent" / "private_knnvc_km" / "train_report.json"
    if tr.exists():
        sets["B3 predictor held-out speakers"] = set(json.load(open(tr))["test_speakers"])
    by_role = defaultdict(set)
    for r in roles:
        by_role[r["role"]].add(r["speaker"].removeprefix("ddd-"))
    # roles.csv vs. what the sets actually contain
    ok = sets["eval_dev"] == by_role["eval_dev"] and sets["eval_test"] == by_role["eval_test"]
    say("PASS" if ok else "FLAG", f"eval_v1 speakers = roles.csv eval_dev/eval_test ({len(sets['eval_dev'])}/{len(sets['eval_test'])})")
    say("PASS" if sets["demo_v1"] <= sets["eval_test"] else "FLAG",
        f"demo_v1 speakers ({len(sets['demo_v1'])}) are all eval test speakers (by design)")
    eval_all = sets["eval_dev"] | sets["eval_test"]
    say("PASS" if not sets["eval_dev"] & sets["eval_test"] else "FLAG", "eval dev ∩ test = ∅")
    held = by_role["held_pending_advisor"] | by_role["unused"]
    used = eval_all | sets["demo_v1"]
    say("PASS" if not held & used else "FLAG",
        f"held/unused iAny speakers ({len(held)}: minors, unknown age/gender, too few clips) appear in no eval/demo set")
    km_pool_ids = {r["speaker"] for r in roles if r["role"] == "target_pool_km"}
    for name in [k for k in sets if k.startswith(("ddd", "knnvc", "sslsas", "B3"))]:
        s = sets[name]
        inside = {x for x in s if f"ddd-{x}" in km_pool_ids or x in km_pool_ids}
        say("PASS" if inside == s and not s & eval_all else "FLAG",
            f"{name}: {len(s)} speakers, all role target_pool_km, none in eval")
    n_pool_roles = len(km_pool_ids)
    say("NOTE", f"roles.csv lists {n_pool_roles} DDD speakers as target_pool_km (metadata); {len(sets['ddd_pool_audio (B1/B3/B6)'])} "
                "are in the pool audio. B3 predictors and B6 vocoder train on these same pool voices (by design, "
                "never on eval speakers)")
    return {k: sorted(v) for k, v in sets.items()}


# ------------------------------------------------------------------ B. English sets
def english_sets() -> dict:
    spk_txt = DATA / "a_agent" / "LibriSpeech" / "SPEAKERS.TXT"
    subset, gender = {}, {}
    for line in open(spk_txt, encoding="utf-8", errors="replace"):
        if line.startswith(";"):
            continue
        p = [x.strip() for x in line.split("|")]
        if len(p) >= 3:
            subset[p[0]], gender[p[0]] = p[2], p[1]
    sets = {"attacker_train_v1 (E1)": {r["speaker"].removeprefix("libri-") for r in rows(SETS / "attacker_train_v1.csv")}}
    sets["A2/A7/A8 kNN-VC pool + refs (targets.py: test-clean)"] = {p.stem for p in (DATA / "a_agent" / "knnvc_pool_testclean").glob("*.pt")}
    sets["A6 Seed-VC refs"] = {p.stem for p in (DATA / "a_agent" / "seedvc_refs").glob("*.wav")}
    sets["A4 private kNN-VC targets (LibriTTS)"] = {"7585", "6967", "6077", "517"}  # systems/a_en_private_knnvc TARGETS
    sets["A13 SALT pool (librispeech-pack)"] = {re.match(r"librispeech-(\d+)-", p.name).group(1)
                                                for p in (DATA / "a_agent" / "SALT" / "assets").glob("librispeech-*.pack")}
    pa = DATA / "a_agent" / "sslsas_pool" / "pseudo_libritts500.json"
    if pa.exists():
        chosen = set()
        for v in json.load(open(pa))["speakers"].values():
            chosen |= {str(c) for c in v.get("chosen", [])}
        sets["A3 SSL-SAS pseudo-voice sources (LibriTTS-500, chosen)"] = chosen
    pe = DATA / "b_agent" / "sslsas" / "pseudo_en.json"
    if pe.exists():
        sets["B4 b_en_sslsas pool"] = set(json.load(open(pe))["meta"]["pool_genders"])
    sl = DATA / "a_agent" / "sanity_libri" / "utts.csv"
    if sl.exists():
        sets["A11 sanity set (eval speakers)"] = {r["speaker"].removeprefix("libri_") for r in rows(sl)}
    out = {}
    for k, s in sets.items():
        subs = Counter(subset.get(x, "?") for x in s)
        out[k] = {"n": len(s), "subsets": dict(subs)}
        say("NOTE", f"{k}: {len(s)} speakers, LibriSpeech subsets {dict(subs)}")
    att = sets["attacker_train_v1 (E1)"]
    for k, s in sets.items():
        if k.startswith("attacker"):
            continue
        ov = sorted(att & s, key=int)
        out[k]["overlap_attacker"] = ov
        say("FLAG" if ov else "PASS", f"attacker_train_v1 ∩ {k} = {len(ov)}" + (f" ({' '.join(ov)})" if ov else ""))
    a11 = sets.get("A11 sanity set (eval speakers)", set())
    for k, s in sets.items():
        if a11 and not k.startswith("A11"):
            ov = a11 & s
            if ov:
                say("FLAG", f"A11 sanity eval speakers ∩ {k} = {len(ov)}")
    # gender labels of A4 targets vs. SPEAKERS.TXT
    a4 = {"7585": "F", "6967": "F", "6077": "M", "517": "M"}
    diff = {k: (v, gender.get(k)) for k, v in a4.items() if gender.get(k) != v}
    say("FLAG" if diff else "PASS", "A4 target genders (upstream README) vs. LibriSpeech SPEAKERS.TXT: "
        + (", ".join(f"{k} README {a} / SPEAKERS.TXT {b}" for k, (a, b) in diff.items()) if diff else "agree"))
    out["a4_gender_mismatch"] = diff
    return out


# ------------------------------------------------------------------ C. same person, two IDs
def same_person(utts) -> dict:
    from shared.eval.models import ecapa_embed
    cache = json.load(open(REPO / "results" / "original" / "eval_cache" / "features.json"))
    emb = defaultdict(list)
    for u in utts:
        emb[u["speaker"]].append(np.asarray(cache[f"asv:{u['utt_id']}"]["v"]))
    for d in sorted(p for p in (DATA / "b_agent" / "ddd_pool").iterdir() if p.is_dir()):
        clips = sorted(d.glob("*.wav"))[:12]
        emb[f"ddd-{d.name}"] = list(ecapa_embed([str(c) for c in clips]))

    def unit(v):
        m = np.mean(v, 0)
        return m / np.linalg.norm(m)
    half_same = [float(unit(v[0::2]) @ unit(v[1::2])) for v in emb.values()]
    floor = min(half_same)
    corpus = lambda s: s.split("-")[0]
    pairs = []
    for a, b in combinations(sorted(emb), 2):
        if corpus(a) != corpus(b):
            pairs.append((float(unit(emb[a]) @ unit(emb[b])), a, b))
    pairs.sort(reverse=True)
    say("PASS" if pairs[0][0] < floor else "FLAG",
        f"cross-corpus same-person check: lowest split-half same-speaker cosine {floor:.3f} "
        f"(median {np.median(half_same):.3f}); highest cross-corpus pair {pairs[0][0]:.3f} ({pairs[0][1]} / {pairs[0][2]})")
    return {"split_half_min": floor, "split_half_median": float(np.median(half_same)),
            "top_cross_corpus": [(round(c, 3), a, b) for c, a, b in pairs[:10]]}


# ------------------------------------------------------------------ D. duplicate audio
def duplicates(utts, demo) -> dict:
    import soundfile as sf
    paths = {u["utt_id"]: u["path"] for u in utts}
    paths |= {d["utt_id"]: d["path"] for d in demo}
    for p in sorted((DATA / "b_agent" / "ddd_pool").glob("*/*.wav")):
        paths[f"ddd:{p.parent.name}/{p.name}"] = str(p.relative_to(REPO))
    h = defaultdict(list)
    for k, p in paths.items():
        x, _ = sf.read(REPO / p, dtype="int16")
        h[hashlib.sha1(x.tobytes()).hexdigest()].append(k)
    dup = [v for v in h.values() if len(v) > 1]
    say("PASS" if not dup else "FLAG", f"exact-duplicate audio among {len(paths)} eval/demo/DDD-pool clips: {len(dup)} groups")
    return {"n_clips": len(paths), "duplicate_groups": dup}


# ------------------------------------------------------------------ E. text
def text_checks(utts, demo) -> dict:
    out = {}
    by_spk = defaultdict(lambda: {"enroll": set(), "trial": set()})
    for u in utts:
        by_spk[u["speaker"]][u["role"]].add(norm_km(u["text"]))
    bad = {s: len(v["enroll"] & v["trial"]) for s, v in by_spk.items() if v["enroll"] & v["trial"]}
    say("PASS" if not bad else "FLAG", f"enrollment ∩ trial sentences within a speaker: {len(bad)} speakers" + (f" {bad}" if bad else ""))
    out["enroll_trial_same_speaker"] = bad
    # demo clip texts vs. the same speaker's eval texts (demo_similarity is computed against enrollment)
    dm = []
    for d in demo:
        t = norm_km(d["text"])
        sp = by_spk[d["speaker"]]
        if t in sp["enroll"] or t in sp["trial"]:
            dm.append((d["utt_id"], "enroll" if t in sp["enroll"] else "trial"))
    say("NOTE" if dm else "PASS", f"demo_v1 clips whose sentence the same speaker also reads in eval_v1: {len(dm)}/{len(demo)}"
        + (f" ({Counter(r for _, r in dm)})" if dm else ""))
    out["demo_text_in_eval"] = dm
    # cross-speaker text sharing per dataset (design: iAny is text-controlled)
    for ds in ("iany", "slr42"):
        txt_spk = defaultdict(set)
        for u in utts:
            if u["dataset"] == ds:
                txt_spk[norm_km(u["text"])].add(u["speaker"])
        shared = sum(len(v) > 1 for v in txt_spk.values())
        say("NOTE", f"{ds}: {len(txt_spk)} distinct eval sentences, {shared} read by > 1 speaker")
        out[f"{ds}_sentences"] = {"distinct": len(txt_spk), "multi_speaker": shared}
    # trials whose sentence is one the claimed (enrollment) speaker read for enrollment: only possible for nontarget
    # trials (enroll ∩ trial = ∅ within a speaker), and shared content can raise a nontarget score.
    utt_text = {u["utt_id"]: norm_km(u["text"]) for u in utts}
    for sp in ("test", "dev"):
        cnt = Counter()
        for r in rows(SETS / "eval_v1" / f"trials_{sp}.csv"):
            if r["same_gender"] != "True":
                continue
            m = utt_text[r["trial_utt"]] in by_spk[r["enroll_speaker"]]["enroll"]
            cnt[(r["label"], m)] += 1
        nt = cnt[("nontarget", True)] + cnt[("nontarget", False)]
        say("NOTE", f"{sp} same-gender trials whose sentence the claimed speaker read for enrollment: target "
                    f"{cnt[('target', True)]}, nontarget {cnt[('nontarget', True)]}/{nt} ({100 * cnt[('nontarget', True)] / nt:.1f} %)")
        out[f"text_matched_trials_{sp}"] = {f"{k[0]}_{'match' if k[1] else 'nomatch'}": v for k, v in cnt.items()}
    dev = {norm_km(u["text"]) for u in utts if u["split"] == "dev"}
    test = {norm_km(u["text"]) for u in utts if u["split"] == "test"}
    say("NOTE", f"dev ∩ test sentences: {len(dev & test)} of {len(test)} test sentences (speakers are disjoint; "
                "tuning on dev sees test sentences, so B5-style tuning must not use text)")
    out["dev_test_shared_sentences"] = len(dev & test)
    # eval sentences in DDD (the CER model's training data)
    ddd = DATA / "d_agent" / "ddd_transcripts.parquet"
    if ddd.exists():
        import pyarrow.parquet as pq
        t = pq.read_table(ddd, columns=["transcript", "speaker_id"]).to_pydict()
        ddd_txt = defaultdict(set)
        for tx, sp in zip(t["transcript"], t["speaker_id"]):
            ddd_txt[norm_km(tx or "")].add(sp)
        cer_utts = [u for u in utts if u["role"] == "trial"]
        hit = [u for u in cer_utts if norm_km(u["text"]) in ddd_txt]
        # substring hits catch an eval sentence embedded in a longer DDD sentence (n-gram index on 12-char shingles)
        sh = defaultdict(set)
        keys = list(ddd_txt)
        for i, k in enumerate(keys):
            for j in range(0, max(1, len(k) - 11), 6):
                sh[k[j:j + 12]].add(i)
        sub = []
        for u in cer_utts:
            e = norm_km(u["text"])
            if e in ddd_txt or len(e) < 12:
                continue
            cand = set.intersection(*[sh.get(e[j:j + 12], set()) for j in range(0, len(e) - 11, 6)][:3]) if len(e) >= 12 else set()
            if any(e in keys[i] for i in cand):
                sub.append(u)
        by_ds = Counter(u["dataset"] for u in hit)
        say("FLAG" if hit else "PASS", f"CER utterances whose exact sentence occurs in DDD ({len(t['transcript'])} transcripts): "
            f"{len(hit)}/{len(cer_utts)} {dict(by_ds)}; inside a longer DDD sentence: {len(sub)}")
        out["cer_utts_in_ddd"] = {"exact": [u["utt_id"] for u in hit], "substring": [u["utt_id"] for u in sub],
                                  "n_ddd_transcripts": len(t["transcript"])}
    else:
        say("NOTE", "DDD transcripts not downloaded yet (run shared.data_prep.ddd_transcripts); text-vs-DDD check skipped")
    return out


def main() -> int:
    utts = rows(SETS / "eval_v1" / "utts.csv")
    demo = rows(SETS / "demo_v1.csv")
    roles = rows(SETS / "roles.csv")
    print("== A. Khmer speaker roles"); REPORT["khmer_sets"] = khmer_roles(utts, demo, roles)
    print("== B. English speaker sets"); REPORT["english_sets"] = english_sets()
    print("== C. Same person under two IDs"); REPORT["same_person"] = same_person(utts)
    print("== D. Duplicate audio"); REPORT["duplicates"] = duplicates(utts, demo)
    print("== E. Text"); REPORT["text"] = text_checks(utts, demo)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(REPORT, open(OUT, "w"), ensure_ascii=False, indent=1, default=str)
    print(f"→ {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
