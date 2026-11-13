"""Step 2 of the automated dataset: QC scores (scraping/auto_qc.py) -> scraped_auto_v1 (tiers, splits, card).

Quality first: speakers and channels are judged before clips, and a speaker that fails is dropped whole, however
many hours it has. No target number of speakers.

  1. Speaker gate (on the stage-1 sample of up to 150 clips per speaker, all judges):
       human verdict "rejected" in the scraping DB         -> out (the team leader's ear wins)
       Khmer: median P(Khmer) >= LID_MED and share of clips with P(Khmer) < 0.5 <= LID_BAD
       one consistent voice: second voice model (WavLM x-vector, mean-centred cosine to the speaker centre):
           median >= PUR_MED and share below PUR_LOW <= PUR_BAD
       background music: median P(music) > MUS_DROP -> out; > MUS_BED -> clips capped at Tier B ("music bed")
       sound quality: median DNSMOS overall >= DNS_MED
       gender: median F0 consistent with the label (male <= 165 Hz < female); a clear mismatch -> out
       same person under two IDs: ECAPA (scraping DB) >= DUP_ECAPA AND second model >= DUP_WAVLM -> the smaller one is out
  2. Clip tiers (every clip of a kept speaker; stage-2 fast checks + the pipeline's ECAPA match + stage-1 judges
     where the clip was in the sample):
       Tier A "clean"  : strict thresholds (TIER_A); Tier B "usable": lenient (TIER_B); else reject + reasons
  3. Splits by speaker (train/dev/test ~ 80/10/10 per gender); speakers that share a channel stay in one split.
  4. Output (never touches scraped_v1 or the copy in source/):
       clips/<speaker>/<clip>.wav  hard links into source/ (same bytes, no extra disk; the originals are a separate copy)
       manifest.csv (one row per kept clip), speakers.csv (decision + reasons + metrics), rejects.csv,
       DATASET_CARD.md, calibration against the human verdicts, SHA256SUMS

Run: ~/.venvs/ksa-qc/bin/python -m scraping.build_auto_dataset   [--dry-run: tables only, no clips folder]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import statistics as st
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("KSA_AUTO_OUT", "/srv/storage/ksa-data/scraped_auto_v1"))
SRC = ROOT / "source"
DB = Path(os.environ.get("KSA_SCRAPED_DB", "/srv/storage/ksa-data/scraped_v1/scraped.sqlite"))   # read-only

# ---- speaker gate
LID_MED, LID_BAD = 0.90, 0.10
# second voice model scores are MEAN-CENTRED cosines (raw WavLM x-vector cosines sit at 0.86-0.98 for any two
# speakers; centring on the mean of all sampled clips spreads them: other speakers' clip pairs median -0.09, p90 0.35)
PUR_MED, PUR_LOW, PUR_BAD = 0.65, 0.30, 0.08
MUS_DROP, MUS_BED = 0.50, 0.20     # median P(music): above DROP -> speaker out; above BED -> its clips at most Tier B
DNS_MED = 2.40
F0_SPLIT, F0_MARGIN = 165.0, 25.0
# same person under two IDs only when BOTH voice models agree (2026-11-13: one model alone at 0.80 flagged 180 pairs
# among 100 speakers; ECAPA alone reached 0.76 for a man and a woman). ECAPA centres come from the scraping DB.
DUP_ECAPA, DUP_WAVLM = 0.78, 0.90
HUB_ECAPA, HUB_N = 0.72, 3          # similar to >= HUB_N other speakers: noted for a listen, not dropped
# ---- clip tiers: (min, max) per score; None = no bound
TIER_A = {"sim": (0.70, None), "clip_frac": (None, 0.001), "rms_dbfs": (-35, -12), "snr_p90_p10": (20, None),
          "voiced_frac": (0.35, None), "khmer_frac": (0.95, None), "chars_per_s": (5, 22), "max_repeat": (None, 3),
          "n_chars": (3, None), "f0_ratio": (0.67, 1.5),
          "lid_km": (0.80, None), "p_music": (None, 0.20), "dnsmos_ovrl": (2.6, None), "sv2_cos": (0.45, None)}
TIER_B = {"sim": (0.60, None), "clip_frac": (None, 0.01), "rms_dbfs": (-45, -6), "snr_p90_p10": (12, None),
          "voiced_frac": (0.20, None), "khmer_frac": (0.80, None), "chars_per_s": (3, 28), "max_repeat": (None, 5),
          "n_chars": (2, None), "f0_ratio": (0.5, 2.0),
          "lid_km": (0.50, None), "p_music": (None, 0.50), "dnsmos_ovrl": (2.2, None), "sv2_cos": (0.30, None)}
SPLIT_SHARE = {"test": 0.10, "dev": 0.10}


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(rec: dict, rules: dict) -> list[str]:
    bad = []
    for k, (lo, hi) in rules.items():
        v = rec.get(k)
        if v is None:            # judge not run on this clip (not in the stage-1 sample): no evidence either way
            continue
        if lo is not None and v < lo:
            bad.append(f"{k}<{lo}")
        if hi is not None and v > hi:
            bad.append(f"{k}>{hi}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    clips = read_csv(SRC / "clips.csv")
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for r in clips:
        by_spk[r["speaker_id"]].append(r)
    spk_meta = {r["speaker_id"]: r for r in read_csv(SRC / "speakers.csv")}
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    human = {s: (v, by, note) for s, v, by, note in
             con.execute("select speaker_id, verified, verified_by, review_note from speakers where verified is not null")}

    # ---------------- stage-1 sample scores + centres of the second voice model
    sample, centre, embs = {}, {}, {}
    for s in by_spk:
        p = ROOT / "qc" / f"{s}.csv"
        if p.exists():
            embs[s] = (read_csv(p), np.load(ROOT / "qc" / f"{s}.npy"))
    mu = np.concatenate([e for _, e in embs.values()]).mean(axis=0) if embs else 0.0
    for s, (rows, emb) in embs.items():
        emb = emb - mu
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
        c = emb.mean(axis=0)
        c /= np.linalg.norm(c) + 1e-9
        cos = emb @ c
        for r, v in zip(rows, cos):
            r["sv2_cos"] = float(v)
        sample[s], centre[s] = {r["clip_id"]: r for r in rows}, c

    # ---------------- speaker gate
    spk_rows, keep = [], set()
    for s in sorted(by_spk):
        g = spk_meta.get(s, {}).get("gender", by_spk[s][0]["gender"])
        hrs = sum(fnum(r["duration_s"]) or 0 for r in by_spk[s]) / 3600
        m = {"speaker_id": s, "gender": g, "hours_in": round(hrs, 3), "clips_in": len(by_spk[s]),
             "channels": ";".join(sorted({r["channel"] for r in by_spk[s]}))}
        reasons = []
        hv = human.get(s)
        m["human"] = {1: "confirmed", 0: "rejected"}.get(hv[0], "") if hv else ""
        if hv and hv[0] == 0:
            reasons.append("human_rejected")
        sm = sample.get(s)
        if not sm:
            reasons.append("no_stage1_scores")
        else:
            vals = lambda k: [x for x in (fnum(r.get(k)) for r in sm.values()) if x is not None]
            lid, pur, mus, dns, f0 = vals("lid_km"), vals("sv2_cos"), vals("p_music"), vals("dnsmos_ovrl"), vals("f0_median")
            f0 = [x for x in f0 if x > 0]
            m.update({"n_sample": len(sm), "lid_med": round(st.median(lid), 3), "lid_bad": round(np.mean(np.array(lid) < 0.5), 3),
                      "pur_med": round(st.median(pur), 3), "pur_bad": round(np.mean(np.array(pur) < PUR_LOW), 3),
                      "mus_med": round(st.median(mus), 3), "mus_bad": round(np.mean(np.array(mus) > 0.5), 3),
                      "dns_med": round(st.median(dns), 3), "f0_med": round(st.median(f0), 1) if f0 else 0.0,
                      "lid_top": Counter(r["lid_top"] for r in sm.values()).most_common(1)[0][0]})
            if m["lid_med"] < LID_MED or m["lid_bad"] > LID_BAD:
                reasons.append("not_khmer_enough")
            if m["pur_med"] < PUR_MED or m["pur_bad"] > PUR_BAD:
                reasons.append("mixed_voices")
            if m["mus_med"] > MUS_DROP:
                reasons.append("music_heavy")
            m["music_bed"] = m["mus_med"] > MUS_BED
            if m["dns_med"] < DNS_MED:
                reasons.append("poor_sound")
            if f0 and ((g == "m" and m["f0_med"] > F0_SPLIT + F0_MARGIN) or (g == "f" and m["f0_med"] < F0_SPLIT - F0_MARGIN)):
                reasons.append("gender_mismatch")
        m["reasons"] = reasons
        spk_rows.append(m)
    # same person under two IDs: both voice models must agree (ECAPA centres from the scraping DB, read-only)
    ecapa = {}
    for sid, blob in con.execute("SELECT speaker_id, centroid FROM speakers WHERE centroid IS NOT NULL"):
        v = np.frombuffer(blob, dtype=np.float32)
        if len(v) == 192:
            ecapa[sid] = v / (np.linalg.norm(v) + 1e-9)
    near = Counter()
    ids = [m["speaker_id"] for m in spk_rows if m["speaker_id"] in ecapa]
    for i, x in enumerate(ids):
        for y in ids[i + 1:]:
            if float(ecapa[x] @ ecapa[y]) >= HUB_ECAPA:
                near[x] += 1; near[y] += 1
    for m in spk_rows:
        m["similar_to_many"] = near[m["speaker_id"]] >= HUB_N
    ok = [m for m in spk_rows if not m["reasons"]]
    dups = []
    for i, x in enumerate(ok):
        for y in ok[i + 1:]:
            a_, b_ = x["speaker_id"], y["speaker_id"]
            if a_ not in ecapa or b_ not in ecapa or a_ not in centre or b_ not in centre:
                continue
            ce, c = float(ecapa[a_] @ ecapa[b_]), float(centre[a_] @ centre[b_])
            if ce >= DUP_ECAPA and c >= DUP_WAVLM:
                small = x if x["hours_in"] < y["hours_in"] else y
                big = y if small is x else x
                small["reasons"].append(f"duplicate_of_{big['speaker_id']}")
                dups.append((a_, b_, round(ce, 3), round(c, 3)))
    for m in spk_rows:
        m["decision"] = "keep" if not m["reasons"] else "drop"
        if m["decision"] == "keep":
            keep.add(m["speaker_id"])

    # ---------------- clip tiers
    spk_music_bed = {m["speaker_id"]: m.get("music_bed", False) for m in spk_rows}
    manifest, rejects = [], []
    for s in sorted(keep):
        fp = ROOT / "qc_fast" / f"{s}.csv"
        fast = {r["clip_id"]: r for r in read_csv(fp)} if fp.exists() else {}
        f0s = [fnum(r["f0_median"]) for r in fast.values() if (fnum(r["f0_median"]) or 0) > 0]
        f0_spk = st.median(f0s) if f0s else None
        for r in by_spk[s]:
            q = fast.get(r["clip_id"], {})
            smp = sample.get(s, {}).get(r["clip_id"], {})
            rec = {k: fnum(q.get(k)) for k in ("clip_frac", "rms_dbfs", "snr_p90_p10", "voiced_frac", "khmer_frac",
                                               "chars_per_s", "max_repeat", "n_chars", "f0_median")}
            rec["sim"] = fnum(r.get("sim"))
            rec["f0_ratio"] = (rec["f0_median"] / f0_spk) if rec.get("f0_median") and f0_spk else None
            for k in ("lid_km", "p_music", "dnsmos_ovrl"):
                rec[k] = fnum(smp.get(k))
            rec["sv2_cos"] = smp.get("sv2_cos")
            if not q:
                bad_b, bad_a = ["no_fast_scores"], ["no_fast_scores"]
            else:
                bad_b, bad_a = check(rec, TIER_B), check(rec, TIER_A)
            if spk_music_bed.get(s):
                bad_a = bad_a + ["speaker_music_bed"]
            tier = "A" if not bad_a else ("B" if not bad_b else "reject")
            row = {"clip_id": r["clip_id"], "speaker_id": s, "gender": r["gender"], "duration_s": r["duration_s"],
                   "transcript_asr": r["transcript_asr"], "asr_model": r["asr_model"], "channel": r["channel"],
                   "video_id": r["video_id"], "source_url_at": r["source_url_at"], "license": r["license"],
                   "tier": tier, "fails_tier_a": ";".join(bad_a), "fails_tier_b": ";".join(bad_b),
                   "sim_ecapa": rec["sim"], "snr_p90_p10": rec["snr_p90_p10"], "f0_median": rec["f0_median"],
                   "in_qc_sample": bool(smp), "src": r["path"]}
            (manifest if tier != "reject" else rejects).append(row)

    # ---------------- splits by speaker (channel groups stay together), per gender
    parent = {s: s for s in keep}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    by_chan = defaultdict(set)
    for r in manifest:
        by_chan[r["channel"]].add(r["speaker_id"])
    for group in by_chan.values():
        g = sorted(group)
        for x in g[1:]:
            parent[find(x)] = find(g[0])
    groups = defaultdict(list)
    for s in keep:
        groups[find(s)].append(s)
    hours = Counter()
    for r in manifest:
        hours[r["speaker_id"]] += float(r["duration_s"]) / 3600
    split_of = {}
    for gender in ("f", "m"):
        gs = [sorted(v) for v in groups.values() if spk_meta.get(v[0], {}).get("gender", "") == gender]
        gs.sort(key=lambda v: hashlib.sha256(("auto_v1" + v[0]).encode()).hexdigest())
        total = sum(hours[s] for v in gs for s in v)
        acc = {"test": 0.0, "dev": 0.0}
        for v in gs:
            h = sum(hours[s] for s in v)
            sp = next((k for k in ("test", "dev") if acc[k] + h <= SPLIT_SHARE[k] * total * 1.25 and acc[k] < SPLIT_SHARE[k] * total), "train")
            if sp != "train":
                acc[sp] += h
            for s in v:
                split_of[s] = sp
    for r in manifest:
        r["split"] = split_of[r["speaker_id"]]
        r["path"] = f"clips/{r['speaker_id']}/{r['clip_id']}.wav"
    for m in spk_rows:
        m["split"] = split_of.get(m["speaker_id"], "")
        hs = Counter()
        for r in manifest:
            if r["speaker_id"] == m["speaker_id"]:
                hs[r["tier"]] += float(r["duration_s"]) / 3600
        m["hours_A"], m["hours_B"] = round(hs["A"], 3), round(hs["B"], 3)

    # ---------------- write
    out_m = ["clip_id", "speaker_id", "gender", "split", "tier", "path", "duration_s", "transcript_asr", "asr_model",
             "channel", "video_id", "source_url_at", "license", "sim_ecapa", "snr_p90_p10", "f0_median", "in_qc_sample",
             "fails_tier_a"]
    with open(ROOT / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_m, extrasaction="ignore")
        w.writeheader(); w.writerows(manifest)
    with open(ROOT / "rejects.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "speaker_id", "duration_s", "transcript_asr", "fails_tier_b", "src"], extrasaction="ignore")
        w.writeheader(); w.writerows(rejects)
    sp_fields = ["speaker_id", "gender", "decision", "reasons", "human", "split", "hours_in", "clips_in", "hours_A",
                 "hours_B", "music_bed", "similar_to_many", "n_sample", "lid_med", "lid_bad", "lid_top", "pur_med", "pur_bad", "mus_med", "mus_bad",
                 "dns_med", "f0_med", "channels"]
    with open(ROOT / "speakers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sp_fields, extrasaction="ignore")
        w.writeheader()
        for m in spk_rows:
            w.writerow({**m, "reasons": ";".join(m["reasons"])})

    # calibration against the human verdicts
    auto_only = []
    for m in spk_rows:     # the automatic decision without the human-rejected rule, for an honest agreement number
        r = [x for x in m["reasons"] if x != "human_rejected"]
        auto_only.append((m["speaker_id"], m["human"], "keep" if not r else "drop", ";".join(r)))
    hum = [x for x in auto_only if x[1]]
    tp = sum(1 for _, h, d, _ in hum if h == "rejected" and d == "drop")
    tn = sum(1 for _, h, d, _ in hum if h == "confirmed" and d == "keep")

    n_link = n_removed = 0
    if not a.dry_run:
        wanted = {ROOT / r["path"] for r in manifest}
        for old in (ROOT / "clips").rglob("*.wav") if (ROOT / "clips").exists() else []:
            if old not in wanted:          # a hard link from an earlier build; the copy in source/ keeps the audio
                old.unlink()
                n_removed += 1
        for r in manifest:
            dst = ROOT / r["path"]
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(SRC / r["src"], dst)
            n_link += 1

    tot = lambda rows, k=None: sum(float(r["duration_s"]) for r in rows if k is None or r["tier"] == k) / 3600
    by_split = defaultdict(lambda: Counter())
    for r in manifest:
        by_split[r["split"]][(r["gender"], r["tier"])] += float(r["duration_s"]) / 3600
    kept_spk = [m for m in spk_rows if m["decision"] == "keep"]
    drop_reasons = Counter(x.split("_of_")[0] for m in spk_rows for x in m["reasons"])
    summary = {
        "built": time.strftime("%Y-%m-%d %H:%M"), "source": str(SRC), "speakers_in": len(spk_rows),
        "speakers_kept": len(kept_spk), "kept_f": sum(1 for m in kept_spk if m["gender"] == "f"),
        "kept_m": sum(1 for m in kept_spk if m["gender"] == "m"), "speaker_drop_reasons": dict(drop_reasons),
        "duplicates": dups, "clips_kept": len(manifest), "clips_rejected_in_kept_speakers": len(rejects),
        "hours_A": round(tot(manifest, "A"), 2), "hours_B": round(tot(manifest, "B"), 2),
        "hours_rejected": round(sum(float(r["duration_s"]) for r in rejects) / 3600, 2),
        "split_hours": {sp: {f"{g}_{t}": round(v, 2) for (g, t), v in c.items()} for sp, c in by_split.items()},
        "human_check": {"n": len(hum), "rejected_caught": tp, "rejected_total": sum(1 for x in hum if x[1] == "rejected"),
                        "confirmed_kept": tn, "confirmed_total": sum(1 for x in hum if x[1] == "confirmed"),
                        "rows": hum},
        "thresholds": {"speaker": {"LID_MED": LID_MED, "LID_BAD": LID_BAD, "PUR_MED": PUR_MED, "PUR_LOW": PUR_LOW,
                                   "PUR_BAD": PUR_BAD, "MUS_DROP": MUS_DROP, "MUS_BED": MUS_BED, "DNS_MED": DNS_MED,
                                   "F0_SPLIT": F0_SPLIT, "F0_MARGIN": F0_MARGIN, "DUP_ECAPA": DUP_ECAPA,
                                   "DUP_WAVLM": DUP_WAVLM, "HUB_ECAPA": HUB_ECAPA, "HUB_N": HUB_N},
                       "tier_a": TIER_A, "tier_b": TIER_B},
        "hard_links_made": n_link, "stale_links_removed": n_removed, "seconds": round(time.time() - t0, 1)}
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("thresholds",)}, indent=1, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
