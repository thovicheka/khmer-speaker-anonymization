"""W7: human listening test (MOS), shown as a tab in lab mode only. Library + CLI, no Gradio import.

Protocol, adapted from the VoicePrivacy 2022 evaluation plan §5.3 (https://arxiv.org/abs/2203.12468):
  * Part 1, quality: one clip at a time (original or anonymized trial utterance), rated for
    naturalness and intelligibility. No transcript is shown.
  * Part 2, speaker similarity: pairs. A = an ORIGINAL enrollment utterance, B = an original or anonymized
    trial utterance. "Is B the same person as A?"
    - system pairs: B = a system's output for a trial utterance of A's speaker (lower = better hidden)
    - anchors: original same speaker (expected high), original different speaker of the same gender (expected low)
    - attention checks: A and B are the same file (must be rated >= 4), and a cross-gender original pair (<= 2)
  Deviations from VPC (state them in the thesis): 1-5 scales instead of 1-10 (user decision 2026-10-03),
  anonymized pairs are same-source only (VPC also has different-speaker anonymized pairs), Khmer raters and
  Khmer speech, attention checks added.

Balance: Latin-square rotation. In Part 1, raters r = gC .. gC+C-1 (C conditions) share one set of k*C utterances,
and slot j is heard in condition conds[(j + r) % C], so each rater hears every condition k times, never the same
utterance twice, and every utterance of the group in every condition once. Part 2 rotates the systems the same way.
No sentence is repeated within a rater's Part 1 (iAny speakers read shared prompts).

Files (website/listening_data/):
  plans/<plan_id>.json   frozen plan: conditions, parameters, every rater's item list (repo-relative paths)
  answers/sessions.csv   one row per session start / finish (gitignored)  [$LISTENING_DATA moves the whole folder]
  answers/responses.csv  one row per answered item, written as soon as it is answered (gitignored)
  stim/<rater_id>/       per-session loudness-normalized copies under random names (gitignored, deleted at the end)
No personal data: rater ID = random hex, only consent (always yes) and headphones yes/no are stored.

    .venvs/website/bin/python website/listening.py plan          # freeze a plan from the current results/
    .venvs/website/bin/python website/listening.py status        # sessions so far
    .venvs/website/bin/python website/listening.py summary [--json out.json]
"""

from __future__ import annotations

import csv
import fcntl
import json
import math
import os
import random
import secrets
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import loader

DATA_DIR = Path(os.environ.get("LISTENING_DATA") or loader.WEBSITE_DIR / "listening_data")   # tests / dry runs override
SCALE = (1, 2, 3, 4, 5)
STIM_MAX_AGE_S = 6 * 3600
PROTOCOL_URL = "https://arxiv.org/abs/2203.12468"

SESSION_FIELDS = ["time_utc", "event", "plan_id", "rater_id", "rater_index", "consent", "headphones", "n_items"]
RESPONSE_FIELDS = ["time_utc", "plan_id", "rater_id", "rater_index", "position", "item_id", "block", "kind",
                   "condition", "utt_a", "utt_b", "naturalness", "intelligibility", "similarity",
                   "plays_a", "plays_b", "seconds"]
# Part 2 kinds. "system" = an anonymization system; the rest use original audio only.
PAIR_KINDS = ("system", "anchor_same", "anchor_diff", "check_identical", "check_cross_gender")
CHECKS = {"check_identical": lambda s: s >= 4, "check_cross_gender": lambda s: s <= 2}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ plan

def _system_output(sdir: Path, utt_id: str):
    """Where shared/eval looks for a system's eval output: eval_audio/ first, then audio/."""
    for sub in ("eval_audio", "audio"):
        p = sdir / sub / f"{utt_id}.wav"
        if p.is_file():
            return p
    return None


def _ordered_pool(pool: list[dict], rng: random.Random) -> list[dict]:
    """Round-robin over speakers, genders interleaved, so any window of the list is mixed."""
    by_spk = defaultdict(list)
    for u in pool:
        by_spk[u["speaker"]].append(u)
    for utts in by_spk.values():
        rng.shuffle(utts)
    by_gender = defaultdict(list)
    for spk in sorted(by_spk):
        by_gender[by_spk[spk][0]["gender"]].append(spk)
    for spks in by_gender.values():
        rng.shuffle(spks)
    # interleave genders in proportion to their size
    keyed = [((i + 0.5) / len(spks), g, spk) for g, spks in by_gender.items() for i, spk in enumerate(spks)]
    speakers = [spk for *_, spk in sorted(keyed)]
    out, depth = [], 0
    while len(out) < len(pool):
        for spk in speakers:
            if depth < len(by_spk[spk]):
                out.append(by_spk[spk][depth])
        depth += 1
    return out


def _sentence(u: dict) -> str:
    return u.get("sentence_id") or u["utt_id"]   # SLR42 has no sentence ids: every utterance is its own sentence


def _take(ordered: list[dict], cursor: int, n: int, distinct_sentences: bool) -> tuple[list[dict], int]:
    """n utterances starting at cursor (cyclic), skipping repeated sentences if asked. Returns (utts, new cursor)."""
    picked, seen, i = [], set(), 0
    while len(picked) < n:
        if i >= len(ordered):
            raise ValueError(f"pool too small: need {n} utterances with distinct sentences, found {len(picked)}")
        u = ordered[(cursor + i) % len(ordered)]
        i += 1
        if distinct_sentences and _sentence(u) in seen:
            continue
        seen.add(_sentence(u))
        picked.append(u)
    return picked, (cursor + i) % len(ordered)


def build_plan(root: Path = loader.REPO_DIR, systems: list[str] | None = None, k: int = 4, m: int = 3,
               n_anchor: int = 3, n_raters: int = 40, min_dur: float = 2.0, max_dur: float = 7.0,
               split: str = "test", seed: int = 2026) -> dict:
    """Freeze conditions + every rater's items. Conditions = original + every finished system that has
    metrics.json and an eval output for every pool utterance (or exactly `systems`, which must qualify)."""
    root = Path(root)
    with open(root / "shared" / "sets" / "eval_v1" / "utts.csv", encoding="utf-8", newline="") as f:
        utts = list(csv.DictReader(f))
    pool = [u for u in utts if u["split"] == split and u["role"] == "trial"
            and min_dur <= float(u["duration"]) <= max_dur]
    enroll = defaultdict(list)
    for u in utts:
        if u["split"] == split and u["role"] == "enroll":
            enroll[u["speaker"]].append(u)
    pool = [u for u in pool if enroll[u["speaker"]]]
    if not pool:
        raise ValueError("no trial utterances in the pool")

    found = {s.id: s for s in loader.load_systems(root / "results") if s.id != loader.REFERENCE_ID}
    excluded, conds = {}, []
    for sid in sorted(found):
        s = found[sid]
        if systems is not None and sid not in systems:
            continue
        why = ("mock data" if s.is_mock else "status failed" if s.status == "failed" else
               "no metrics.json" if not s.metrics else None)
        if why is None:
            missing = sum(1 for u in pool if _system_output(s.dir, u["utt_id"]) is None)
            why = f"no eval output for {missing}/{len(pool)} pool utterances" if missing else None
        if why:
            excluded[sid] = why
        else:
            conds.append(sid)
    if systems is not None:
        unknown = [s for s in systems if s not in found]
        if unknown or excluded:
            raise ValueError(f"cannot use: {dict(excluded, **{u: 'no results folder' for u in unknown})}")
    if not conds:
        raise ValueError("no system qualifies for the listening test")
    conditions = [loader.REFERENCE_ID] + conds

    def src(cond: str, u: dict) -> str:
        p = (root / u["path"]) if cond == loader.REFERENCE_ID else _system_output(found[cond].dir, u["utt_id"])
        return str(Path(p).resolve().relative_to(root.resolve()))

    def clip(cond, u):
        return {"utt": u["utt_id"], "speaker": u["speaker"], "gender": u["gender"], "src": src(cond, u),
                "dur": float(u["duration"])}

    rng = random.Random(seed)
    ordered = _ordered_pool(pool, rng)
    C, S = len(conditions), len(conds)
    nq, nps = k * C, m * S
    if nq > len({_sentence(u) for u in pool}):
        raise ValueError(f"k*C = {nq} distinct sentences needed, the pool has fewer")

    # Part 1 + Part 2 utterance sets per Latin-square group (cursors walk through the pool, so groups differ)
    q_groups, p_groups = [], []
    qc, pc = 0, len(ordered) // 2
    for _ in range(math.ceil(n_raters / C)):
        g, qc = _take(ordered, qc, nq, distinct_sentences=True)
        q_groups.append(g)
    for _ in range(math.ceil(n_raters / S)):
        g, pc = _take(ordered, pc, nps, distinct_sentences=False)
        grng = random.Random(f"{seed}-pairs-{len(p_groups)}")
        p_groups.append([(u, grng.choice(enroll[u["speaker"]])) for u in g])   # same A for every system

    by_gender = defaultdict(list)
    for u in pool:
        by_gender[u["gender"]].append(u)
    raters = []
    for r in range(n_raters):
        rr = random.Random(f"{seed}-rater-{r}")
        quality = [{"block": "quality", "kind": "quality", "condition": conditions[(j + r) % C],
                    "a": clip(conditions[(j + r) % C], u)}
                   for j, u in enumerate(q_groups[r // C])]
        pairs = [{"block": "pair", "kind": "system", "condition": conds[(j + r) % S],
                  "a": clip(loader.REFERENCE_ID, e), "b": clip(conds[(j + r) % S], u)}
                 for j, (u, e) in enumerate(p_groups[r // S])]

        def other_speaker(spk, same_gender):
            g = enroll[spk][0]["gender"]
            return rr.choice(sorted(s for s in enroll if s != spk and (enroll[s][0]["gender"] == g) == same_gender))

        def orig_pair(kind):
            b = rr.choice(pool)
            if kind == "anchor_same":
                a = rr.choice(enroll[b["speaker"]])
            elif kind == "check_identical":
                a = b = rr.choice(enroll[b["speaker"]])
            else:   # anchor_diff: same gender, check_cross_gender: other gender
                a = rr.choice(enroll[other_speaker(b["speaker"], same_gender=kind == "anchor_diff")])
            return {"block": "pair", "kind": kind, "condition": loader.REFERENCE_ID,
                    "a": clip(loader.REFERENCE_ID, a), "b": clip(loader.REFERENCE_ID, b)}

        pairs += [orig_pair("anchor_same") for _ in range(n_anchor)]
        pairs += [orig_pair("anchor_diff") for _ in range(n_anchor)]
        pairs += [orig_pair("check_identical") for _ in range(2)]
        if len(by_gender) > 1:
            pairs.append(orig_pair("check_cross_gender"))
        rr.shuffle(quality)
        rr.shuffle(pairs)
        items = quality + pairs
        for i, it in enumerate(items):
            it["id"] = f"r{r:02d}-{i:02d}-{it['kind']}"
        raters.append(items)

    est = estimate_minutes(raters[0])
    created = datetime.now(timezone.utc)
    return {
        "plan_id": f"w7_{created:%Y%m%d_%H%M%S}",
        "created_utc": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": f"VoicePrivacy 2022 eval plan §5.3 ({PROTOCOL_URL}), adapted: 1-5 scales, same-source "
                    "anonymized pairs only, original same/different-speaker anchors, attention checks",
        "params": {"k_per_condition": k, "m_pairs_per_system": m, "n_anchor": n_anchor, "n_raters": n_raters,
                   "min_dur": min_dur, "max_dur": max_dur, "split": split, "seed": seed},
        "conditions": conditions,
        "excluded": excluded,
        "pool_size": len(pool),
        "items_per_rater": len(raters[0]),
        "estimate_minutes": round(est, 1),
        "latin_square_every": {"quality": C, "pairs": S},   # raters per complete rotation
        "raters": raters,
    }


def estimate_minutes(items: list[dict]) -> float:
    """Rough guess: each clip played ~1.3x + 8 s to answer (quality) / 6 s (pair), + 2 min intro."""
    secs = sum(1.3 * it["a"]["dur"] + (8 if it["block"] == "quality" else 6 + 1.3 * it["b"]["dur"]) for it in items)
    return secs / 60 + 2


def plans_dir(data_dir: Path | None = None) -> Path:
    return Path(data_dir or DATA_DIR) / "plans"


def save_plan(plan: dict, data_dir: Path | None = None) -> Path:
    p = plans_dir(data_dir) / f"{plan['plan_id']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    return p


def load_plan(plan_id: str | None = None, data_dir: Path | None = None) -> dict | None:
    """The plan named by `plan_id` / $LISTENING_PLAN, else the newest plan, else None."""
    data_dir = Path(data_dir or DATA_DIR)
    plan_id = plan_id or os.environ.get("LISTENING_PLAN")
    d = plans_dir(data_dir)
    if plan_id:
        p = Path(plan_id) if plan_id.endswith(".json") else d / f"{plan_id}.json"
    else:
        found = sorted(d.glob("w7_*.json")) if d.is_dir() else []
        if not found:
            return None
        p = found[-1]
    return json.loads(p.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ append-only CSV storage

def _append(path: Path, fields: list[str], row) -> dict:
    """Append one row under an exclusive lock (safe across threads and processes). `row` is a dict, or a
    function existing_rows -> dict, called under the same lock (used to hand out rater indices)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", newline="", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            existing = f.read()
            if callable(row):
                row = row(list(csv.DictReader(existing.splitlines())))
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
            if not existing:
                w.writeheader()
            w.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return row


def _read(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        try:
            return list(csv.DictReader(f))
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# ------------------------------------------------------------------ sessions

def _shared_io():
    import live
    sio = live._shared_io()   # AGENT-B's shared/io.py: the loudness rule every eval clip went through
    if sio is None:
        raise RuntimeError("shared/io.py not found: the listening test runs only in the repo (lab mode)")
    return sio


def cleanup_stimuli(data_dir: Path | None = None, max_age_s: float = STIM_MAX_AGE_S):
    data_dir = Path(data_dir or DATA_DIR)
    stim = data_dir / "stim"
    if stim.is_dir():
        for d in stim.iterdir():
            if d.is_dir() and time.time() - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)


def start_session(plan: dict, headphones: bool, root: Path = loader.REPO_DIR, data_dir: Path | None = None) -> dict:
    """Assign the next rater index (under the sessions.csv lock), record the start, and prepare this rater's
    stimuli: loudness-normalized copies under random names, so neither the file name nor the level gives
    the system away. Returns the session dict used by the UI."""
    data_dir, root = Path(data_dir or DATA_DIR), Path(root)
    cleanup_stimuli(data_dir)
    rater_id = secrets.token_hex(6)
    n_raters = len(plan["raters"])

    def start_row(existing):   # index = number of earlier starts of this plan, read under the lock
        r = sum(1 for e in existing if e["event"] == "start" and e["plan_id"] == plan["plan_id"])
        return {"time_utc": _now(), "event": "start", "plan_id": plan["plan_id"], "rater_id": rater_id,
                "rater_index": r, "consent": "yes", "headphones": "yes" if headphones else "no",
                "n_items": len(plan["raters"][r % n_raters])}

    r = int(_append(data_dir / "answers" / "sessions.csv", SESSION_FIELDS, start_row)["rater_index"])
    items = plan["raters"][r % n_raters]
    sio = _shared_io()
    stim = data_dir / "stim" / rater_id
    stim.mkdir(parents=True, exist_ok=True)
    prepared = []
    for it in items:
        it = json.loads(json.dumps(it))
        for side in ("a", "b"):
            if side in it:
                out = stim / f"{secrets.token_hex(8)}.wav"
                sio.save_audio(out, sio.load_audio(root / it[side]["src"], normalize=True))
                it[side]["file"] = str(out)
        prepared.append(it)
    return {"plan_id": plan["plan_id"], "rater_id": rater_id, "rater_index": r, "items": prepared, "pos": 0,
            "plays": {"a": 0, "b": 0}, "t0": time.time(), "stim": str(stim)}


def record_answer(session: dict, ratings: dict, data_dir: Path | None = None) -> bool:
    """Write the answer for the current item and advance. Returns True when the session is finished."""
    data_dir = Path(data_dir or DATA_DIR)
    it = session["items"][session["pos"]]
    row = {"time_utc": _now(), "plan_id": session["plan_id"], "rater_id": session["rater_id"],
           "rater_index": session["rater_index"], "position": session["pos"], "item_id": it["id"],
           "block": it["block"], "kind": it["kind"], "condition": it["condition"], "utt_a": it["a"]["utt"],
           "utt_b": it["b"]["utt"] if "b" in it else "",
           "naturalness": ratings.get("naturalness", ""), "intelligibility": ratings.get("intelligibility", ""),
           "similarity": ratings.get("similarity", ""), "plays_a": session["plays"]["a"],
           "plays_b": session["plays"]["b"] if "b" in it else "", "seconds": round(time.time() - session["t0"], 1)}
    _append(data_dir / "answers" / "responses.csv", RESPONSE_FIELDS, row)
    session["pos"] += 1
    session["plays"] = {"a": 0, "b": 0}
    session["t0"] = time.time()
    if session["pos"] >= len(session["items"]):
        finish_session(session, data_dir)
        return True
    return False


def finish_session(session: dict, data_dir: Path | None = None):
    data_dir = Path(data_dir or DATA_DIR)
    _append(data_dir / "answers" / "sessions.csv", SESSION_FIELDS,
            {"time_utc": _now(), "event": "finish", "plan_id": session["plan_id"], "rater_id": session["rater_id"],
             "rater_index": session["rater_index"], "consent": "yes", "headphones": "", "n_items": session["pos"]})
    shutil.rmtree(session["stim"], ignore_errors=True)


# ------------------------------------------------------------------ analysis

def _ci_t(vals: list[float]):
    n = len(vals)
    if n < 2:
        return None
    from scipy import stats
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return [mean - h, mean + h]


def _ci_boot(by_rater: dict[str, list[float]], n_boot: int, seed: int):
    """95% CI of the mean, resampling raters (clusters) with replacement."""
    raters = list(by_rater)
    if len(raters) < 2:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        vals = [v for r in (rng.choice(raters) for _ in raters) for v in by_rater[r]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return [means[int(0.025 * n_boot)], means[min(int(0.975 * n_boot), n_boot - 1)]]


def _stats(rows: list[dict], key: str, n_boot: int, seed: int, same_share: bool = False) -> dict:
    by_rater = defaultdict(list)
    for r in rows:
        by_rater[r["rater_id"]].append(float(r[key]))
    vals = [v for vs in by_rater.values() for v in vs]
    out = {"n": len(vals), "n_raters": len(by_rater), "mean": sum(vals) / len(vals),
           "ci95_t": _ci_t(vals), "ci95_rater_boot": _ci_boot(by_rater, n_boot, seed)}
    if same_share:
        out["share_same_4_5"] = sum(v >= 4 for v in vals) / len(vals)
    return out


def summarize(plan_id: str | None = None, data_dir: Path | None = None, n_boot: int = 2000, seed: int = 0):
    """Per-condition results for one plan (default: the newest). None if there are no responses."""
    data_dir = Path(data_dir or DATA_DIR)
    plan = load_plan(plan_id, data_dir)
    if plan is None:
        return None
    rows = [r for r in _read(data_dir / "answers" / "responses.csv") if r["plan_id"] == plan["plan_id"]]
    if not rows:
        return None
    last = {}
    for r in rows:   # a double submit keeps the later answer
        last[(r["rater_id"], r["position"])] = r
    rows = list(last.values())

    n_checks = sum(1 for it in plan["raters"][0] if it["kind"] in CHECKS)
    status = {}
    for rid in sorted({r["rater_id"] for r in rows}):
        checks = [r for r in rows if r["rater_id"] == rid and r["kind"] in CHECKS]
        if any(not CHECKS[c["kind"]](float(c["similarity"])) for c in checks):
            status[rid] = "failed_check"
        elif len(checks) < n_checks:
            status[rid] = "incomplete_checks"
        else:
            status[rid] = "passed"
    sessions = [s for s in _read(data_dir / "answers" / "sessions.csv") if s["plan_id"] == plan["plan_id"]]
    kept = [r for r in rows if status[r["rater_id"]] == "passed"]
    res = {"plan_id": plan["plan_id"], "protocol": plan["protocol"], "scale": "1-5",
           "raters": {"started": sum(s["event"] == "start" for s in sessions),
                      "finished": sum(s["event"] == "finish" for s in sessions),
                      "with_answers": len(status),
                      "used": sum(v == "passed" for v in status.values()),
                      "excluded_failed_check": sum(v == "failed_check" for v in status.values()),
                      "excluded_incomplete_checks": sum(v == "incomplete_checks" for v in status.values())},
           "rule": "raters are used only if they answered every attention check and passed it "
                   "(identical pair >= 4, cross-gender pair <= 2); a double answer keeps the later one",
           "quality": {}, "similarity": {}}
    for cond in plan["conditions"]:
        q = [r for r in kept if r["block"] == "quality" and r["condition"] == cond]
        if q:
            res["quality"][cond] = {k: _stats(q, k, n_boot, seed) for k in ("naturalness", "intelligibility")}
        p = [r for r in kept if r["kind"] == "system" and r["condition"] == cond]
        if p:
            res["similarity"][cond] = _stats(p, "similarity", n_boot, seed, same_share=True)
    for kind in ("anchor_same", "anchor_diff"):
        p = [r for r in kept if r["kind"] == kind]
        if p:
            res["similarity"][f"original ({kind.removeprefix('anchor_')} speaker)"] = \
                _stats(p, "similarity", n_boot, seed, same_share=True)
    return res


def summary_markdown(res: dict) -> str:
    def f(s):
        ci = s["ci95_rater_boot"] or s["ci95_t"]
        return f"{s['mean']:.2f}" + (f" [{ci[0]:.2f}–{ci[1]:.2f}]" if ci else "") + f" (n={s['n']}, {s['n_raters']} raters)"
    rt = res["raters"]
    lines = [f"Plan `{res['plan_id']}`: {rt['started']} sessions started, {rt['finished']} finished, "
             f"{rt['with_answers']} raters with answers, **{rt['used']} used**, excluded: "
             f"{rt['excluded_failed_check']} failed an attention check, "
             f"{rt['excluded_incomplete_checks']} did not reach all checks.", "",
             "Scale 1–5. Mean [95% CI, rater bootstrap].", "",
             "| Condition | Naturalness | Intelligibility | Same-speaker rating (B vs. original A) | Rated 4–5 \"same\" |",
             "|---|---|---|---|---|"]
    conds = list(dict.fromkeys(list(res["quality"]) + list(res["similarity"])))
    for c in conds:
        q, s = res["quality"].get(c, {}), res["similarity"].get(c)
        lines.append(f"| {c} | {f(q['naturalness']) if q else '—'} | {f(q['intelligibility']) if q else '—'} | "
                     f"{f(s) if s else '—'} | {format(s['share_same_4_5'], '.0%') if s else '—'} |")
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI

def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="W7 listening test: plan / status / summary")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="freeze a new plan from results/")
    p.add_argument("--systems", help="comma-separated system ids (default: every qualifying system)")
    p.add_argument("--k", type=int, default=4, help="Part 1 clips per condition per rater")
    p.add_argument("--m", type=int, default=3, help="Part 2 pairs per system per rater")
    p.add_argument("--anchors", type=int, default=3, help="original same / different speaker pairs (each)")
    p.add_argument("--raters", type=int, default=40, help="item lists to pre-compute (later raters wrap around)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dry-run", action="store_true", help="print, don't save")
    s = sub.add_parser("summary", help="results per condition")
    s.add_argument("--plan")
    s.add_argument("--json", help="also write the full summary to this file")
    t = sub.add_parser("status", help="sessions so far")
    t.add_argument("--plan")
    a = ap.parse_args(argv)

    if a.cmd == "plan":
        plan = build_plan(systems=a.systems.split(",") if a.systems else None, k=a.k, m=a.m,
                          n_anchor=a.anchors, n_raters=a.raters, seed=a.seed)
        print(f"conditions ({len(plan['conditions'])}): {', '.join(plan['conditions'])}")
        for sid, why in plan["excluded"].items():
            print(f"  left out {sid}: {why}")
        kinds = defaultdict(int)
        for it in plan["raters"][0]:
            kinds[it["kind"]] += 1
        print(f"items per rater: {plan['items_per_rater']} ({dict(kinds)}), rough time ~{plan['estimate_minutes']:.0f} min")
        ls = plan["latin_square_every"]
        print(f"pool: {plan['pool_size']} test trial utterances; Latin square complete every {ls['quality']} raters "
              f"(Part 1) / {ls['pairs']} raters (Part 2)")
        if not a.dry_run:
            print(f"saved {save_plan(plan)} (the Listening test tab uses the newest plan, or $LISTENING_PLAN)")
    elif a.cmd == "status":
        plan = load_plan(a.plan)
        if plan is None:
            print("no plan yet: run `listening.py plan`")
            return
        ss = [r for r in _read(DATA_DIR / "answers" / "sessions.csv") if r["plan_id"] == plan["plan_id"]]
        resp = [r for r in _read(DATA_DIR / "answers" / "responses.csv") if r["plan_id"] == plan["plan_id"]]
        print(f"plan {plan['plan_id']}: {sum(r['event'] == 'start' for r in ss)} started, "
              f"{sum(r['event'] == 'finish' for r in ss)} finished, {len(resp)} answers")
    else:
        res = summarize(a.plan)
        if res is None:
            print("No responses yet (or no plan). Nothing written.")
            return
        print(summary_markdown(res))
        if a.json:
            Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"\nwritten {a.json}")


if __name__ == "__main__":
    main()
