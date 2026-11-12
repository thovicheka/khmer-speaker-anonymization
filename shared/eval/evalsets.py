"""Which evaluation set a number belongs to, and where it is stored (harness 1.1, LEAD decision 2026-10-07 22:30).

  eval_v2 (HEADLINE)   eval_v1 with the 16 SLR42 speakers relabelled female (AGENT-D, shared/sets/SLR42_GENDER.md):
                       same speakers, utterances and pairs; only gender / same_gender change → results/<id>/metrics.json
  eval_v1 (reference)  the original labels, kept as the thesis appendix                → results/<id>/metrics_eval_v1.json

Both sets have the same utterances, so every per-utterance cache (ECAPA, ASR, UTMOS, F0, semi-informed embeddings)
serves both, and moving between them is re-scoring, not re-running.

Gender-dependent systems chose target voices from the speaker's gender label at anonymization time. Their outputs made
before eval_v2 was frozen used the v1 labels, so on eval_v2 they are marked `provisional` until the owner re-runs
them (LEAD lock slot ⑪). Detection is by file time, on the utterances whose speaker's gender differs between the
two sets (the 16 SLR42 speakers): an output of such an utterance older than the eval_v2 freeze = provisional.
Re-runs use a new system id `<id>_v2` (AGENT-D 22:21; shared/eval/fork_v2.py copies the unchanged outputs and their
cache entries), which counts as gender-dependent through its base id.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from functools import lru_cache
from pathlib import Path

from shared.io import RESULTS, SETS

HEADLINE = "eval_v2"
EVAL_SETS = ("eval_v1", "eval_v2")
DEMO_SET = {"eval_v1": "demo_v1", "eval_v2": "demo_v2"}

# Systems whose anonymize() picks targets / pseudo-voices from the gender label (AGENT-D D1 list + B3 family).
GENDER_DEPENDENT = {
    "a_en_private_knnvc", "a_en_sslsas", "b_en_knnvc_samegender", "b_km_knnvc_kmpool_samegender",
    "b_km_private_knnvc", "b_km_private_knnvc_enpred",
    "b_km_sslsas_kmpool", "b_km_sslsas_multilan_kmpool", "b_en_sslsas",
}


def label(eval_set: str) -> str:
    """The `eval_set` value written into metrics.json (v1 files say khm_eval_v1)."""
    return f"khm_{eval_set}"


def set_dir(eval_set: str) -> Path:
    if eval_set not in EVAL_SETS:
        raise SystemExit(f"unknown eval set {eval_set!r}; known: {EVAL_SETS}")
    d = SETS / eval_set
    if not (d / "utts.csv").exists():
        raise SystemExit(f"{d}/utts.csv missing (is {eval_set} frozen? TASKS §0 rule 10)")
    return d


def demo_csv(eval_set: str) -> Path:
    return SETS / f"{DEMO_SET[eval_set]}.csv"


def metrics_path(sysdir: Path, eval_set: str) -> Path:
    return sysdir / ("metrics.json" if eval_set == HEADLINE else f"metrics_{eval_set}.json")


def freeze_time(eval_set: str) -> float:
    """When the set was frozen. From MANIFEST.json's `date` (written by build_v2.py --freeze on the Mac, Asia/Phnom_Penh
    time, UTC+7) when it exists: git does not keep file times, so the mtime of utts.csv is only the checkout time in a
    fresh clone or worktree (2026-11-12: a new Mac worktree made the 2026-10-19 v2 re-run look older than the freeze).
    Falls back to the mtime of utts.csv (test fixtures, sets without a manifest)."""
    man = set_dir(eval_set) / "MANIFEST.json"
    if man.exists():
        date = json.loads(man.read_text()).get("date")
        if date:
            t = dt.datetime.fromisoformat(date)
            return (t if t.tzinfo else t.replace(tzinfo=dt.timezone(dt.timedelta(hours=7)))).timestamp()
    return (set_dir(eval_set) / "utts.csv").stat().st_mtime


def base_id(system: str) -> str:
    return system[:-3] if system.endswith("_v2") else system


@lru_cache(maxsize=None)
def gender_changed_utts(a: str = "eval_v1", b: str = "eval_v2") -> frozenset:
    """utt_ids (all splits + the paired demo set) whose speaker has a different gender label in set b than in a."""
    def rows(name):
        out = {}
        for f in (set_dir(name) / "utts.csv", demo_csv(name)):
            if f.exists():
                with open(f, encoding="utf-8", newline="") as fh:
                    out.update({r["utt_id"]: r["gender"] for r in csv.DictReader(fh)})
        return out
    ga, gb = rows(a), rows(b)
    return frozenset(u for u in ga if u in gb and ga[u] != gb[u])


def provisional(system: str, eval_set: str, output_paths: list[Path]) -> str | None:
    """A reason string if this system's numbers on `eval_set` rest on outputs made with other gender labels."""
    if eval_set == "eval_v1" or base_id(system) not in GENDER_DEPENDENT:
        return None
    t = freeze_time(eval_set)
    changed = gender_changed_utts("eval_v1", eval_set)
    old = sum(1 for p in output_paths if Path(p).stem in changed and p.exists() and p.stat().st_mtime < t)
    if not old:
        return None
    return (f"{old} eval outputs of relabelled speakers predate the {eval_set} freeze: targets were chosen with the eval_v1 gender labels "
            "(SLR42 = male); re-run on eval_v2 pending (LEAD slot ⑪)")


def all_metrics(system: str) -> dict[str, Path]:
    """{eval_set: metrics file} for the files that exist."""
    d = RESULTS / system
    return {s: metrics_path(d, s) for s in EVAL_SETS if metrics_path(d, s).exists()}
