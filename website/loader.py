"""Read every system's results from disk. This module is the website's only view of the project.

It follows the shared contract in TASKS.md §1:
    <results_dir>/<system_id>/system.json    system card (written by the system's code)
    <results_dir>/<system_id>/metrics.json   numbers (written by shared/eval)
    <results_dir>/<system_id>/audio/<utt_id>.wav
    shared/sets/demo_v1.csv                  the listening clips (utt_id,speaker,gender,dataset,text,path)

Everything is optional. A system with a broken or missing file still shows up, with the problem
listed in `System.problems`, so a failure is visible on the website instead of silently dropped.
A folder that only has outputs (audio/, eval_audio/, run_log.json) is a run that has not finished yet: the
runners write system.json at the end. It is shown as "run not finished", not as a problem.
Folders named like `a_sanity_libri` (a token "sanity") are pipeline checks on other data, not systems
(A11: English LibriSpeech, written by systems/a_common/sanity_libri.py); see `load_sanity`.
No Gradio import here, so this file can be unit-tested and reused by build_space.py.
"""

from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

WEBSITE_DIR = Path(__file__).resolve().parent
# In the repo the app lives in website/ and the data one level up. In the Space build (build_space.py)
# everything sits next to app.py, marked by SPACE_BUILD.json. $KVP_ROOT overrides both.
BUILD_MARKER = "SPACE_BUILD.json"
REPO_DIR = Path(os.environ.get("KVP_ROOT") or
                (WEBSITE_DIR if (WEBSITE_DIR / BUILD_MARKER).exists() else WEBSITE_DIR.parent)).resolve()
REAL_RESULTS = REPO_DIR / "results"
MOCK_RESULTS = WEBSITE_DIR / "mock_results"
REAL_DEMO_SET = REPO_DIR / "shared" / "sets" / "demo_v1.csv"
REFERENCE_ID = "original"
SANITY_DIR = "a_sanity_libri"   # A11 (AGENT-A): English pipeline check, research/05 §6
# A folder with any of these is a system (or a system run in progress); anything else is ignored.
SYSTEM_MARKERS = ("system.json", "metrics.json", "audio", "eval_audio", "run_log.json")

# (key in metrics.json, column label, direction: +1 = higher is better, -1 = lower is better)
# EER and CER are assumed to be in percent (VoicePrivacy convention); see TASKS.md §6 request.
METRICS = [
    ("eer_lazy", "EER lazy-informed (%)", +1),
    ("eer_ignorant", "EER ignorant (%)", +1),
    ("eer_semi", "EER semi-informed (%)", +1),
    ("cer", "CER (%)", -1),
    ("utmos", "UTMOS", +1),
    ("rho_f0", "ρF0", +1),
]
TRACK_ORDER = {"REF": 0, "A": 1, "B": 2, "?": 3}
TRACK_LABEL = {
    "REF": "Reference (no anonymization)",
    "A": "Track A: existing systems, used as released",
    "B": "Track B: adapted for Khmer",
    "?": "Other / unknown track",
}


def _num(x):
    """Return x as a finite float, or None for missing / null / NaN / non-numeric values."""
    if isinstance(x, bool) or x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read_json(path: Path, problems: list[str]) -> dict:
    if not path.exists():
        problems.append(f"missing {path.name}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        problems.append(f"cannot read {path.name}: {e}")
        return {}
    if not isinstance(data, dict):
        problems.append(f"{path.name} is not a JSON object")
        return {}
    return data


@dataclass
class System:
    id: str
    dir: Path
    card: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return str(self.card.get("name") or self.id)

    @property
    def track(self) -> str:
        if self.id == REFERENCE_ID:
            return "REF"
        t = str(self.card.get("track") or "").strip().upper()
        if t in ("A", "B"):
            return t
        prefix = self.id.split("_", 1)[0].upper()
        return prefix if prefix in ("A", "B") else "?"

    @property
    def pending(self) -> str:
        """Why there are no numbers yet, if that is normal: "run" (outputs only: the run has not written its
        system.json yet), "evaluation" (card but no metrics.json yet), or "" (done, failed, or a real problem)."""
        if self.problems == ["missing system.json", "missing metrics.json"]:
            return "run"
        if self.problems == ["missing metrics.json"] and self.card.get("status") != "failed":
            return "evaluation"
        return ""

    @property
    def status(self) -> str:
        return str(self.card.get("status") or ("in progress" if self.pending == "run" else "unknown"))

    @property
    def is_mock(self) -> bool:
        return bool(self.card.get("mock"))

    @property
    def is_live(self) -> bool:
        return self.card.get("live_demo") is True and bool(self.card.get("entrypoint"))

    def metric(self, key: str):
        return _num(self.metrics.get(key))

    def ci(self, key: str):
        """95% CI for a metric as (lo, hi), or None."""
        ci = (self.metrics.get("eer_ci95") or {}).get(key)
        if isinstance(ci, (list, tuple)) and len(ci) == 2:
            lo, hi = _num(ci[0]), _num(ci[1])
            if lo is not None and hi is not None:
                return lo, hi
        return None

    def similarity(self, utt_id: str):
        """ECAPA cosine for one demo clip (see metrics.json `demo_similarity`), or None."""
        sims = self.metrics.get("demo_similarity")
        return _num(sims.get(utt_id)) if isinstance(sims, dict) else None

    def mean_similarity(self):
        sims = self.metrics.get("demo_similarity")
        vals = [v for v in map(_num, sims.values()) if v is not None] if isinstance(sims, dict) else []
        return sum(vals) / len(vals) if vals else None

    def audio(self, utt_id: str):
        """Path to this system's output for a clip, or None if it doesn't exist."""
        for ext in (".wav", ".flac", ".mp3"):
            p = self.dir / "audio" / f"{utt_id}{ext}"
            if p.is_file():
                return p
        return None


def is_sanity_dir(name: str) -> bool:
    """`a_sanity_libri` and similar: pipeline checks on non-Khmer data, never a system on the leaderboard."""
    return "sanity" in name.lower().split("_")


def _ci_pair(x):
    if isinstance(x, (list, tuple)) and len(x) == 2 and None not in (_num(x[0]), _num(x[1])):
        return _num(x[0]), _num(x[1])
    return None


def load_sanity(results_dir: Path):
    """A11 English sanity check (results/a_sanity_libri/summary.json, written by systems/a_common/sanity_libri.py).

    None when nothing has been scored yet. Otherwise {"rows": [...], "error": str | None}; each row has the system
    id, eer_ignorant, eer_lazy, wer, wer_original (None if missing) and `ci` from <id>/sanity_metrics.json.
    The summary grows one system at a time, so partial summaries are normal.
    """
    d = Path(results_dir) / SANITY_DIR
    if not (d / "summary.json").is_file():
        return None
    problems: list[str] = []
    summ = _read_json(d / "summary.json", problems)
    rows = []
    for sid, vals in summ.items():
        if not isinstance(vals, dict):
            problems.append(f"summary.json: entry '{sid}' is not an object")
            continue
        ci = (_read_json(d / sid / "sanity_metrics.json", []) if (d / sid / "sanity_metrics.json").is_file()
              else {}).get("eer_ci95") or {}
        rows.append({"id": str(sid), **{k: _num(vals.get(k)) for k in ("eer_ignorant", "eer_lazy", "wer", "wer_original")},
                     "ci": {k: _ci_pair(ci.get(k)) for k in ("eer_ignorant", "eer_lazy")} if isinstance(ci, dict) else {}})
    rows.sort(key=lambda r: r["id"] != REFERENCE_ID)   # original first, then in the order they were scored
    return {"rows": rows, "error": "; ".join(problems) or None}


def load_systems(results_dir: Path) -> list[System]:
    """Every subfolder with a SYSTEM_MARKERS entry is a system, except hidden/_ and sanity-check folders.
    Sorted: reference, Track A, Track B, other."""
    results_dir = Path(results_dir)
    systems = []
    if not results_dir.is_dir():
        return systems
    for d in sorted(results_dir.iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_")) or is_sanity_dir(d.name):
            continue
        if not any((d / f).exists() for f in SYSTEM_MARKERS):
            continue  # empty or unrelated folder, nothing to show (a broken file still counts: show the problem)
        problems: list[str] = []
        card = _read_json(d / "system.json", problems)
        metrics = _read_json(d / "metrics.json", problems)
        if card.get("id") and card["id"] != d.name:
            problems.append(f"system.json id '{card['id']}' differs from folder name '{d.name}'")
        systems.append(System(id=d.name, dir=d, card=card, metrics=metrics, problems=problems))
    # unfinished runs (no card, so no name yet) go to the end of their track
    systems.sort(key=lambda s: (TRACK_ORDER[s.track], s.pending == "run", s.name.lower()))
    return systems


def load_demo_set(csv_path: Path) -> list[dict]:
    """Rows of demo_v1.csv as dicts. Missing file → []. Rows without utt_id are skipped."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return []
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        return [
            {k: (v or "").strip() for k, v in row.items() if k}
            for row in csv.DictReader(f)
            if (row.get("utt_id") or "").strip()
        ]


def clips_from_audio(systems: list[System]) -> list[dict]:
    """Fallback clip list when no demo_v1.csv exists: every utt_id that has audio somewhere."""
    seen = {}
    for s in systems:
        audio_dir = s.dir / "audio"
        if audio_dir.is_dir():
            for p in sorted(audio_dir.iterdir()):
                if p.suffix in (".wav", ".flac", ".mp3"):
                    seen.setdefault(p.stem, {"utt_id": p.stem})
    return list(seen.values())


@dataclass
class Data:
    results_dir: Path
    systems: list[System]
    clips: list[dict]
    source: str  # "results", "mock" or "custom"
    sanity: dict | None = None  # A11 English pipeline check (load_sanity), shown apart from the leaderboard

    @property
    def is_mock(self) -> bool:
        return self.source == "mock" or any(s.is_mock for s in self.systems)

    @property
    def reference(self):
        return next((s for s in self.systems if s.id == REFERENCE_ID), None)

    def by_id(self, system_id: str):
        return next((s for s in self.systems if s.id == system_id), None)

    def clip(self, utt_id: str) -> dict:
        return next((c for c in self.clips if c["utt_id"] == utt_id), {"utt_id": utt_id})

    def original_audio(self, utt_id: str):
        """Original clip: results/original/audio/ if present, else the `path` column of demo_v1.csv."""
        if self.reference and (p := self.reference.audio(utt_id)):
            return p
        raw = self.clip(utt_id).get("path")
        if raw:
            p = Path(raw) if Path(raw).is_absolute() else REPO_DIR / raw
            if p.is_file():
                return p
        return None

    def n_outputs(self, utt_id: str) -> int:
        """How many (non-reference) systems have audio for this clip."""
        return sum(1 for s in self.systems if s.id != REFERENCE_ID and s.audio(utt_id))

    def audio_roots(self) -> list[str]:
        """Folders Gradio must be allowed to serve files from."""
        roots = {str(self.results_dir)}
        for c in self.clips:
            if p := self.original_audio(c["utt_id"]):
                roots.add(str(p.parent))
        return sorted(roots)


def load(results_dir: str | Path | None = None, demo_csv: str | Path | None = None) -> Data:
    """Pick the data source and load it.

    Order: explicit argument → $RESULTS_DIR → repo results/ (if it holds any system) → website/mock_results/.
    The demo clip list comes from $DEMO_CSV; else shared/sets/demo_v1.csv for the real results/;
    else <results_dir>/demo_v1.csv (mock, Space build) then shared/sets/; else whatever audio exists.
    """
    results_dir = results_dir or os.environ.get("RESULTS_DIR")
    if results_dir:
        rdir = Path(results_dir).resolve()
        source = "mock" if rdir == MOCK_RESULTS.resolve() else "custom"
    elif load_systems(REAL_RESULTS):
        rdir, source = REAL_RESULTS, "results"
    else:
        rdir, source = MOCK_RESULTS, "mock"
    systems = load_systems(rdir)

    demo_csv = demo_csv or os.environ.get("DEMO_CSV")
    if demo_csv:
        candidates = [Path(demo_csv)]
    elif source == "results":
        candidates = [REAL_DEMO_SET]
    else:  # mock / custom / Space build: the folder's own copy describes the audio it holds
        candidates = [rdir / "demo_v1.csv", REAL_DEMO_SET]
    clips = next((rows for rows in map(load_demo_set, candidates) if rows), None)
    if clips is None:
        clips = clips_from_audio(systems)
    return Data(results_dir=rdir, systems=systems, clips=clips, source=source, sanity=load_sanity(rdir))
