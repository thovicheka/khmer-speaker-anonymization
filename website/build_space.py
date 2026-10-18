"""W6: collect the website + results into a self-contained Hugging Face Space folder.

    .venvs/website/bin/python website/build_space.py            # → website/build/space/
    .venvs/website/bin/python website/build_space.py --check    # + start the built app headless and smoke-test it

What goes in (and nothing else):
  app.py, loader.py, live.py, about.md, requirements.txt, README.md (Space card), LICENSES.md, SPACE_BUILD.json
  results/<id>/system.json + metrics.json             (no run logs, caches or eval audio)
  results/<id>/audio/<utt_id>.wav  ONLY for utt_ids in shared/sets/demo_v1.csv   (not the ~850 eval files)
  results/a_sanity_libri/summary.json + */sanity_metrics.json   (A11 English check: numbers only, no audio)
  shared/sets/demo_v1.csv (path column blanked)
  Left out: runs that have not finished (outputs but no system.json yet: no name or license to show).
  code of systems with "live_demo": true: their entrypoint folder + systems/a_common + shared/io.py

Safety checks (the build stops on failure):
  - every demo clip's dataset must be in app.DATASETS (licensed for redistribution, TASKS.md §4 privacy note);
    the team's own recordings can never end up on the site by accident
  - no mock or synthetic system may be included
  - every live system must import and anonymize a test signal inside the built folder

Deploying is NOT done here. See website/DEPLOY.md: the user creates the Space and approves the upload.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WEBSITE = Path(__file__).resolve().parent
REPO = WEBSITE.parent
OUT = WEBSITE / "build" / "space"
APP_FILES = ["app.py", "loader.py", "live.py", "about.md"]
LIVE_SUPPORT = ["systems/a_common/__init__.py", "systems/a_common/runner.py", "shared/__init__.py", "shared/io.py"]
SPACE_TITLE = "Khmer Speaker Anonymization"

sys.path.insert(0, str(WEBSITE))
os.environ.pop("RESULTS_DIR", None)  # always build from the real results/
import loader  # noqa: E402

# Space requirements: the website's own pins + what live systems need. torch from the CPU wheel index, so the
# Space doesn't download the multi-GB CUDA build (pip prefers 2.8.0+cpu over 2.8.0 for "==2.8.0"). [verify] on first build
SPACE_REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
gradio==6.29.0
pandas==3.0.6
plotly==7.1.0
numpy==2.4.6
scipy==1.15.3
soundfile==0.14.0
librosa==0.11.0
torch==2.8.0
torchaudio==2.8.0
speechbrain==1.1.1
"""

SPACE_README = """---
title: {title}
emoji: 🔒
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.29.0
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-sa-4.0
short_description: Speaker anonymization for Khmer speech, compared
---

# {title}

Listen to, compare and rank speaker-anonymization systems on **Khmer** speech, and try the light ones on your own voice.
Master's capstone research demo (advisor: Mr. HIM Soklong, CADT / IDRI). **Research demo, not a production privacy tool.**

Built {built} from commit `{commit}` with `website/build_space.py`. Systems: {systems}. Demo clips: {n_clips}.
Licenses: see `LICENSES.md` and the About tab.
"""


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True).stdout
        return out + ("-dirty" if dirty.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def fail(msg: str):
    sys.exit(f"BUILD FAILED: {msg}")


def build() -> dict:
    import app  # noqa: F401  (for DATASETS; importing app is cheap: no model loads at import time)

    data = loader.load(loader.REAL_RESULTS, loader.REAL_DEMO_SET)
    unfinished = [s.id for s in data.systems if s.pending == "run"]
    if unfinished:
        print(f"  left out, run not finished (no system.json yet): {', '.join(unfinished)}")
        data.systems = [s for s in data.systems if s.id not in unfinished]
    if not data.systems:
        fail("results/ has no systems")
    if not data.clips:
        fail("shared/sets/demo_v1.csv is missing or empty")
    if any(s.is_mock for s in data.systems):
        fail("a mock/synthetic system is in results/: " + ", ".join(s.id for s in data.systems if s.is_mock))
    bad = sorted({c.get("dataset", "?") for c in data.clips if c.get("dataset", "").lower() not in app.DATASETS})
    if bad:
        fail(f"demo_v1.csv contains clips from datasets not cleared for publishing: {bad}. "
             f"Allowed: {sorted(app.DATASETS)} (app.DATASETS). Own recordings need explicit consent first.")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    for f in APP_FILES:
        copy(WEBSITE / f, OUT / f)
    (OUT / "requirements.txt").write_text(SPACE_REQUIREMENTS, encoding="utf-8")

    # demo set: same rows, local paths blanked (they point to data/ on the student's machine)
    utt_ids = [c["utt_id"] for c in data.clips]
    with loader.REAL_DEMO_SET.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(r, path="") if "path" in r else r for r in reader]
        fields = reader.fieldnames
    dst = OUT / "shared" / "sets" / "demo_v1.csv"
    dst.parent.mkdir(parents=True)
    with dst.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # results: cards, metrics and demo audio only
    summary = {}
    for s in data.systems:
        d = OUT / "results" / s.id
        d.mkdir(parents=True)
        for name in ("system.json", "metrics.json"):
            if (s.dir / name).is_file():
                copy(s.dir / name, d / name)
        n = 0
        for u in utt_ids:
            p = s.audio(u) if s.id != loader.REFERENCE_ID else (s.audio(u) or data.original_audio(u))
            if p:
                copy(p, d / "audio" / f"{u}{p.suffix}")
                n += 1
        summary[s.id] = n

    # A11 English pipeline check: its numbers only (shown apart from the Khmer leaderboard), never its audio
    if data.sanity:
        sdir = data.results_dir / loader.SANITY_DIR
        for p in [sdir / "summary.json", *sorted(sdir.glob("*/sanity_metrics.json"))]:
            copy(p, OUT / "results" / loader.SANITY_DIR / p.relative_to(sdir))

    # live systems: copy their code so live.py can import the entrypoint inside the Space
    live_ids = []
    for s in data.systems:
        if not s.is_live:
            continue
        ep = Path(str(s.card["entrypoint"]).partition(":")[0])
        src_dir = REPO / ep.parent
        if not (REPO / ep).is_file():
            print(f"  warning: {s.id} entrypoint {ep} not found, it will show as unavailable")
            continue
        for p in src_dir.glob("*"):
            if p.is_file() and p.suffix in (".py", ".md", ".txt"):
                copy(p, OUT / ep.parent / p.name)
        live_ids.append(s.id)
    if live_ids:
        for rel in LIVE_SUPPORT:
            if (REPO / rel).is_file():
                copy(REPO / rel, OUT / rel)

    # A live system must run from the build folder alone: many need data that stays on the lab computer
    # (target pools, cloned repos, feature caches). Try each one in the build; drop the code of those that fail.
    excluded = {}
    clip = next((p for c in data.clips if (p := data.original_audio(c["utt_id"]))), None)
    for sid in list(live_ids):
        ok, why = live_smoke_test(sid, clip)
        if not ok:
            live_ids.remove(sid)
            excluded[sid] = why
            ep = Path(str(data.by_id(sid).card["entrypoint"]).partition(":")[0])
            shared_code = any(Path(str(data.by_id(o).card["entrypoint"]).partition(":")[0]).parent == ep.parent
                              for o in live_ids)
            if not shared_code:
                shutil.rmtree(OUT / ep.parent, ignore_errors=True)
            print(f"  live demo dropped from the Space build: {sid} ({why})")
    for cache in OUT.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)

    (OUT / "LICENSES.md").write_text(licenses_md(data), encoding="utf-8")
    info = {
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "systems": summary,
        "live_systems": live_ids,
        "live_excluded": excluded,
        "demo_clips": len(utt_ids),
    }
    (OUT / loader.BUILD_MARKER).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text(SPACE_README.format(
        title=SPACE_TITLE, built=info["built_utc"][:10], commit=info["git_commit"],
        systems=", ".join(summary), n_clips=len(utt_ids)), encoding="utf-8")
    return info


def live_smoke_test(system_id: str, clip) -> tuple[bool, str]:
    """Import + run one live system inside the build folder, in a fresh interpreter. (ok, short reason)."""
    if clip is None:
        return False, "no demo clip to test with"
    code = (
        "import loader, live\n"
        f"lv = next(x for x in live.discover(loader.load()) if x.system.id == {system_id!r})\n"
        "assert lv.ok, lv.error\n"
        f"live.run(lv, {str(clip)!r})\n"
    )
    env = dict(os.environ, KVP_ROOT=str(OUT), PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore")
    env.pop("RESULTS_DIR", None)
    try:
        res = subprocess.run([sys.executable, "-c", code], cwd=OUT, env=env, capture_output=True, text=True,
                             timeout=300)
    except subprocess.TimeoutExpired:
        return False, "timed out after 300 s"
    if res.returncode == 0:
        return True, ""
    last = [l for l in res.stderr.strip().splitlines() if l.strip()][-1:] or ["unknown error"]
    return False, last[0][:200].replace(str(OUT) + "/", "").replace(str(REPO) + "/", "")


def licenses_md(data) -> str:
    import app
    lines = ["# Licenses and attribution", "",
             "## Audio", "Demo clips and their anonymized versions are derived from these datasets and shared under "
             "**CC BY-SA 4.0**:", ""]
    used = sorted({c.get("dataset", "").lower() for c in data.clips})
    lines += [f"- {app.DATASETS[d][0]} ({app.DATASETS[d][1]}), {app.DATASETS[d][2]}: {app.DATASETS[d][3]}" for d in used]
    lines += ["", "## Anonymization systems", ""]
    for s in data.systems:
        if s.track == "REF":
            continue
        src = s.card.get("source") if isinstance(s.card.get("source"), dict) else {}
        links = ", ".join(u for _, u in app.source_links(src))
        lines.append(f"- **{s.id}**: {s.card.get('license') or 'license not stated'}. {links}")
        if s.is_live:
            lines.append(f"  - Code included in this Space: `{Path(str(s.card['entrypoint']).partition(':')[0]).parent}/`. "
                         "Its license applies to those files.")
    lines += ["", "## Evaluation models (results only; ECAPA also runs live)", ""]
    lines += [f"- {n}: {lic}, {u}" for n, lic, u in app.EVAL_MODELS]
    lines += ["", "## Website code", "", "`app.py`, `loader.py`, `live.py`: written for this project.", ""]
    return "\n".join(lines)


def du(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def check(port: int = 7899) -> None:
    """Start the built app with this venv and confirm it serves, then run one live anonymization."""
    env = dict(os.environ, GRADIO_SERVER_PORT=str(port), KVP_ROOT=str(OUT), PYTHONDONTWRITEBYTECODE="1")
    env.pop("RESULTS_DIR", None)
    proc = subprocess.Popen([sys.executable, "app.py"], cwd=OUT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        import urllib.request
        for _ in range(90):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)
                break
            except OSError:
                time.sleep(1)
        else:
            fail("built app did not start within 90 s")
        print(f"  built app serves on port {port}: OK")
    finally:
        proc.terminate()
        proc.wait(timeout=20)

    # live systems + data source, inside the build folder, in a fresh interpreter
    code = (
        "import loader, live, app, os, numpy as np, soundfile as sf\n"
        "d = loader.load()\n"
        "assert d.source == 'results', d.source\n"
        "assert loader.REPO_DIR == loader.WEBSITE_DIR, 'build root not detected'\n"
        "print('  systems:', [s.id for s in d.systems], '| clips:', len(d.clips))\n"
        "missing = [c['utt_id'] for c in d.clips if not d.original_audio(c['utt_id'])]\n"
        "assert not missing, f'original audio missing: {missing}'\n"
        "import json\n"
        "skip = json.load(open(loader.BUILD_MARKER)).get('live_excluded', {})\n"
        "print('  lab-only (not live in the Space):', sorted(skip) or 'none')\n"
        "for lv in [x for x in live.discover(d) if x.system.id not in skip]:\n"
        "    assert lv.ok, f'{lv.system.id}: {lv.error}'\n"
        "    clip = d.original_audio(d.clips[0]['utt_id'])\n"
        "    r = live.run(lv, str(clip))\n"
        "    print(f'  live {lv.system.id}: OK, {r[\"runtime\"]:.2f}s, similarity {r[\"similarity\"]}')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=OUT, env=dict(env, PYTHONWARNINGS="ignore"),
                         capture_output=True, text=True)
    print("\n".join(l for l in res.stdout.splitlines() if l.strip()))
    if res.returncode:
        fail("smoke test in the build folder failed:\n" + res.stderr[-2000:])
    for cache in OUT.rglob("__pycache__"):  # never ship bytecode
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="smoke-test the built Space locally")
    args = ap.parse_args()
    info = build()
    n_audio = sum(info["systems"].values())
    print(f"built {OUT}  ({du(OUT):.1f} MB, {n_audio} audio files, {info['demo_clips']} demo clips)")
    for sid, n in info["systems"].items():
        print(f"  {sid:<28} {n:>3} demo clips")
    print(f"  live systems: {info['live_systems'] or 'none'}   commit: {info['git_commit']}")
    if args.check:
        check()
    print("Not deployed. See website/DEPLOY.md.")
