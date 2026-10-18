"""Pack what a Track A system needs to run on Colab/Kaggle into one zip (AGENT-A).

    python3 systems/a_common/pack_colab.py a_zh_streamvoiceanon      → data/a_agent/colab/a_zh_streamvoiceanon_bundle.zip

The bundle mirrors the repo layout, so on the GPU machine `unzip bundle.zip -d repo/ && cd repo` and the system's
own `run.py` works unchanged. It contains:
  * shared/io.py + shared/sets/demo_v1.csv + shared/sets/eval_v1/utts.csv (the input lists, TASKS.md §1.5)
  * every input clip those lists reference (data/khm/clips/*, ~100 MB; SLR42 + iAny, CC-BY-SA-4.0)
  * systems/a_common/*.py + systems/<id>/*.py|*.md|*.txt
  * the system's extra local data (EXTRA below), e.g. a reference-voice pool
Model code and weights are NOT packed: the notebook clones / downloads them at pinned revisions.
Results come back as results/<id>/ (zip it on the GPU machine, unzip at the repo root here, then run
`.venvs/eval/bin/python -m shared.eval.run --system <id>` locally).
"""

import csv
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SETS = ["shared/sets/demo_v1.csv", "shared/sets/eval_v1/utts.csv"]
EXTRA = {"a_zh_streamvoiceanon": ["data/a_agent/streamvoiceanon_refs"]}


def main(system_id: str):
    sysdir = REPO / "systems" / system_id
    assert sysdir.is_dir(), sysdir
    files = {REPO / "shared" / "__init__.py", REPO / "shared" / "io.py"}
    for s in SETS:
        files.add(REPO / s)
        with open(REPO / s, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = Path(r["path"])
                files.add(p if p.is_absolute() else REPO / p)
    files |= set((REPO / "systems" / "a_common").glob("*.py"))
    files |= {p for p in sysdir.iterdir() if p.suffix in (".py", ".md", ".txt", ".ipynb")}
    for d in EXTRA.get(system_id, []):
        assert (REPO / d).exists(), f"missing {d}: build it first (see systems/{system_id}/README.md)"
        files |= {p for p in (REPO / d).rglob("*") if p.is_file()}
    missing = [p for p in files if not p.exists()]
    assert not missing, missing[:5]
    out = REPO / "data" / "a_agent" / "colab" / f"{system_id}_bundle.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(REPO))
    print(f"{len(files)} files, {out.stat().st_size / 1e6:.0f} MB → {out.relative_to(REPO)}")


if __name__ == "__main__":
    main(sys.argv[1])
