"""Lab worker (W8): runs ONE system's anonymize() inside that system's own venv.

Started by website/lab.py as
    .venvs/<venv>/bin/python website/lab_worker.py --root <repo> --entrypoint systems/x/anonymize.py:anonymize
so conflicting dependencies never meet the website's env. The process stays alive between jobs, so a
system's models are loaded once (the systems cache them themselves) and later jobs are fast.

Protocol: one JSON object per line.
  stdin  ← {"id": 1, "in": "in.wav", "out": "out.wav", "run_params": {...}, "gender": "female" | null}
  proto  → {"ready": true, "import_s": 0.8}            once, after the entrypoint imported
           {"id": 1, "ok": true, "result": {...}, "seconds": 2.1}
           {"id": 1, "ok": false, "error": "ValueError: ..."}
The protocol goes to the ORIGINAL stdout; everything the system prints is redirected to stderr (a log file),
so a chatty system can't break the protocol.

Standard library only: it must start in any system venv.
"""

import argparse
import importlib.util
import inspect
import json
import os
import sys
import time
import traceback
from pathlib import Path


def load(root: Path, entrypoint: str):
    file_part, _, func = entrypoint.partition(":")
    path = (root / file_part).resolve()
    if root.resolve() not in path.parents:
        raise ValueError(f"entrypoint outside the project: {file_part}")
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("lab_system", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, func or "anonymize")


def call_kwargs(fn, run_params: dict, gender):
    """Build kwargs the function accepts: its run_params, plus the visitor's gender in the dict
    the system uses for metadata (`utt` in AGENT-B's systems, `item` in AGENT-A's).
    No utt_id is passed, so systems seed their random choices from the audio itself."""
    params = inspect.signature(fn).parameters
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    unknown = [k for k in run_params if k not in params and not var_kw]
    if unknown:
        raise TypeError(f"run_params not accepted by {fn.__name__}(): {unknown}")
    kwargs = dict(run_params)
    if gender in ("male", "female"):
        for name in ("utt", "item"):
            if name in params:
                kwargs[name] = {"gender": gender}
    return kwargs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--entrypoint", required=True)
    args = ap.parse_args()

    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)                      # the system's own prints → stderr
    sys.stdout = sys.stderr

    def send(obj):
        proto.write(json.dumps(obj, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
        proto.flush()

    t = time.time()
    try:
        fn = load(Path(args.root), args.entrypoint)
    except Exception as e:
        traceback.print_exc()
        send({"ready": False, "error": f"{type(e).__name__}: {e}"})
        return
    send({"ready": True, "import_s": round(time.time() - t, 2)})

    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        t = time.time()
        try:
            kwargs = call_kwargs(fn, job.get("run_params") or {}, job.get("gender"))
            result = fn(job["in"], job["out"], **kwargs)
            if not Path(job["out"]).is_file():
                raise RuntimeError("the system returned without writing an output file")
            send({"id": job["id"], "ok": True, "seconds": round(time.time() - t, 3),
                  "result": result if isinstance(result, dict) else {}})
        except Exception as e:
            traceback.print_exc()
            send({"id": job["id"], "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
