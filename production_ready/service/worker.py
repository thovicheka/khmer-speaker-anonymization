"""Production worker: runs ONE anonymization system inside that system's own venv.

Started by service/engine.py as
    <system venv>/bin/python production_ready/service/worker.py --root <repo> --entrypoint systems/x/anonymize.py:anonymize
The process stays alive between requests, so the system loads its models once.

Protocol: one JSON object per line.
  stdin  <- {"id": 1, "in": "/tmp/.../in.wav", "out": "/tmp/.../out.wav", "run_params": {...}}
  proto  -> {"ready": true, "import_s": 0.8}      once, after the entrypoint imported
            {"id": 1, "ok": true, "seconds": 2.1}
            {"id": 1, "ok": false, "error": "ValueError: ..."}
The protocol goes to the ORIGINAL stdout. Everything the system prints goes to stderr, which the engine
discards by default: a system may print a visitor's transcript, and production logs must not contain it.

Same protocol as website/lab_worker.py, kept as a separate copy on purpose so the production service
does not depend on the research website's code. Standard library only: it must start in any system venv.
"""

import argparse
import importlib.util
import inspect
import json
import os
import sys
import time
from pathlib import Path


def load(root: Path, entrypoint: str):
    file_part, _, func = entrypoint.partition(":")
    path = (root / file_part).resolve()
    if root.resolve() not in path.parents:
        raise ValueError(f"entrypoint outside the project: {file_part}")
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("prod_system", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, func or "anonymize")


def call_kwargs(fn, run_params: dict) -> dict:
    params = inspect.signature(fn).parameters
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    unknown = [k for k in run_params if k not in params and not var_kw]
    if unknown:
        raise TypeError(f"run_params not accepted by {fn.__name__}(): {unknown}")
    return dict(run_params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--entrypoint", required=True)
    args = ap.parse_args()

    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)                      # the system's own prints -> stderr
    sys.stdout = sys.stderr

    def send(obj):
        proto.write(json.dumps(obj) + "\n")
        proto.flush()

    t = time.time()
    try:
        fn = load(Path(args.root), args.entrypoint)
    except Exception as e:
        send({"ready": False, "error": f"{type(e).__name__}: {e}"})
        return
    send({"ready": True, "import_s": round(time.time() - t, 2)})

    for line in sys.stdin:
        if not line.strip():
            continue
        job = json.loads(line)
        t = time.time()
        try:
            fn(job["in"], job["out"], **call_kwargs(fn, job.get("run_params") or {}))
            if not Path(job["out"]).is_file():
                raise RuntimeError("the system returned without writing an output file")
            send({"id": job["id"], "ok": True, "seconds": round(time.time() - t, 3)})
        except Exception as e:
            send({"id": job["id"], "ok": False, "error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
