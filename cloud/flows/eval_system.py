"""Evaluate one system on Modal as a Prefect flow: check R2, ask for approval, then run
cloud/jobs/eval_system.py's `eval_system` on a T4 (cloud/README.md §3). Same pattern as
lab-runtime's flows/train.py, in this project's own work pool `ksa`.

States: Scheduled → Running → (R2 checks, $0) → Paused (⏸️ on Telegram, with cost and link) → Resume in the UI:
  - approve ticked: Running → ▶️ Started → ✅ Finished with the headline numbers, or ❌ Failed
  - approve unticked: 🚫 Declined (Cancelled); nothing runs on Modal
  - no answer in 24 h: ⌛ (Failed); nothing runs on Modal
  - an R2 input missing, or runs/<id>/eval_audio/ already there without overwrite: Failed before the
    approval message; nothing runs on Modal
A failed run is never retried automatically: run it again (it asks for approval again).

The result (metrics.json, run_log.json) is printed in the flow run's log. Committing it to
results/<id>/ on a task/... branch and `python cloud/log_results_to_wandb.py --system <id>` stay
manual for now (cloud/README.md §3, steps 3-4).

Set up once (🧑, on the server, from ~/projects/khmer-speaker-anonymization after the merge):
    prefect work-pool create ksa --type process
    PREFECT_API_URL=http://127.0.0.1:4200/api ~/projects/lab-runtime/.venv/bin/prefect worker start \\
        --pool ksa --type process --limit 1          # in tmux, or as a service like natalia's
    ~/projects/lab-runtime/.venv/bin/python -m cloud.flows.eval_system [system ...]   # register
Run: UI → Deployments → ksa-eval/<system> → Run (tick overwrite to replace R2 outputs; set limit for
a smoke test), or
    ~/projects/lab-runtime/.venv/bin/prefect deployment run ksa-eval/b_km_mcadams_tuned_v2

Cost: not measured yet, see the estimate below and cloud/jobs/eval_system.py. Update the constants
after the first real run, as flows/train.py did.
"""

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, os.environ.get("LAB_RUNTIME", str(Path.home() / "projects" / "lab-runtime")))

import modal  # noqa: E402 -- after the sys.path lines: flows.approval and lab come from lab-runtime
from prefect import flow, task  # noqa: E402
from prefect.cache_policies import NO_CACHE  # noqa: E402
from prefect.states import Cancelled  # noqa: E402

from cloud.jobs.eval_system import (  # noqa: E402
    GPU, SYSTEMS, TIMEOUT, app, cpu_ram_fraction, eval_system, has_eval_audio, missing_inputs, spec, summary,
)
from flows.approval import ask_approval  # noqa: E402
from lab.notify import notify_job  # noqa: E402

STARTUP_SECONDS = 10 * 60  # container start, R2 downloads (up to a few GB of pool), first model downloads
AUDIO_SECONDS = 3002 + 67  # eval_v1/v2 (832 utts) + demo (20 clips), from results/*/run_log.json
SLOWDOWN = 2.0  # assumed: Modal's 4 cores vs the M3 Pro the RTFs were measured on (unmeasured)
EVAL_SECONDS = 45 * 60  # Mac: ~15 min per system + the reference row's caches, rebuilt every run; CPU
SMOKE_SECONDS = 15 * 60


def expected_seconds(system: str, limit: int) -> float:
    if limit:
        return SMOKE_SECONDS
    return STARTUP_SECONDS + AUDIO_SECONDS * spec(system)["rtf"] * SLOWDOWN + EVAL_SECONDS


# Paid: never retried by Prefect (Modal's retries=0 too). A human re-runs it, with a new approval.
@task(retries=0, cache_policy=NO_CACHE)
def run_on_modal(system: str, overwrite: bool, limit: int) -> dict:
    with notify_job(f"eval {system}" + (f" (smoke, {limit} utts)" if limit else ""), gpu=GPU) as job:
        with modal.enable_output(), app.run():  # same as `modal run`, from Python
            result = eval_system.remote(system=system, overwrite=overwrite, limit=limit)
        job.note = summary(result)
    return result


@flow(name="ksa-eval", retries=0, log_prints=True)
def ksa_eval(system: str, overwrite: bool = False, limit: int = 0):
    spec(system)  # unknown id → fails here, before anything else
    if missing := missing_inputs(system):
        raise FileNotFoundError("missing in R2 (upload first, cloud/SETUP_GUIDE.md §2): " + ", ".join(missing))
    if not limit and not overwrite and has_eval_audio(system):
        raise FileExistsError(
            f"runs/{system}/eval_audio/ already holds outputs (the evidence behind results/{system}/metrics.json); "
            "run with overwrite=True to replace them"
        )
    job = f"eval {system}" + (f" (smoke, {limit} utts)" if limit else "")
    job += f" [GPU only; CPU+RAM add ~{cpu_ram_fraction():.0%}]"
    if not ask_approval(job, gpu=GPU, expected_seconds=expected_seconds(system, limit), max_seconds=TIMEOUT):
        return Cancelled(message="Declined in the UI; nothing ran on Modal")
    result = run_on_modal(system, overwrite, limit)
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    print(summary(result))
    print("seconds:", result["seconds"])
    return result


if __name__ == "__main__":
    # One deployment per system, so the UI shows ksa-eval/<system>. Code is read from this checkout
    # when each run starts; nothing is uploaded anywhere.
    for name in sys.argv[1:] or SYSTEMS:
        spec(name)
        ksa_eval.from_source(source=str(REPO), entrypoint="cloud/flows/eval_system.py:ksa_eval").deploy(
            name=name, work_pool_name="ksa", parameters={"system": name}
        )
