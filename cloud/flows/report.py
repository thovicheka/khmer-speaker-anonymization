"""Telegram reports for ksa-eval, in plain language, around lab-runtime's short ⏸️ ▶️ ✅ ❌ messages:
  📋 before approval: the model, the job, the machine, the time and the cost (expected and worst case)
  📊 after a finished run: real time and cost, the scores next to the original audio, where the files are
  ❗ after a failed run: what it cost and what to do
Plain text on purpose (no Telegram markup), so a stray < or * in an error can't stop a report.
Costs are estimates from the time and the prices in cloud/jobs/eval_system.py; Modal's Usage page has
the real bill.

Preview a report without sending anything ($0):
    ~/projects/lab-runtime/.venv/bin/python -m cloud.flows.report b_km_knnvc_kmpool_samegender_v2
"""

import json
from datetime import datetime, timezone

from cloud.jobs.eval_system import (
    CPU, CPU_PRICE_PER_CORE_SECOND, GPU, GPU_PRICE_PER_SECOND, MEMORY_MB, MEMORY_PRICE_PER_GIB_SECOND, REPO, TIMEOUT,
    spec,
)

CPU_RAM_PER_SECOND = CPU * CPU_PRICE_PER_CORE_SECOND + MEMORY_MB / 1024 * MEMORY_PRICE_PER_GIB_SECOND
PER_SECOND = GPU_PRICE_PER_SECOND + CPU_RAM_PER_SECOND

# One plain sentence per code folder (systems/<code>/README.md has the details).
METHODS = {
    "b_km_knnvc_kmpool": "kNN-VC: cuts the speech into 20 ms pieces and swaps each piece for the closest-sounding "
                         "pieces of another person's voice. The words stay, the voice changes.",
    "b_km_sslsas": "SSL-SAS: splits the speech into content, pitch and voice, swaps the voice for an average of "
                   "several very different voices, then rebuilds the audio. The pitch melody is kept.",
    "b_km_private_knnvc": "Private kNN-VC: kNN-VC plus two privacy steps. The speaker's rhythm (how long each sound "
                          "lasts) is replaced by a predicted one, and fine sound details are blurred.",
    "b_km_mcadams_tuned": "McAdams: signal processing, no neural network. It bends the voice's resonances by a "
                          "random amount per clip, in a range tuned on Khmer.",
    "b_km_asr_tts": "ASR + TTS: writes the speech down as Khmer text, then reads it out with one synthetic voice. "
                    "Only the words survive.",
}
POOLS = {
    ("b_km_knnvc_kmpool", "km"): "17 Khmer speakers (DDD dataset: 7 women, 10 men)",
    ("b_km_knnvc_kmpool", "en"): "40 English speakers (LibriSpeech test-clean)",
    ("b_km_sslsas", "km"): "Khmer voices",
    ("b_km_sslsas", "en"): "English voices",
}
SELECTION = {
    "random": "any pool speaker, picked at random for each clip",
    "same_gender": "a pool speaker of the same gender, picked for each clip",
}
VOCODERS = {"libritts": "trained on English (LibriTTS)", "multilan": "multilingual"}
PREDICTORS = {"km": "Khmer, trained by us on DDD", "en": "the authors' English ones"}
PHASES = {"downloaded": "Start-up and downloads", "batch": "Converting voices", "eval": "Scoring",
          "uploaded": "Uploading the audio"}


def duration(seconds: float) -> str:
    if seconds < 60:
        return f"{round(seconds)} s"
    hours, minutes = divmod(round(seconds / 60), 60)
    if not hours:
        return f"{minutes} min"
    return f"{hours} h {minutes:02d} min" if minutes else f"{hours} h"


def money(seconds: float, per_second: float = PER_SECOND) -> str:
    return f"${seconds * per_second:.2f}"


def cost_line(seconds: float) -> str:
    return (f"{money(seconds)} (GPU {money(seconds, GPU_PRICE_PER_SECOND)} + "
            f"CPU and memory {money(seconds, CPU_RAM_PER_SECOND)})")


def month_spend() -> tuple[float, int] | None:
    """Estimated cost of this month's ksa-eval runs on Modal (UTC month), from Prefect's task-run times.

    None if Prefect can't be read: a report never fails because of this line.
    """
    try:
        from prefect.client.orchestration import get_client
        from prefect.client.schemas.filters import (
            FlowFilter, FlowFilterName, TaskRunFilter, TaskRunFilterName, TaskRunFilterStartTime,
        )

        start = datetime.now(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        with get_client(sync_client=True) as client:
            runs = client.read_task_runs(
                flow_filter=FlowFilter(name=FlowFilterName(any_=["ksa-eval"])),
                task_run_filter=TaskRunFilter(
                    name=TaskRunFilterName(like_="run_on_modal"), start_time=TaskRunFilterStartTime(after_=start)
                ),
            )
        return sum(r.total_run_time.total_seconds() for r in runs) * PER_SECOND, len(runs)
    except Exception:  # noqa: BLE001 -- optional line
        return None


def spend_line() -> list[str]:
    if (spent := month_spend()) is None:
        return []
    total, runs = spent
    return [f"• Spent this month on these evaluations: about ${total:.2f} ({runs} run{'s' * (runs != 1)})"]


def about(system: str) -> list[str]:
    s = spec(system)
    code, params = s["code"], s["params"]
    lines = [METHODS[code]]
    if (code, params.get("pool")) in POOLS:
        lines.append(f"• New voices from: {POOLS[code, params['pool']]}")
    elif code == "b_km_private_knnvc":
        lines.append(f"• New voices from: {POOLS['b_km_knnvc_kmpool', 'km']}")
    if params.get("selection") in SELECTION:
        lines.append(f"• Which voice: {SELECTION[params['selection']]}")
    if params.get("vocoder") in VOCODERS:
        lines.append(f"• Vocoder (turns features back into sound): {VOCODERS[params['vocoder']]}")
    if params.get("predictors") in PREDICTORS:
        lines.append(f"• Sound and rhythm predictors: {PREDICTORS[params['predictors']]}")
    if "alpha_low" in params:
        lines.append(f"• Bend amount (α): between {params['alpha_low']} and {params['alpha_high']}")
    if "eval_v2" in s["sets"]:
        lines.append("• Gender labels: corrected version (eval_v2: the SLR42 speakers counted as women)")
    else:
        lines.append("• Gender labels: old version (eval_v1)")
    return lines


def plan_report(system: str, limit: int, phases: dict[str, float]) -> str:
    """📋 sent just before lab-runtime's ⏸️ message. `phases`: name → expected seconds."""
    expected = sum(phases.values())
    if limit:
        job = [f"A quick test on {limit} clips per set: checks that everything runs. No scores, nothing saved to R2."]
    else:
        job = [
            "1. Convert 852 Khmer clips (832 test + 20 demo, 51 min of audio)",
            "2. Score them the same way as every other system:",
            "• Privacy (EER): can a voice-recognition attacker still tell who spoke? 50% = pure guessing, "
            "higher is better",
            "• Words kept (CER): % of characters a Khmer speech recognizer gets wrong, lower is better",
            "• Naturalness (UTMOS, 1-5) and pitch melody kept (ρF0, 0-1): closer to the original is better",
            f"3. Save the converted audio to R2 (runs/{system}/eval_audio/)",
        ]
    lines = [
        f"📋 BEFORE YOU APPROVE: eval {system}",
        "",
        "🧠 THE MODEL",
        *about(system),
        "",
        "🎯 THE JOB",
        *job,
        "",
        "☁️ THE SERVICE",
        "Modal: cloud computers rented by the second, only while the job runs. One machine with:",
        f"• GPU: 1 × NVIDIA {GPU}: ${GPU_PRICE_PER_SECOND * 3600:.2f} per hour",
        f"• CPU: {CPU:g} cores: ${CPU * CPU_PRICE_PER_CORE_SECOND * 3600:.2f} per hour",
        f"• Memory: {MEMORY_MB // 1024} GB: ${MEMORY_MB / 1024 * MEMORY_PRICE_PER_GIB_SECOND * 3600:.2f} per hour",
        f"= ${PER_SECOND * 3600:.2f} per hour in total",
        "Data comes from R2 (the lab's Cloudflare storage) and the audio goes back there.",
        "",
        "⏱️ TIME (estimate)",
        *(f"• {name}: {duration(seconds)}" for name, seconds in phases.items()),
        f"= about {duration(expected)}. Hard stop at {duration(TIMEOUT)}: Modal ends the job there.",
        "",
        "💵 COST (estimate)",
        f"• Expected: {cost_line(expected)}",
        f"• Worst case, if it hits the {duration(TIMEOUT)} stop: {cost_line(TIMEOUT)}",
        "• The ⏸️ message below counts the GPU part only.",
        *spend_line(),
        "• Paid from the lab's Modal account. The real bill is on Modal's Usage page.",
        "",
        "✅ TO APPROVE: open the link in the next message → Resume → turn the \"approve\" switch ON → Submit.",
        "🚫 TO REFUSE: Resume → leave the switch OFF → Submit. No answer in 24 h = nothing runs, $0.",
    ]
    return "\n".join(lines)


def _pct(value) -> str:
    return "not measured" if value is None else f"{value:.1f}%"


def _range(metrics: dict, key: str) -> str:
    ci = metrics.get("eer_ci95", {}).get(key)
    return f" (likely between {ci[0]:.1f} and {ci[1]:.1f})" if ci else ""


def result_report(result: dict, seconds: float, expected: float) -> str:
    """📊 sent after lab-runtime's ✅. `seconds`: time on Modal; `expected`: the estimate shown before."""
    system, m = result["system"], result["metrics"]
    try:
        original = json.loads((REPO / "results" / "original" / "metrics.json").read_text())
    except (OSError, ValueError):
        original = {}
    lines = [
        f"📊 RESULTS: {system}",
        "",
        f"⏱️ TIME: {duration(seconds)} on Modal (estimate was {duration(expected)})",
        *(f"• {PHASES.get(k, k)}: {duration(v)}" for k, v in result["seconds"].items()),
        "",
        "💵 COST (estimate from the time)",
        f"• This run: {cost_line(seconds)}",
        *spend_line(),
        "",
    ]
    if not result["eval_audio"]:
        lines += ["🧪 Quick test only: everything ran. No scores, nothing saved to R2."]
        return "\n".join(lines)

    semi = m.get("eer_semi")
    semi_line = ("• Retrained attacker: not measured here (that step still runs on the Mac)" if semi is None else
                 f"• Retrained attacker: {_pct(semi)}, copied from the earlier Mac run, not re-measured")
    cer, cer_original = m.get("cer"), m.get("cer_original") or original.get("cer")
    times = f", {cer / cer_original:.1f}× the original's errors" if cer and cer_original else ""
    failed = sum(result["failed_utts"].values())
    lines += [
        "🔒 PRIVACY: can an attacker still tell who spoke? (EER: 50% = pure guessing, higher = better)",
        f"• Attacker who knows the original voices: {_pct(m.get('eer_ignorant'))}{_range(m, 'eer_ignorant')}",
        f"• Attacker who also anonymizes its own samples: {_pct(m.get('eer_lazy'))}{_range(m, 'eer_lazy')}",
        semi_line,
        f"• Same attacker on the original audio, for comparison: {_pct(original.get('eer_ignorant'))}",
        "",
        "🗣️ WORDS KEPT: Khmer speech recognizer errors (CER, lower = better)",
        f"• {_pct(cer)} (original audio: {_pct(cer_original)}{times})",
        "",
        "🎵 SOUND",
        f"• Naturalness (UTMOS, 1-5): {m.get('utmos')} (original audio: {m.get('utmos_original')})",
        f"• Pitch melody kept (ρF0, 1 = perfect): {m.get('rho_f0')}",
        "",
        "📦 FILES",
        f"• {result['eval_audio_files']} converted clips saved to R2: {result['eval_audio']}",
        f"• Clips that failed to convert: {failed}" + (" (see run_log.json)" if failed else ""),
        "",
        f"➡️ NEXT: ask Claude to save these scores to results/{system}/ in git and log them to W&B.",
    ]
    return "\n".join(lines)


def failure_report(system: str, error: BaseException, seconds: float) -> str:
    """❗ sent after lab-runtime's ❌."""
    return "\n".join([
        f"❗ WHAT THE FAILURE MEANS: eval {system}",
        f"• It ran {duration(seconds)} before it stopped. Cost: about {cost_line(seconds)}.",
        "• No scores came back. The full error is in the run's log (the link in the ⏸️ message).",
        f"• Error: {type(error).__name__}: {str(error)[:300]}",
        "• If it failed while uploading, some audio may already be in R2: a re-run then needs \"overwrite\" ON.",
        "➡️ NEXT: send Claude the run's name or link. A re-run asks for approval again.",
    ])


if __name__ == "__main__":
    import sys

    from cloud.flows.eval_system import phases

    for name in sys.argv[1:]:
        print(plan_report(name, 0, phases(name, 0)), end="\n\n")
