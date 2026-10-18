"""Run any system's anonymize() over the shared sets and write outputs where the eval harness expects them.

    <system venv>/bin/python -m shared.batch --system a_en_mcadams \
        --entrypoint systems/a_en_mcadams/anonymize.py:anonymize [--params '{"alpha": 0.8}'] \
        [--sets demo_v1,eval_v1] [--splits test,dev] [--limit 5] [--overwrite]

Writes
    results/<id>/audio/<utt_id>.wav        for shared/sets/demo_v1.csv     (website)
    results/<id>/eval_audio/<utt_id>.wav   for shared/sets/eval_v1/utts.csv (metrics; enrollment + trial utts)
    results/<id>/run_log.json              params, seed, timing, RTF (copy rtf into system.json)
    data/attacker/anon/<id>/<utt_id>.wav   for shared/sets/attacker_train_v1.csv (B7 semi-informed attacker;
                                           only when --sets includes attacker_train_v1)
    data/attacker/anon/<id>/run_log.json   log of a run with ONLY attacker sets (so results/<id>/run_log.json,
                                           incl. Track A's list-format logs, is never touched by the B7 step)
Earlier entries of the log for sets not processed in this call are kept (merge by set name).

Contract for the entrypoint:  def anonymize(in_wav: str, out_wav: str, **params) -> None
  * in_wav is 16 kHz mono (shared.io conventions). out_wav must be written by the function.
  * If the function has a parameter named `utt` (or `item`, the convention of systems/a_common/runner.py),
    it also receives the manifest row (utt_id, speaker, gender, dataset, ...) — use it for speaker-level /
    same-gender target selection.
  * If the function returns a dict (e.g. {"target": ...}), it is stored per utt in run_log.json.
  * Outputs that are not 16 kHz mono are converted here (resample/downmix only, no other processing).
Only depends on numpy/scipy/soundfile (shared.io), so it runs inside every system's own venv.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import inspect
import json
import platform
import sys
import time

import soundfile as sf

from shared.io import REPO, RESULTS, SR, abspath, load_audio, read_manifest, save_audio


def load_entrypoint(spec: str):
    file, func = spec.rsplit(":", 1)
    path = (REPO / file).resolve()
    mod_spec = importlib.util.spec_from_file_location(path.stem + "_entry", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, func)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True)
    ap.add_argument("--entrypoint", required=True, help="path/to/file.py:function (relative to repo root)")
    ap.add_argument("--params", default="{}", help="JSON dict passed as **params")
    ap.add_argument("--sets", default="demo_v1,eval_v1")
    ap.add_argument("--splits", default="dev,test", help="which eval_v1 splits to process")
    ap.add_argument("--limit", type=int, default=0, help="process only the first N utts per set (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    fn = load_entrypoint(args.entrypoint)
    params = json.loads(args.params)
    sig = inspect.signature(fn).parameters
    row_kw = [k for k in ("utt", "item") if k in sig]          # which names receive the manifest row
    outdir = RESULTS / args.system
    attacker_dir = REPO / "data" / "attacker" / "anon" / args.system
    only_attacker = all(s.startswith("attacker") for s in args.sets.split(","))
    log_path = (attacker_dir if only_attacker else outdir) / "run_log.json"
    log = {"system": args.system, "entrypoint": args.entrypoint, "params": params,
           "date": dt.datetime.now().isoformat(timespec="seconds"), "machine": platform.platform(), "sets": {}}
    old = json.loads(log_path.read_text()) if log_path.exists() else {}
    if not isinstance(old, dict):
        sys.exit(f"{log_path} is not a shared.batch log (list format of systems/a_common/runner.py); "
                 "refusing to overwrite it. Use the system's own run.py for demo/eval sets.")
    old_sets = old.get("sets", {})
    log["sets"] = dict(old_sets)                                # sets not processed now keep their entries

    warmed = False
    for set_name in args.sets.split(","):
        rows = read_manifest(set_name)
        if set_name.startswith("eval"):
            rows = [r for r in rows if r["split"] in args.splits.split(",")]
        if args.limit:
            rows = rows[:args.limit]
        if set_name.startswith("demo"):
            base = outdir / "audio"
        elif set_name.startswith("attacker"):        # B7 attacker-training data: kept out of results/
            base = attacker_dir
        else:
            base = outdir / "eval_audio"
        audio_s = proc_s = 0.0
        n_done = n_skip = 0
        failed = []
        per_utt = dict(old_sets.get(set_name, {}).get("per_utt", {}))
        for i, r in enumerate(rows):
            out = base / f"{r['utt_id']}.wav"
            if out.exists() and not args.overwrite:
                n_skip += 1
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            src = str(abspath(r["path"]))
            t0 = time.perf_counter()
            try:
                ret = fn(src, str(out), **params, **{k: r for k in row_kw})
            except Exception as e:   # a failure on Khmer is a result: log it, keep going
                failed.append({"utt_id": r["utt_id"], "error": repr(e)[:300]})
                continue
            if warmed:                       # the first processed call (model loading) is not timed
                proc_s += time.perf_counter() - t0
                audio_s += sf.info(src).duration
            info = sf.info(str(out))
            if info.samplerate != SR or info.channels != 1:
                save_audio(out, load_audio(str(out), normalize=False))
            n_done += 1
            warmed = True
            if isinstance(ret, dict):          # e.g. the chosen target speaker
                per_utt[r["utt_id"]] = ret
            if (i + 1) % 50 == 0:
                print(f"  {set_name}: {i + 1}/{len(rows)}  RTF so far {proc_s / max(audio_s, 1e-9):.3f}", flush=True)
        rtf = round(proc_s / audio_s, 4) if audio_s else None
        if n_done == 0 and set_name in old_sets:   # nothing new processed: keep the earlier timing
            log["sets"][set_name] = old_sets[set_name]
            print(f"{set_name}: all {n_skip} outputs exist (use --overwrite to redo)")
            continue
        log["sets"][set_name] = {"n": len(rows), "done": n_done, "skipped_existing": n_skip,
                                 "failed": len(failed), "failures": failed[:20],
                                 "audio_seconds": round(audio_s, 1), "processing_seconds": round(proc_s, 1),
                                 "rtf": rtf, "per_utt": per_utt}
        print(f"{set_name}: done {n_done}, skipped {n_skip}, failed {len(failed)}, RTF {rtf}")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
