# results/: the official scores of every system

**Purpose:** the numbers we report. The leaderboard (`shared/eval/reports/leaderboard.md`), the thesis chapters and
the websites all read them from here. One folder per scored system (`<id>`), plus `original/`: the un-anonymized
audio, which is the reference every system is compared with.

## What each folder contains
| File | What |
|---|---|
| `metrics.json` | The scores on the `eval_v2` test set: EER for the ignorant, lazy and semi-informed attackers (with 95 % confidence intervals), CER, UTMOS, ρF0, plus the versions of the models and libraries used |
| `system.json` | The description card: name, track, how it works, Khmer adaptation, source paper and code, licence, settings |
| `run_log.json` | How the anonymized audio was produced: date, machine, time per clip |
| `audio/` | 20 demo clips (the same sentences for every system), for listening and the websites |
| `metrics_eval_v1.json` | Older scores on `eval_v1`, kept for the record |

## Rules
- **Do not edit by hand.** `metrics.json` is written by `shared/eval/run.py`; change the code or rerun the evaluation instead.
- The full anonymized test audio (`eval_audio/`) and score caches (`eval_cache/`) are **not in git**: they live on
  Cloudflare R2 (`runs/<id>/`, see `cloud/DATA_MANIFEST.md`).
- A system marked **provisional** in the leaderboard was made with the old `eval_v1` gender labels and still needs a re-run.
- Lower EER than ~30 % on the semi-informed attacker means the speaker is still easy to recognise; lower CER means
  the words are kept better (the original scores 7.58 %).
