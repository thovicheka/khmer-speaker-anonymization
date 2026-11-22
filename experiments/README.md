# experiments/: one folder per training or fine-tuning run

Every run that trains or fine-tunes something gets a folder here, so anyone can answer
**"how exactly was this model made?"** months later.

## Folder name
`experiments/<YYYY-MM-DD>_<short-name>/`, for example `experiments/2026-12-01_vocoder_v2/`.

## What goes in it
| File | What |
|---|---|
| `README.md` | Goal, owner, issue number, what happened, the result (numbers + where they are), and what to try next. A failed run is a result too: write it down. |
| `config.yaml` (or `.json`) | Every setting of the run: dataset version, model, learning rate, steps, seed. |
| `run.sh` or `run.py` | The exact command or script that started the run (GPU: advisor's machine, Colab or Modal). |

## What does NOT go in it
- Datasets, audio, checkpoints (`*.pt`): those go to R2 (`checkpoints/`, `runs/`). Write the R2 path in the README.
- Notebook outputs.

## Every run must record
1. the **git commit** of the code,
2. the **dataset version** on R2 (e.g. `eval_v2`, `scraped_auto_v1`),
3. the **config**,
4. the **W&B run link** (`python cloud/log_results_to_wandb.py`).

If an experiment produces a system worth evaluating, it becomes (or updates) a folder in `systems/` and is scored by
`shared/eval`, so its numbers land in `results/<id>/metrics.json`.
