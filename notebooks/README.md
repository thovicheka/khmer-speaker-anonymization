# notebooks/: exploration

Try ideas, look at data, listen to audio, make charts.

## Rules
1. **One folder per person**: `notebooks/<your-name>/`. Only edit notebooks in your own folder, so nobody overwrites anyone.
2. **Shared examples** live in `notebooks/examples/` (read them, copy them into your folder to change them).
3. **Notebooks never produce official numbers.** Anything that goes into the thesis, the leaderboard or `results/`
   comes from a script (`systems/`, `shared/eval/`, `experiments/`), so it can be re-run.
4. **No outputs in git.** Outputs (audio players, charts) make notebooks huge and every save stays in the git history
   forever. Clear outputs before committing (Jupyter: Edit → Clear Outputs of All Cells). An automatic check that strips them is coming with the team-rules setup.
5. **No secrets.** Read keys with `os.environ[...]` from your `.env`, never type them into a cell.
6. **No big files.** Audio and models live on R2, not next to the notebook.

## Examples
- `examples/first_week_demo/`: the first local demo (SLR42 clips → McAdams + kNN-VC → ECAPA similarity), moved here from `demo/` on 2026-11-22.
