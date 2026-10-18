# B5 — McAdams coefficient range tuned for Khmer (dev → test)

Track B. Owner: AGENT-B. Baseline: **A1 `a_en_mcadams`** (VPC 2024 B2, α ~ U(0.5, 0.9) per utterance, the range chosen for English; [config](https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024/blob/main/configs/anon_mcadams.yaml), checked 2026-10-03: `mc_coeff_min 0.5`, `mc_coeff_max 0.9`, `anon_level_utt` for `libri_dev`/`libri_test`).
**Khmer change (the only one):** the range α is drawn from, chosen on the Khmer **dev** split with a rule fixed in advance (below). The algorithm is A1's code, unchanged.

Status 2026-10-03: code + tests done in a cloud session (synthetic audio only). **No B5 output or number exists yet**: the sweep needs the Mac (`data/khm/clips/`, the eval caches, Qwen3-ASR, `.venvs/eval`).

## Why it might help
McAdams moves each LPC pole angle φ to φ^α. With α < 1 every angle is pulled toward φ = 1 rad (≈ 2.55 kHz at 16 kHz): F1 rises a lot, high formants fall (computed from the formula: a 500 Hz pole goes to 692 Hz at α 0.8 and to 1,128 Hz at α 0.5; a 1,500 Hz pole to 1,667 / 1,954 Hz). The vowel space is compressed. A1 on Khmer: CER 38.4 % (original 7.6 %), and AGENT-A's binning of A1's per-utterance α shows CER 61.6 / 51.0 / 23.4 / 14.2 % for α in 0.5–0.6 / 0.6–0.7 / 0.7–0.8 / 0.8–0.9 (`research/05` §4.1). [hypothesis] Khmer's large vowel and diphthong inventory (`research/03` P2) makes this compression costly. A range without the strongest warps may keep much more content for a small privacy cost. Whether it keeps *as much* privacy as A1 is the question.

McAdams keeps the excitation, so F0 is unchanged: B5 bears on RQ4 (pitch modification in a non-tonal language) only indirectly.

## Pre-registered design (written 2026-10-03, before any B5 output existed)
**Disclosure.** The grid region was chosen knowing A1's α→CER table above, which AGENT-A computed on the **test** split. The selection itself uses dev only, and only the selected point is ever run on test. The grid is therefore not blind to test-level information about α. Report this with the result.

| Item | Fixed choice |
|---|---|
| Grid (16 points) | α ~ U(c − h, c + h) per utterance, c ∈ {0.70, 0.75, 0.80, 0.85, 0.90} × h ∈ {0, 0.05, 0.10} (h = 0: one fixed α for every utterance), **plus the A1 reference U(0.50, 0.90)** (`c070_h20`). Point ids `c080_h05` = U(0.75, 0.85) |
| Draw | A1's seed: `default_rng(stable_seed(utt_id)).uniform(low, high)`. The A1 point reproduces A1's coefficient and output exactly (tested), and every grid point uses the same uniform variate per utterance (paired comparisons along the grid) |
| Data for selection | **eval_v2 dev** only (changed from eval_v1 on 2026-10-07 22:45, before any B5 output: the LEAD made eval_v2 = SLR42 relabelled female the headline; McAdams audio is the same under both label sets): 21 speakers, 273 utterances (15.5 min), 2,330 same-gender trials (210 target), 210 CER utterances. Harness `shared.eval.run --splits dev --metrics asv,cer --eval-set eval_v2`, nothing else. The same rule on eval_v1 labels → `sweep/selection_eval_v1.json`, a sensitivity check only |
| Privacy | P = min(EER ignorant, EER lazy), same-gender trials pooled over genders (the harness headline definition, on dev). The minimum, so a range cannot win by fooling only one attacker |
| Rule | Feasible = P ≥ P(A1 reference), measured in the same sweep. Choose the feasible point with the **lowest dev CER**. Ties at the 2 decimals stored in `metrics.json`: higher P, then smaller h, then larger c. The A1 point is always feasible, so the rule always returns a point. If it returns A1 itself, the finding is "no better range on this grid" |
| Failures | A point that fails is reported and excluded (`select --allow-missing`), never re-tuned. Without the A1 point the rule cannot be applied |
| Test | Only the selected range, once, as `b_km_mcadams_tuned`: full harness on test + paired speaker bootstrap vs. A1 (`shared.eval.compare a_en_mcadams b_km_mcadams_tuned`, ΔEER ignorant/lazy, ΔCER, 95 % CI). `final` refuses to run a second time on test. Expect some winner's curse: P was maximized under noise on 21 dev speakers, so test privacy may fall below A1's. That is what the paired CI checks |
| Not in the grid | α > 1 (stretches the formant pattern instead of compressing it), speaker-level α (one per speaker; VPC lists `anon_level_spk` but uses utterance level for LibriSpeech dev/test). Possible follow-ups, not part of this test |
| Later | `eer_semi` for the selected system with B7 (same protocol as every system) |

The rule is implemented as code (`sweep.py select`, unit-tested), and `selection.json` stores the rule text and its hash.

## Files
| File | What |
|---|---|
| `anonymize.py` | `anonymize(in_wav, out_wav, alpha_low=0.5, alpha_high=0.9, utt=None)`: loads `systems/a_en_mcadams/anonymize.py` read-only by file path and calls A1's own `anonymize(..., mcadams=α)`. Returns `{"mcadams": α}` (logged per utterance by `shared.batch`) |
| `sweep.py` | `grid` / `run` / `select` / `final` (standard library only; uses the two venvs through subprocesses) |
| `requirements.txt` | same pins as A1 (the code is A1's) |
| `tests/test_b5.py` | 15 tests on synthetic audio: I/O, bit-exact A1 reproduction, fixed α, common random numbers, live mode, `shared.batch` integration, grid, rule + tie-breaks, dev-only guard, dry run |

Outputs (on the Mac):
- `results/b_km_mcadams_tuned/sweep/<point>/` holds `metrics.json` (dev only), `run_log.json` (α per utterance) and `eval_audio/` (gitignored).
- `.../sweep/selection.json` is written by `select`.
- `results/b_km_mcadams_tuned/` holds the final system (card, demo + eval audio, `metrics.json`, `compare_vs_a1.json`).

The website loader skips `results/b_km_mcadams_tuned/` until `final` writes the card, and it never reads `sweep/`.

## Run on the Mac (exact commands, from the repo root)
```bash
# 0. venv (once, ~1 min) + tests
python3 -m venv .venvs/b_km_mcadams_tuned && .venvs/b_km_mcadams_tuned/bin/pip install -r systems/b_km_mcadams_tuned/requirements.txt pytest
.venvs/b_km_mcadams_tuned/bin/python -m pytest systems/b_km_mcadams_tuned/tests -q          # 15 passed (cloud, 2026-10-03)
python3 systems/b_km_mcadams_tuned/sweep.py run --dry-run                                    # prints the 32 commands
# 1. sweep, dev only, ONE lock (~1.5 h, estimate)
nohup caffeinate -i systems/b_common/with_lock.sh "B5 sweep (16 dev points)" python3 systems/b_km_mcadams_tuned/sweep.py run > data/b_agent/logs/b5_sweep.log 2>&1 &
# 2. selection (seconds, no lock): writes sweep/selection.json and prints the dev table
python3 systems/b_km_mcadams_tuned/sweep.py select
# 3. final = selected range on demo + eval → card → test harness → paired compare vs A1, ONE lock (~20 min, estimate)
nohup caffeinate -i systems/b_common/with_lock.sh "B5 final (test, once)" python3 systems/b_km_mcadams_tuned/sweep.py final > data/b_agent/logs/b5_final.log 2>&1 &
```
- **Lock slot.** LEAD slot ⑥ (order of 2026-10-07 22:30): `systems/b_common/b5_slot6.sh` waits until AGENT-E's slot ⑤ lock has been taken and released, then runs `sweep.py run → select → final` and `select --eval-set eval_v1` under one lock (log `data/b_agent/logs/b5_slot6.log`). Start it with `nohup caffeinate -i systems/b_common/b5_slot6.sh >> data/b_agent/logs/b5_slot6.log 2>&1 &` (restart the same way after a Mac restart; everything is resumable).
- **Time estimate (not measured).** Per point: McAdams on 273 dev clips at A1's RTF 0.014 ≈ 15 s, plus the numba warm-up. Then the harness: ECAPA on 273 clips, and Qwen3-ASR on 210 clips at ~1.2 s per clip (CPU, `shared/eval/models.py`) ≈ 4–5 min, plus model loading. That is ~5–6 min per point, ~1.5 h for 16. `run` is resumable: points with dev metrics are skipped. The original row's dev features are already cached (`results/original` dev: CER 7.70, EER 1.65).
- **Final.** McAdams on 852 clips takes ~1 min. The full test harness takes ~15 min (`shared/README.md`). `final` also checks that its dev outputs are byte-identical to the chosen sweep point's and records the result in `system.json` (`sweep_reproduced`).

## Live use (website Try-it)
CPU only, ~0.1 s per 5 s clip (A1's measured RTF 0.014). `run_params` = the selected `{alpha_low, alpha_high}` from `system.json`. Without an `utt_id`, α is seeded from the audio, exactly as in A1. In the public Space build it works only if A1's folder and `systems/a_common/runner.py` are also shipped. `website/build_space.py` smoke-tests every live system and drops the ones that fail.

## Results
Pending (Mac). Write-up: `research/06_khmer_adaptation_methods.md` §B5.
