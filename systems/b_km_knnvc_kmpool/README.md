# B1 — kNN-VC with a Khmer target pool (RQ3a)

Track B (Khmer-adapted). Owner: AGENT-B. Baseline: **A2 `a_en_knnvc`** (same model, English pool).
Question (RQ3a, `research/01` §2): does rebuilding Khmer speech from **Khmer** target voices instead of English ones improve the privacy/intelligibility trade-off?

## What changes, and what doesn't
Everything except the pool is identical to A2: official [kNN-VC](https://github.com/bshall/knn-vc) at commit `c616845c` (my own clone in `data/b_agent/knn-vc`), WavLM-Large layer 6, prematched HiFi-GAN, `topk=4`, matching-set VAD trigger 7, ~8 min per target speaker, one target **per utterance** seeded with `sha256(utt_id)`, kNN-VC's own output level (only limited to 0.95 peak), CPU.

| System id | Target pool | Target selection | Role |
|---|---|---|---|
| `a_en_knnvc` (AGENT-A) | 40 English LibriSpeech test-clean (20 F / 20 M) | random | baseline |
| **`b_km_knnvc_kmpool`** | **17 Khmer DDD speakers (7 F / 10 M)** | random | pool language effect (vs. A2) |
| **`b_km_knnvc_kmpool_samegender`** | 17 Khmer DDD | **same gender** | selection-rule effect (vs. row above) |
| `b_en_knnvc_samegender` | 40 English (A2's matching sets, read-only) | same gender | control: separates language from selection |

The 2×2 design (pool language × selection rule) is needed because the Private kNN-VC paper reports that same-gender selection alone moves EER a lot ([arXiv 2505.17584](https://arxiv.org/pdf/2505.17584), `research/01` §1).

**Confound to keep in mind:** the Khmer pool has 17 speakers and the English pool has 40. With per-utterance random targets, pool size changes how often two utterances of one speaker share a target, which matters for the lazy-informed attacker. Report it, don't hide it.

## The Khmer pool (`build_pool.py`)
- Source: [Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) (CC-BY-SA-4.0). Role `target_pool_km` in `shared/sets/roles.csv`, so pool speakers never appear in evaluation.
- Inventory without downloading the audio (`shared/data_prep/ddd_inventory.py`, speaker_id column of all 4,447 parquet shards): 450,396 clips, **1,074 h**, **20 speakers present**. `speaker_metadata.xlsx` lists 21: `f-adt1-0006` is absent. Three speakers (`f-adt1-0001`, `f-adt2-0001`, `m-adt1-0001`) have only 16 clips (~2 min) and are excluded (< 5 min, DR-3) → **17 pool speakers**.
- Per speaker: 3–15 s clips in `sentence_id` order until ≥ 480 s (got 481–491 s each), from 32 downloaded shards (deleted after use). Clips are trimmed and loudness-normalized (`shared.io`).

## Run
```bash
python3 -m venv .venvs/b_km_knnvc_kmpool && .venvs/b_km_knnvc_kmpool/bin/pip install -r systems/b_km_knnvc_kmpool/requirements.txt
git clone https://github.com/bshall/knn-vc data/b_agent/knn-vc && git -C data/b_agent/knn-vc checkout c616845c4e309e24d5927f15adbdf277a3d65358
.venvs/eval/bin/python -m shared.data_prep.ddd_inventory              # ~35 min, network only
.venvs/eval/bin/python systems/b_km_knnvc_kmpool/build_pool.py        # ~20 min, ~3 GB transient download
for cfg in 'b_km_knnvc_kmpool {"pool":"km","selection":"random"}' \
           'b_km_knnvc_kmpool_samegender {"pool":"km","selection":"same_gender"}' \
           'b_en_knnvc_samegender {"pool":"en","selection":"same_gender"}'; do
  id=${cfg%% *}; params=${cfg#* }
  .venvs/b_km_knnvc_kmpool/bin/python -m shared.batch --system $id \
      --entrypoint systems/b_km_knnvc_kmpool/anonymize.py:anonymize --params "$params"
  .venvs/b_km_knnvc_kmpool/bin/python systems/b_common/card.py $id
  .venvs/eval/bin/python -m shared.eval.run --system $id
done
```
The chosen target per clip is logged in `results/<id>/run_log.json` (`per_utt`).

## Results
See `research/06_khmer_adaptation_methods.md` §B1.
