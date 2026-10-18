# SLR42 gender labels: evidence (TASKS D1, AGENT-D, 2026-10-07)

**Question** (AGENT-P, TASKS §6, 2026-10-03): eval_v1 labels all 16 SLR42 speakers `male`, because OpenSLR 42 ships a single file called `km_kh_male.zip`. Are they male?

**Answer: all 16 are female.** (1) **The corpus paper says so** (added 2026-10-07, after the measurements): Table 1 of Sodimana et al. (SLTU 2018) lists Khmer as **"F, 17 speakers, 2,906 audio files, 3:58:00"**, and its MOS table calls the Khmer voice "Khmer (F)" ([PDF](https://www.isca-archive.org/sltu_2018/sodimana18_sltu.pdf), p. 67). The file count is exactly that of `km_kh_male.zip`, so `male` in the OpenSLR file name is a naming error. (2) Three independent acoustic signals agree for every speaker, each checked on 65 Khmer speakers whose gender comes from their own metadata (§2). The human listening check (H6) is now a confirmation, no longer the only independent evidence.

> **Using `slr42_gender_evidence.csv` as a label map: take the 16 `dataset == "slr42"` rows only.** The iAny and DDD rows are the *validation references*; their own metadata label stays correct. Six of them (4 iAny, 2 DDD) have `evidence_verdict = conflict` because one signal (mostly F0 on crowdsourced device audio) disagrees. A blanket override `evidence_verdict → gender` relabels 3 iAny **test** women and 1 dev man as `conflict`, which drops their trials from the same-gender list (found 2026-10-07 in `shared/eval/sensitivity_gender.py`; reported to AGENT-E and AGENT-W).

Reproduce (CPU, ~1.5 min, no lock):
```bash
.venvs/eval/bin/python -m shared.data_prep.slr42_gender_evidence   # → shared/sets/slr42_gender_evidence.csv + the numbers below
```

## 1. Where the `male` label comes from
- [openslr.org/42](https://www.openslr.org/42/) (checked 2026-10-07): "High quality TTS data for Khmer", "Khmer data from male speakers", one file `km_kh_male.zip` (866 MB), CC-BY-SA-4.0. Citation: Sodimana et al., SLTU 2018 ([doi:10.21437/SLTU.2018-14](http://dx.doi.org/10.21437/SLTU.2018-14)). **The paper states the gender: female** (Table 1, "Khmer F 17 2906 3:58:00"; checked 2026-10-07). It also says the speakers were volunteers aged 20–35, recorded in "a sound studio or a quiet room with a soundproof booth", and that the data are CC BY 4.0 "unless mentioned otherwise" (the OpenSLR page says CC BY-SA 4.0; we follow the stricter page licence). The paper counts **17** speakers, but the zip's file names carry **16** speaker IDs (0308 … 8029, 60–863 files each) **[verify]**: possibly two speakers merged under one ID, or a count error in the paper.
- Our audio comes from the HF mirror [djsamseng/openslr-khmer-tts-asr](https://huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr). **The mirror is the official data:** the official zip (read with HTTP range requests, not downloaded in full) has the same 2,906 file names, and 3 clips from 3 speakers (6753, 4119, 0308) are sample-identical (max abs difference 0). So the label problem is in OpenSLR's file name, not in the mirror or in our build.

## 2. Evidence per speaker
References with self-reported gender: **iAny adult eval speakers** (48: 23 M / 25 F) and the **DDD target-pool speakers** (17: 10 M / 7 F, gender from the DDD speaker ID). Signals:
1. **Median F0** over all voiced frames of the speaker's 13 eval utterances (the harness's F0 tracker, pyworld DIO + StoneMask). Threshold = midpoint of the male and female reference medians (125.9 / 228.1 Hz) = **177 Hz**.
2. **ECAPA logistic regression** (harness ASV model) trained on iAny adults only, p(female) averaged over the speaker's utterances.
3. **5 nearest reference speakers** (cosine between ECAPA speaker means; references = iAny + DDD), number that are female.

How good are the signals on the references?

| References | F0 > 177 Hz ⇔ female | ECAPA-LR | 5-NN majority |
|---|---|---|---|
| iAny (48) | 44/48 | **48/48** (speaker-grouped 5-fold, out-of-fold) | 48/48 |
| DDD (17) | 16/17 | **17/17** (never trained on DDD: out-of-corpus) | 16/17 |

The iAny F0 misses look like tracker or voice-quality effects, not label problems: three "female" speakers have medians of 68–128 Hz with 10th percentiles of 50–65 Hz (octave errors / creak on crowdsourced device audio), and ECAPA puts all three firmly female (p 0.80–0.93); the fourth is a male at 197 Hz whom ECAPA puts firmly male (p(female) 0.12). So F0 alone is the weakest signal, and ECAPA transfers across corpora.

SLR42 (all labelled `male`):

| speaker | F0 median (Hz) | p(female) ECAPA-LR | female among 5-NN | verdict |
|---|---|---|---|---|
| slr42-0308 | 224.1 | 0.965 | 5/5 | female |
| slr42-0877 | 232.1 | 0.883 | 5/5 | female |
| slr42-0995 | 229.2 | 0.904 | 5/5 | female |
| slr42-1161 | 225.1 | 0.819 | 5/5 | female |
| slr42-1443 | 227.5 | 0.956 | 5/5 | female |
| slr42-1728 | 223.0 | 0.968 | 5/5 | female |
| slr42-2499 | 229.2 | 0.857 | 5/5 | female |
| slr42-3116 | 216.5 | 0.863 | 5/5 | female |
| slr42-3154 | 213.7 | 0.909 | 5/5 | female |
| slr42-3444 | 232.8 | 0.837 | 5/5 | female |
| slr42-4119 | 261.5 | 0.924 | 5/5 | female |
| slr42-6438 | 235.3 | 0.899 | 5/5 | female |
| slr42-6444 | 228.2 | 0.663 | 5/5 | female |
| slr42-6753 | 282.1 | 0.636 | 5/5 | female |
| slr42-7548 | 206.4 | 0.892 | 5/5 | female |
| slr42-8029 | 255.1 | 0.686 | 5/5 | female |

Every SLR42 median F0 (206–282 Hz) is above the highest DDD male (151 Hz) and inside the DDD female range (172–289 Hz). All 80 nearest neighbours (16 × 5) are female speakers from both reference corpora. This agrees with AGENT-P's independent check (Praat/Harvest F0 211–284 Hz, ECAPA-LR p(female) 0.53–0.91; TASKS §6). The lowest ECAPA values (6753, 6444, 8029: 0.64–0.69) have high F0 (228–282 Hz), so no speaker is borderline on all signals. **Limitations:** the references are only 65 speakers from two corpora; F0 cannot tell adult women from children (OpenSLR does not give ages); and these are measurements, not the speakers' self-report.

## 3. What changes if the labels flip (all 16 → female)
**eval_v1 stays frozen** (TASKS §0.10). The numbers below are indicative re-scorings of the cached `original` embeddings by this script, not harness output; official numbers would come from AGENT-E's harness on an `eval_v2`.

**Speaker balance.** Test: 26 M / 17 F → **15 M / 28 F**. Dev: 13 M / 8 F → 8 M / 13 F. demo_v1: "5 M / 5 F" → **2 M / 8 F**. SLR42 is no longer a "male" source, so the per-gender breakdowns in `research/05` and `research/06` (e.g. "SLR42 male" vs "iAny female" CER) compare female vs. female across corpora.

**Same-gender trials** (`original`, re-scored here; v1 test overall 2.09 % matches the harness's 2.09 %):

| split | labels | M / F speakers | same-gender trials | EER | EER female | EER male |
|---|---|---|---|---|---|---|
| dev | v1 | 13 / 8 | 2,330 | 1.54 % | 3.75 % | 1.54 % |
| dev | SLR42 → female | 8 / 13 | 2,330 | 1.94 % | 2.31 % | 1.25 % |
| test | v1 | 26 / 17 | 9,650 | 2.09 % | 4.12 % | 1.18 % |
| test | SLR42 → female | 15 / 28 | 10,090 | 2.36 % | 2.50 % | 2.00 % |

*Note (2026-10-07): this script's EER routine takes the nearest threshold point; the harness's `shared/eval/scoring.eer` interpolates, which gives **2.40 %** for the corrected test row (v1 rows are identical in both: 2.09 %). Use 2.40 % when quoting it next to harness numbers (`shared/sets/CORPUS_CONFOUND.md`).*

Under v1 the "same-gender" non-target pairs include SLR42-woman vs. iAny-man pairs (easy, really cross-gender) and leave out SLR42-woman vs. iAny-woman pairs (hard). So v1 same-gender EERs are somewhat optimistic for the attacker on originals, and per-gender EERs are confounded with corpus. For anonymized systems the direction is not predictable from this; it needs the harness.

**Gender-dependent systems gave SLR42 women male targets.** From the run logs / pseudo-voice tables:

| system | rule | target gender for SLR42 utterances |
|---|---|---|
| `a_en_private_knnvc` (A4) | same-gender target | male 214/214 |
| `b_km_knnvc_kmpool_samegender` (B1) | same-gender target | male 214/214 |
| `b_en_knnvc_samegender` (B1) | same-gender target | male 214/214 |
| `a_en_sslsas` (A3) | same-gender pseudo-voice | male 16/16 speakers |
| B4 pseudo tables (`km`, `en`, `libritts500`) | same-gender pseudo-voice | male 16/16 speakers |
| `b_km_private_knnvc` (B3, not yet run) | same-gender target | will be male unless changed |
| `a_en_knnvc`, `b_km_knnvc_kmpool` | random target | mixed (as designed) |

So for 16 of 64 eval speakers (25 %; 11 of 43 test), every "same-gender" system actually did a **female → male** conversion. That makes those systems look more private on SLR42 (bigger voice change) and may cost content (CER) and naturalness. The B1 "same-gender vs. random target" comparison is affected most directly.

## 4. Recommendation (decision for the LEAD, TASKS §6)
1. **H6 first**: the user listens to one clip per SLR42 speaker (`python3 shared/data_prep/gender_check.py`, ~15 min, blind: it does not show this evidence). If the ears agree with the measurements, the labels are settled.
2. Keep every v1 number as is and say in the thesis that SLR42 gender was mislabelled by the source (v1 results stay internally consistent: every system saw the same labels).
3. Build **`eval_v2`** with corrected SLR42 gender (same speakers, utterances and trial pairs; only `gender`, `same_gender` and the derived trial subsets change), together with any D3 speaker additions, so evaluations are re-run once. Re-run the gender-dependent systems on SLR42 with female targets only if the LEAD wants the same-gender comparisons to be clean. **Build only after a LEAD go.**
