# scraped_auto_v1: automatically quality-checked Khmer speech (dataset card)

Built 2026-11-13 15:25 from a **copy** of `scraped_v1` (/srv/storage/ksa-data/scraped_v1, automatic channel search) (`source/`; the original folder was never changed). Code:
`scraping/auto_qc.py` (judges) and `scraping/build_auto_dataset.py` (rules). **No human listened to these clips**: this is
the automated version; a human-checked version is a separate, later dataset.

## What is in it
- **67 speakers** (36 women, 31 men) of 100; **68,288 clips**, 2-15 s, 16 kHz mono WAV.
- **Tier A (clean): 102.89 h** · **Tier B (usable): 29.79 h** (right speaker and Khmer, some noise, a music bed or a
  weaker match). Tier A for target voices / vocoders; A+B where noise is tolerated.
- Transcripts: Qwen3-ASR-0.6B-Khmer only (machine text, not checked by a person).
- Splits by speaker (speakers sharing a channel stay together), about 80/10/10 per gender:

| split | speakers | Tier A h | Tier B h |
|---|---|---|---|
| train | 52 | 78.6 | 24.1 |
| dev | 8 | 12.1 | 3.9 |
| test | 7 | 12.2 | 1.8 |

## Files
`manifest.csv` (one row per clip: speaker, gender, split, tier, path, duration, transcript, channel, source URL + time,
licence, scores), `speakers.csv` (keep/drop + reasons + scores), `rejects.csv`, `summary.json` (totals, thresholds),
`clips/<speaker>/<clip>.wav` (hard links into `source/`), `SHA256SUMS`, `qc/` + `qc_fast/` (raw scores).

## How it was judged
1. **Speakers** (sample of up to 150 clips each over all their videos): dropped if rejected by a person, not Khmer enough
   (VoxLingua107 median < 0.9 or > 10% of clips < 0.5), mixed voices (WavLM x-vector, mean-centred: median <
   0.65 or > 8% of clips < 0.3), heavy music (PANNs median > 0.5; > 0.2 caps it at Tier B), poor
   sound (DNSMOS P.835 median < 2.4), pitch not fitting the gender label, or the same person under two IDs (ECAPA >=
   0.78 and WavLM >= 0.9). Dropped: {'human_rejected': 6, 'music_heavy': 15, 'poor_sound': 10, 'gender_mismatch': 4, 'not_khmer_enough': 3}.
2. **Clips** (every clip of a kept speaker): noise floor, clipping, loudness, voiced share, pitch near the speaker's own,
   ECAPA match, transcript rules (Khmer script share, characters per second, repetition loops), plus the sample judges
   where the clip was sampled. Thresholds per tier in `summary.json`.

## Human comparison
Without the human rule, the automatic speaker decisions kept 11 of 15 speakers a person confirmed and caught 2 of 6 a person rejected.

## Limitations
- Machine transcripts only; never measure CER on them (circular with the ASR).
- Speaker labels come from voice models, not consent. Real YouTubers' voices: fine for training/evaluation; as target
  voices in a public product only with the advisor's approval.
- Heavy judges ran on a sample per speaker; music/language/DNSMOS are not known for every clip.
- Thresholds were tuned on scraped_v1 (2026-11-13); automatic checks catch sound problems well, content problems poorly.
