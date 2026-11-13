# scraped_auto_v1: automatically quality-checked Khmer speech (dataset card)

Built 2026-11-13 15:03 from a **copy** of `scraped_v1` (`source/`; the originals in `/srv/storage/ksa-data/scraped_v1` were
never changed). Code: `scraping/auto_qc.py` (judges) and `scraping/build_auto_dataset.py` (rules), branch
`task/d41-auto-dataset`. **No human listened to these clips**: this is the automated version. The human-checked
version (team + advisor) is a separate, later dataset; it will also measure how often this one is wrong.

## What is in it
- **67 speakers** (36 women, 31 men) of the 100 in `scraped_v1`; **68,288 clips**, 2-15 s, 16 kHz mono WAV.
- **Tier A (clean): 102.89 h** · **Tier B (usable): 29.79 h**. Tier B = right speaker and Khmer, but some noise,
  a music bed, or a weaker match. Use Tier A for target voices / vocoders, A+B where noise is tolerated.
- Transcripts: Qwen3-ASR-0.6B-Khmer only (machine text, not checked by a person).
- Splits by speaker (speakers sharing a channel stay together), about 80/10/10 per gender:

| split | speakers | Tier A h | Tier B h |
|---|---|---|---|
| train | 52 | 78.6 | 24.1 |
| dev | 8 | 12.1 | 3.9 |
| test | 7 | 12.2 | 1.8 |

## Files
`manifest.csv` (one row per clip: speaker, gender, split, tier, path, duration, transcript, channel, source URL + time,
licence, scores), `speakers.csv` (keep/drop + reasons + scores for all 100), `rejects.csv` (rejected clips of kept
speakers + reasons), `summary.json` (totals, thresholds, human comparison), `clips/<speaker>/<clip>.wav` (hard links
into `source/`), `SHA256SUMS`, `qc/` + `qc_fast/` (raw scores).

## How it was judged
1. **Speakers** (sample of 150 clips each, spread over all their videos, all judges): dropped if rejected by a person,
   not Khmer enough (VoxLingua107: median P(Khmer) < 0.9 or > 10% of clips below 0.5),
   mixed voices (WavLM x-vector, mean-centred: median < 0.65 or > 8% of clips < 0.3),
   heavy music (PANNs median P(music) > 0.5; > 0.2 caps the speaker at Tier B),
   poor sound (DNSMOS P.835 median OVRL < 2.4), pitch not fitting the gender label, or the same person under two IDs
   (ECAPA >= 0.78 **and** WavLM >= 0.9).
   Dropped: {'human_rejected': 6, 'music_heavy': 15, 'poor_sound': 10, 'gender_mismatch': 4, 'not_khmer_enough': 3}.
2. **Clips** (every clip of a kept speaker): noise floor, clipping, loudness, voiced share, pitch near the speaker's own,
   ECAPA match, transcript rules (Khmer script share, characters per second, repetition loops), plus language / music /
   DNSMOS / second-voice-model scores where the clip was in the sample. Thresholds per tier in `summary.json`.

## How good is the automation (vs. the team leader's 21 speaker verdicts)
Without the human rule, the automatic speaker decisions kept 11 of 15 confirmed speakers (the others have
music or poor sound: right person, not clean audio) and caught 2 of 6 rejected ones (mixed voices + music).
The other rejections were for unclear speech, slang or English mixing, which these judges cannot hear. **Automatic
checks catch sound problems well and content problems poorly**; the human-checked dataset is needed for the second.

## Limitations
- Machine transcripts only; never measure CER on them (circular with the ASR).
- Speaker labels come from voice models, not consent; real YouTubers' voices: use for **training/evaluation**; using them
  as **target voices in a public product needs the advisor's approval** (consent/ethics).
- Heavy judges ran on a 150-clip sample per speaker; music/language/DNSMOS are not known for every clip.
- Thresholds were set on the 2026-11-12/13 data with a look at the human verdicts: an independent check is still to come.
