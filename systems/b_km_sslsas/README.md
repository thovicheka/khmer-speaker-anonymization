# B4 — SSL-SAS with a Khmer pseudo-speaker pool (+ multilingual vocoder)

Track B. Owner: AGENT-B. Reference system: [NII SSL-SAS](https://github.com/nii-yamagishilab/SSL-SAS) (Miao et al., Odyssey 2022, [arXiv 2202.13097](https://arxiv.org/abs/2202.13097)) @ `07e51d3`, weights [Zenodo 6529898](https://zenodo.org/records/6529898) (3.0 GB, CC-BY-4.0). Code: CC-BY-NC-4.0, so research use only.

## What SSL-SAS does
1. **Content:** HuBERT-base → 200 "soft unit" probabilities per 20 ms.
2. **Pitch:** YAAPT F0 per 10 ms. The *original* pitch contour is kept, which is good for naturalness and a known identity leak.
3. **Speaker:** a **pseudo x-vector** from the selection-based anonymizer. For each source speaker it takes the same-gender pool voices *farthest* from them, picks a random half and averages them. It is speaker-level: all utterances of a speaker get the same pseudo-voice.
4. **Vocoder:** HiFi-GAN conditioned on [units ⊕ F0 ⊕ pseudo x-vector] (393 dims).

## Why this is a port, and what it preserves
The release pins torch 1.8 + CUDA 11.1 + fairseq + Python 3.8, none of which installs on Apple Silicon. `anonymize.py` is an **inference-only port**:
- HuBERT-base is loaded into torchaudio's identical `hubert_base()` with torchaudio's own fairseq key converter. Load is strict on missing keys.
- The released `Generator`, `_upsample` and YAAPT code are imported unchanged (fairseq is stubbed: it was only used to *load* HuBERT).
- `gen_vpc` / `latentDataset` are reproduced line by line, including their quirks: input peak-normalized to 0.95 and cut to a multiple of 320 samples, `F.normalize` on dim 1, layer-norm over the whole tensor, output peak-normalized.

Smoke test on demo clips: durations preserved, CER 4.1% on an SLR42 clip (Qwen3-ASR), ECAPA similarity to the original clip 0.38–0.56 (own-voice level 0.71–0.76).

## Pseudo-speaker pools (`build_pseudo.py`)
**Released pool (`libritts500`).** The Zenodo archive does not contain the LibriTTS-500 pool, but the repo publishes it as a GitHub release asset (found by AGENT-A, 2026-10-03): [`libritts_train_other_500_xvector.tar.gz`](https://github.com/nii-yamagishilab/SSL-SAS/releases/download/provided_xvector/libritts_train_other_500_xvector.tar.gz) (149 MB, sha256 `6034767e…1ef1346`, referenced by `selec_anon/compute_ori_spk_vector/00_extract_emb_fbank.sh`). It holds 205,044 utterance x-vectors from the same NII ECAPA (`configs/extract_ecapa_f_ecapa_vox.yaml` → `pretrained_models_anon_xv/ECAPA-TDNN`) that `build_pseudo.py` uses for our source speakers, so the cosines are comparable. They are averaged per speaker as in `speaker_xvector.py`. That gives 1,160 speakers (560 F / 600 M; gender from LibriSpeech `SPEAKERS.TXT`), used with the **released** WORLD = 200, REGION = 100 (`pool="libritts500"`). The released configuration is run by AGENT-A as A3 `a_en_sslsas` (own pool cache, this port's `convert`), so B4 does not run it again; the option is kept for the live lab and for checks. The one deviation: the release seeds `random` once (2020) and walks the speakers in order, while we seed per speaker, so new speakers never change existing pseudo-voices. The pseudo x-vector is layer-normed before the vocoder (`gen_vpc`), so the smaller norm of a 100-voice mean does not matter.

**Small pools (`en`, `km`).** Built with NII's own ECAPA (`pretrained_models_anon_xv/ECAPA-TDNN`, ≠ the harness ECAPA) and one scaled rule: WORLD = ⌈n_same_gender/2⌉ farthest, REGION = ⌈WORLD/2⌉ averaged.

| System | Pool | WORLD → REGION | Vocoder | Isolates |
|---|---|---|---|---|
| A3 `a_en_sslsas` (AGENT-A, baseline) | **released** LibriTTS-500, 1,160 voices | 200 → 100 | LibriTTS-100 (English) | as released (uses this port's `convert`) |
| `b_en_sslsas` (control) | 40 English LibriSpeech test-clean (A2's pool) | 10 → 5 per gender | LibriTTS-100 (English) | pool size: same rule and size class as the Khmer pool |
| **`b_km_sslsas_kmpool`** | **17 Khmer DDD** | F 4 → 2, M 5 → 3 | LibriTTS-100 | Khmer pool |
| **`b_km_sslsas_multilan_kmpool`** | 17 Khmer DDD | same | **Multilingual LibriSpeech** (8 European languages) | + multilingual vocoder |

**Not done (needs a GPU):** the mHuBERT-147 content encoder. [multilingual-SSL-SAS](https://github.com/nii-yamagishilab/multilingual-SSL-SAS) (Interspeech 2025) releases *training code only*: a soft-mHuBERT fine-tune + HiFi-GAN training on ≥ 100 h, i.e. GPU-days.

## Run
```bash
python3 -m venv .venvs/b_km_sslsas && .venvs/b_km_sslsas/bin/pip install -r systems/b_km_sslsas/requirements.txt
git clone https://github.com/nii-yamagishilab/SSL-SAS data/b_agent/SSL-SAS && git -C data/b_agent/SSL-SAS checkout 07e51d369f2b8e592fb9b02949d59592cf08222a
curl -L -o data/b_agent/sslsas_pretrained.tar.gz "https://zenodo.org/api/records/6529898/files/pretrained_models_anon_xv.tar.gz/content"
tar -xzf data/b_agent/sslsas_pretrained.tar.gz -C data/b_agent/SSL-SAS --exclude "pretrained_models_anon_xv/anon_spk_vector/*"
curl -L https://github.com/nii-yamagishilab/SSL-SAS/releases/download/provided_xvector/libritts_train_other_500_xvector.tar.gz | tar -xz -C data/b_agent/SSL-SAS
.venvs/b_km_sslsas/bin/python systems/b_km_sslsas/build_pseudo.py
for cfg in 'b_en_sslsas {"pool":"en","vocoder":"libritts"}' 'b_km_sslsas_kmpool {"pool":"km","vocoder":"libritts"}' \
           'b_km_sslsas_multilan_kmpool {"pool":"km","vocoder":"multilan"}'; do
  id=${cfg%% *}; params=${cfg#* }
  .venvs/b_km_sslsas/bin/python -m shared.batch --system $id --entrypoint systems/b_km_sslsas/anonymize.py:anonymize --params "$params"
  .venvs/b_km_sslsas/bin/python systems/b_common/card.py $id
  .venvs/eval/bin/python -m shared.eval.run --system $id
done
```
**Disk note (2026-10-08, LEAD go after the disk-full incident).** Deleted to save 1.93 GB: the two HiFi-GAN training checkpoints `pretrained_models_anon_xv/HiFi-GAN/{libri_tts_clean_100,multilan}_fbank_xv_ssl_freeze/do_*` (discriminators + optimizers, 962 MB each). Inference never reads them: `anonymize.py:model()` loads only `g_*` + `config.json`, and A3 imports this port. The downloaded archive `data/b_agent/sslsas_pretrained.tar.gz` was deleted by the LEAD on the same day (its contents are extracted). To restore the `do_*` files, re-run the first `curl` above and extract only those two members:
```bash
tar -xzf data/b_agent/sslsas_pretrained.tar.gz -C data/b_agent/SSL-SAS "pretrained_models_anon_xv/HiFi-GAN/*/do_*"
```

## Results
See `research/06_khmer_adaptation_methods.md` §B4.
