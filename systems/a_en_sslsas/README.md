# a_en_sslsas — NII SSL-SAS, released model + released English pseudo-speaker pool

Track A (off-the-shelf, no Khmer changes). Owner: AGENT-A. Survey card: `research/05` §2.3.
Track B counterparts (AGENT-B, B4): `b_en_sslsas` (same port, A2's 40 LibriSpeech voices with a scaled selection rule), `b_km_sslsas_kmpool` (Khmer DDD pool), `b_km_sslsas_multilan_kmpool` (+ multilingual vocoder).

## What it is
1. **Content:** HuBERT-base, fine-tuned to 200 "soft units", one vector per 20 ms (*what* was said).
2. **Pitch:** the speaker's **original** F0 contour (YAAPT, 10 ms). Good for naturalness, a known identity leak.
3. **Speaker:** a **pseudo x-vector**: of the ~580 same-gender LibriTTS voices in the pool, take the **200 that sound least like the speaker** (lowest ECAPA cosine), pick **100 at random** and average them. One pseudo-voice per speaker.
4. **Vocoder:** HiFi-GAN conditioned on [units ⊕ F0 ⊕ x-vector] (393 dims), trained on LibriTTS-clean-100 (English).

- Paper: Miao, Wang, Yamagishi et al., *Language-independent speaker anonymization approach using self-supervised pre-trained models*, Odyssey 2022, [arXiv 2202.13097](https://arxiv.org/abs/2202.13097)
- Code: [nii-yamagishilab/SSL-SAS](https://github.com/nii-yamagishilab/SSL-SAS) @ `07e51d369f2b8e592fb9b02949d59592cf08222a` (CC-BY-NC-4.0: research use only)
- Weights: [Zenodo 6529898](https://zenodo.org/records/6529898) (CC-BY-4.0), HiFi-GAN `libri_tts_clean_100_fbank_xv_ssl_freeze/g_00100000`
- Pool x-vectors: GitHub release [`provided_xvector`](https://github.com/nii-yamagishilab/SSL-SAS/releases/tag/provided_xvector) → `libritts_train_other_500_xvector.tar.gz` (149 MB, 205,044 utterances, **1,160 speakers, 560 F / 600 M**). Referenced by `selec_anon/compute_ori_spk_vector/00_extract_emb_fbank.sh` (`xv_flag=provide`).

## What is "as released" and what is not
| Part | Here | Release |
|---|---|---|
| Model weights, soft-unit head, HiFi-GAN, F0 | identical (Zenodo) | — |
| HuBERT front end | torchaudio `hubert_base()` loaded with the same weights (AGENT-B's port, `systems/b_km_sslsas/anonymize.py:convert`, imported read-only) | fairseq. The release pins Python 3.8 + torch 1.8.2+cu111 + a fairseq commit, which do not install on Apple Silicon |
| Pool | the authors' LibriTTS-500 x-vectors | same |
| Selection (`build_pool.py`) | `gen_pseudo_xvecs.py` logic: same gender, farthest by cosine, WORLD 200 → REGION 100, `rand_level=spk`, `random.seed("2020")`, speakers in sorted order | same (`selec_anon/compute_anon_spk_vector/01_run.sh`) |
| Source x-vectors | NII's released ECAPA, release extraction config (Fbank 80, sentence mean norm). Checked: cosine 1.0000 vs. AGENT-B's independent extraction on 200 utts | same model |

**Where the pseudo-speaker averaging happens** (AGENT-B's request, TASKS §6): `build_pool.py:pseudo_vector()` (= `get_top_K` + `select_random_xvec` of `gen_pseudo_xvecs.py`). The pseudo-voices are written to `data/a_agent/sslsas_pool/pseudo_libritts500.json` with the 100 chosen pool speakers per source speaker. Another pool can be passed with `anonymize(..., pseudo_path=...)` (same JSON format).

## Run
```bash
python3.12 -m venv .venvs/a_en_sslsas && .venvs/a_en_sslsas/bin/pip install -r systems/a_en_sslsas/requirements.txt
# code (pool metadata) + weights. The weights are shared read-only with AGENT-B (data/b_agent/SSL-SAS/pretrained_models_anon_xv/, 3 GB,
# see systems/b_km_sslsas/README.md for the Zenodo command)
git clone https://github.com/nii-yamagishilab/SSL-SAS data/a_agent/SSL-SAS && git -C data/a_agent/SSL-SAS checkout 07e51d369f2b8e592fb9b02949d59592cf08222a
mkdir -p data/a_agent/sslsas_pool && curl -L https://github.com/nii-yamagishilab/SSL-SAS/releases/download/provided_xvector/libritts_train_other_500_xvector.tar.gz | tar xz -C data/a_agent/sslsas_pool
.venvs/a_en_sslsas/bin/python systems/a_en_sslsas/build_pool.py        # ~1 min: pool speaker vectors + 64 pseudo-voices
.venvs/a_en_sslsas/bin/python systems/a_en_sslsas/run.py               # demo_v1 + eval_v1 (852 utts), ~12 min on M3 Pro CPU
.venvs/eval/bin/python -m shared.eval.run --system a_en_sslsas
```
**E1 attacker set (2026-10-07):** the attacker speakers get their **own** table, built like the release does per data set: `build_pool.py --set shared/sets/attacker_train_v2.csv --out data/a_agent/sslsas_pool/pseudo_libritts500_attacker_v2.json` (231 speakers, done). Anonymize them with `anonymize(..., pseudo_path=<that file>)`; without it, unknown speakers fall back to a per-clip pseudo-voice (`pseudo_live: true`). The default `build_pool.py` run covers only the 64 demo/eval speakers and reproduces the evaluated `pseudo_libritts500.json` byte for byte; never add speakers to it, because one RNG walks the sorted speaker list, so extra speakers would change the eval speakers' pseudo-voices.

No GPU notebook is needed: the port runs at RTF ≈ 0.22 on the M3 Pro CPU (smoke test, 3 demo clips, 2026-10-03).

## Live use (website Try-it tab)
`anonymize(in_wav, out_wav, utt=None, item=None, pseudo_path=None)`: any sample rate / channels in, 16 kHz mono out. A speaker in the sets uses their precomputed pseudo-voice. An unknown voice gets one from the same selection on this clip's x-vector (RNG seeded from the audio; gender from `utt`/`item` if given, else the closer pool-gender centroid).
Needs `data/a_agent/sslsas_pool/` (pool vectors 2 MB `pool_spk_xvectors.npz` + `pseudo_libritts500.json`; the 187 MB raw ark is only read once by `build_pool.py`) and the weights in `data/b_agent/SSL-SAS/pretrained_models_anon_xv/` (HiFi-GAN 1.3 GB + ECAPA 24 MB).
Measured 2026-10-03 (M3 Pro CPU, 5 s 44.1 kHz stereo clip, run from another working directory): **cold 4.5 s, warm 1.0 s** → `live_demo: true`.

## Results
Harness v1.0, test split (2026-10-03, CPU RTF 0.128): EER ignorant 45.1 %, **lazy 12.9 %** (the speaker-level pseudo-voice is easy to re-link once the attacker anonymizes its enrollment too, as in VPC 2026 BM1), CER 29.6 % (original 7.6 %), UTMOS 2.93, ρF0 0.70. Details + paired comparisons: `research/05` §4.6.
