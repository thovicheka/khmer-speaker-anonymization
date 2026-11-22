# systems/: the anonymization systems

**Purpose:** one folder per anonymization system we build or test. Each system takes Khmer speech and returns
speech that says the same words in a different voice. Every system follows the same "plug-in" contract, so
`shared/eval` can score all of them in exactly the same way.

## Names
`<track>_<origin>_<method>`:
- **`a_`** = **Track A**: a foreign (English or Chinese) system, used unchanged on Khmer (RQ1, `research/05`)
- **`b_`** = **Track B**: a system adapted to Khmer (RQ3, `research/06`)
- origin: `en` English, `zh` Chinese, `km` Khmer-adapted

## What every system folder contains
| File | What |
|---|---|
| `anonymize.py` | `anonymize(in_wav, out_wav, **params)`: the one function the evaluation calls |
| `README.md` | what the method does, where it comes from (paper, code, licence), how it was adapted |
| `requirements.txt` | its own Python libraries (each system has its own virtual environment) |
| `run.py`, `build_*.py`, `tests/` | optional: helpers to prepare data, run it on a whole set, test it |

The system's scores and description card are not here: they are in `results/<id>/`.

## The folders
| Folder | Track | System |
|---|---|---|
| `a_common/` | – | helpers shared by Track A systems (runner, Colab packing, queue scripts) |
| `a_en_knnvc/` | A | kNN-VC (English LibriSpeech target pool) |
| `a_en_mcadams/` | A | McAdams coefficient (VoicePrivacy 2024 baseline B2) |
| `a_en_openvoice/` | A | OpenVoice V2 tone-color converter |
| `a_en_private_knnvc/` | A | Private kNN-VC (English phone + duration models) |
| `a_en_sslsas/` | A | SSL-SAS (NII, English LibriTTS pseudo-voices) |
| `a_en_vpc_b5/` | A | VoicePrivacy baseline B5: English ASR bottleneck + VQ + HiFi-GAN |
| `a_zh_cosyvoice/` | A | CosyVoice-300M voice conversion |
| `a_zh_salt/` | A | SALT (kNN-VC with a mix of 4 random English voices) |
| `a_zh_seedvc/` | A | Seed-VC (scored as `a_zh_seedvc_v2anon`, its anonymization-only mode) |
| `a_zh_streamvoiceanon/` | A | StreamVoiceAnon (codec language model) |
| `b_common/` | – | helpers shared by Track B systems |
| `b_km_asr_tts/` | B | ASR → TTS cascade (Khmer ASR + Khmer TTS) |
| `b_km_knnvc_kmpool/` | B | kNN-VC with a Khmer target pool (B1) |
| `b_km_knnvc_vocft/` | B | kNN-VC, Khmer pool + Khmer fine-tuned vocoder (B6, current flagship) |
| `b_km_mcadams_tuned/` | B | McAdams with its range tuned for Khmer on dev |
| `b_km_private_knnvc/` | B | Private kNN-VC with Khmer phone + duration predictors |
| `b_km_sslsas/` | B | SSL-SAS with Khmer pseudo-voices (scored as `b_km_sslsas_kmpool`, `b_km_sslsas_multilan_kmpool`) |

Some systems are scored in several settings (for example same-gender targets), so `results/` has more folders
than `systems/`: each `results/<id>/system.json` says which code and settings it used.

## Adding a system
Copy the layout above, follow the contract in `TASKS.md` §1, add a README with the source and licence,
then score it with `shared/eval` (see `shared/README.md`).
