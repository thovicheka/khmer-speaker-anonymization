# cloud/DATA_MANIFEST.md — what is NOT in git and must live in the lab's cloud storage

Measured on the Mac on 2026-10-15 (`du -sh`). Everything below is gitignored. Upload it once to R2 (`r2:cloud-ai-lab/khmer-speaker-anonymization/`, layout in `cloud/README.md` §2), then every Modal job pulls only the folders it needs. Paths are relative to the repo root, so a sync of `data/` and `results/` back into a clone restores the exact Mac layout.

## A. Raw corpora (re-downloadable, but upload once to save time and bandwidth)
| Path | Size | Source | Licence | Used for |
|---|---|---|---|---|
| `data/raw/slr42_hf/` | 1.0 G | [openslr.org/42](https://openslr.org/42/) (Google Khmer TTS corpus, via HF mirror) | CC-BY-SA-4.0 | eval sets (16 speakers) |
| `data/raw/iany/` | 615 M | [sengtha/iany-khmer-voice](https://huggingface.co/datasets/sengtha/iany-khmer-voice) | CC-BY-SA-4.0 | eval sets (female speakers, 72 usable) |
| `data/raw/ddd/` (shard index + pool subset only; the full 1,074 h corpus is **not** stored) | in `data/b_agent/` | [Digital-Divide-Data/khmer-speech-dataset](https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset) | CC-BY-SA-4.0 | Khmer target pools (17–20 speakers). Never for CER (Qwen3-ASR-Khmer trained on it) |
| `data/attacker/libri100/` | 284 M | [LibriSpeech train-clean-100](https://openslr.org/12/) subset | CC-BY-4.0 | semi-informed attacker training (`attacker_train_v2`, 231 spk) |
| `data/a_agent/LibriSpeech/` | 705 M | LibriSpeech test-clean | CC-BY-4.0 | Track A sanity run + English target pools |

## B. Derived data built by our scripts (rebuildable; upload to skip hours of work)
| Path | Size | Built by | Needed by |
|---|---|---|---|
| `data/khm/` | 97 M | `shared/data_prep/build_sets.py` (16 kHz clips of eval_v1/eval_v2 + demo) | **every system run and every evaluation** |
| `data/attacker/anon/<id>/` | 1.7 G | `shared.batch --sets attacker_train_v2` per system | semi-informed attacker (`shared/eval/attacker.py`) |
| `data/a_agent/knnvc_pool_testclean/` | 3.4 G | WavLM features of the English kNN-VC pool | `a_en_knnvc`, `b_en_*` |
| `data/b_agent/knnvc_pool_ddd/`, `data/b_agent/ddd_pool/` | 1.4 G + 253 M | `systems/b_km_knnvc_kmpool/build_pool.py` | `b_km_knnvc_kmpool*`, `b_km_knnvc_vocft` |
| `data/a_agent/sslsas_pool/`, `data/b_agent/SSL-SAS/` | 185 M + 1.6 G | `systems/*sslsas/build_pool.py`, `build_pseudo.py` | SSL-SAS systems |
| `data/a_agent/private_knnvc/`, `data/b_agent/private_knnvc*/` | 1.7 G + 211 M | `systems/b_km_private_knnvc/prepare_data.py`, `train_predictors.py` | Private kNN-VC systems |
| `data/a_agent/{openvoice_targets,cosyvoice_refs,streamvoiceanon_refs}/` | 125 M | `build_refs.py` scripts | OpenVoice, CosyVoice, StreamVoiceAnon |
| `data/d_agent/`, `data/e_agent/` | 93 M + 156 M | AGENT-D audits, AGENT-E attacker checkpoints and listening-test clips | reports, E1, E5 |
| `data/a_agent/colab/`, `data/b_agent/colab/` | 126 M + 289 M | bundles packed for Colab GPU runs (`pack_colab.py`, `pack_bundle.py`) | GPU-only systems |

## C. Third-party code + weights checked out under data/ (re-clonable; pin the commits in each system README)
| Path | Size | Repo |
|---|---|---|
| `data/a_agent/seed-vc/` | 2.3 G | https://github.com/Plachtaa/seed-vc |
| `data/a_agent/CosyVoice/` | 2.2 G | https://github.com/FunAudioLLM/CosyVoice |
| `data/a_agent/SALT/` | 1.7 G | SALT anonymization (see `systems/a_zh_salt/README.md`) |
| `data/a_agent/OpenVoice/` | 133 M | https://github.com/myshell-ai/OpenVoice |
| `data/a_agent/SA-toolkit/`, `data/a_agent/SSL-SAS/` | 133 M + 88 M | https://github.com/deep-privacy/SA-toolkit, SSL-SAS |
| `data/a_agent/StreamVoiceAnon/` | 87 M | see `systems/a_zh_streamvoiceanon/README.md` |
| HF model cache (`~/.cache/huggingface`) | several GB | ECAPA `speechbrain/spkrec-ecapa-voxceleb`, `seanghay/Qwen3-ASR-0.6B-Khmer`, UTMOSv2, WavLM-large, kNN-VC HiFi-GAN | every evaluation |

## D. Evaluation outputs and caches (the real audio results; 3.9 G)
| Path | Size | What |
|---|---|---|
| `results/<id>/eval_audio/` | 156–180 M per system × 20 systems | the 832 anonymized evaluation utterances each metric was computed on: **this is the evidence behind every number**; keep it |
| `results/<id>/eval_cache/` | 84–165 M per system | ECAPA/ASR/UTMOS feature caches + `asv_semi.pt` attacker checkpoint; rebuildable in ~15 min CPU per system |
| `results/b_km_mcadams_tuned/sweep/` | 579 M | McAdams parameter sweep audio (json kept in git) |
| `results/a_sanity_libri/` | 407 M | Track A LibriSpeech sanity run |

## E. Environments (19 G, never upload; rebuild)
`.venvs/<id>/` from `systems/<id>/requirements.txt`; `.venvs/eval/` from `shared/eval/requirements.txt`; `.venvs/website/`, `.venvs/production/` from their `requirements.txt`. On a CUDA VM install the matching `torch` wheel first.

## Totals
| Bucket | Size | Priority |
|---|---|---|
| A raw | ~2.6 G | upload once |
| B derived | ~10 G | upload once (saves rebuild time); `data/khm/` is mandatory |
| C code + weights | ~6.6 G | optional, re-clone instead |
| D results evidence | 3.9 G | **upload, keep forever** (thesis evidence) |
| E venvs | 19 G | never |

Suggested bucket layout (mirrors the repo, so `rclone sync` works both ways):
```
<bucket>/khmer-speaker-anonymization/
  data/            ← A + B (+ C if you want)
  results/         ← D only (eval_audio/, eval_cache/, sweep/, a_sanity_libri/); metrics stay in git
  hf-cache/        ← Hugging Face model cache, mounted as HF_HOME on each VM
```
