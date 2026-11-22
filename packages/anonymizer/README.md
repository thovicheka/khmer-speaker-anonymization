# packages/anonymizer: the model the product uses

This folder is the **handover point** between research and the product.

- **Research** (`systems/`, `experiments/`) tries many systems. Messy is fine there.
- **This package** holds the **one** chosen system, cleaned up behind one function:

  ```python
  from anonymizer import anonymize
  out = anonymize(audio, sample_rate=16000)   # numpy float32 mono in, anonymized audio out
  ```

- **The apps** (`apps/api`, then `apps/web` and `apps/mobile` through the API) use **only** this package, never `systems/`.

## The rule
`MODEL_VERSION` names the exact system and checkpoint the product serves. Changing it is a **deliberate pull request**,
made only after the new model was evaluated with `shared/eval` and compared with the current one
(flagship rule of 2026-10-08: semi-informed EER ≥ 30 %, then the lowest CER). A new experiment can never change the
product by accident.

## Status (2026-11-22)
Empty on purpose: the folder and the rule come first. Next steps (each one an issue):
1. Fill in `MODEL_VERSION` with the B6 checkpoint location on R2 (models owner).
2. Move the inference code of `b_km_knnvc_vocft` here: load WavLM + target pool + the fine-tuned vocoder once, then `anonymize()`.
3. Tests: the model loads, and the output has the right length and sample rate.
4. Switch `apps/api` from running `systems/<id>/anonymize.py` to calling this package.
