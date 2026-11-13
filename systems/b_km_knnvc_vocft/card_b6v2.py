"""B6 v2: write results/b_km_knnvc_vocft_v2/system.json after the shared.batch run (exploratory follow-up of B6). Uses systems/b_common/card.py
read-only (adds this card at runtime; card.py itself is not edited) + the Colab report for the vocoder facts.

    python3 systems/b_km_knnvc_vocft/card_b6v2.py
"""

import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SID = "b_km_knnvc_vocft_v2"
VOC = REPO / "data" / "b_agent" / "vocft_v2"
sys.path.insert(0, str(REPO / "systems" / "b_common"))
import card  # noqa: E402


def main():
    rep = json.loads((VOC / "finetune_report.json").read_text())
    if rep.get("best_step") == 0:
        sys.exit("best_step = 0: the released vocoder was best on validation, so B6 = B1 (pre-registered: not run)")
    ck = VOC / "best_g.pt"
    card.CARDS[SID] = dict(
        name="kNN-VC (Khmer pool + vocoder fine-tuned on 20.5 h of Khmer, 66 voices) [B6 v2, exploratory]", family="voice-conversion",
        how_it_works="Same as kNN-VC with the Khmer pool, but the last step, the neural vocoder that turns speech "
                     "features back into sound, was trained further on 20.5 hours of Khmer: the 17 pool voices (as B6) "
                     "plus 49 speakers of the automatically checked YouTube dataset.",
        khmer_adaptation="Prematched HiFi-GAN vocoder fine-tuned on Khmer prematched WavLM-Large layer-6 features of "
                         "the 17 DDD target-pool speakers (as B6, 4.77 h) + Tier A clips of 49 train-split speakers of "
                         "scraped_auto_v1 (15.75 h; never evaluation speakers). Pool, k = 4 and target choice "
                         "are identical to b_km_knnvc_kmpool.",
        baseline="b_km_knnvc_vocft (B6: same everything, vocoder fine-tuned on the 17 pool voices only); B1 b_km_knnvc_kmpool",
        source=card.KNNVC,
        license="MIT (kNN-VC code + released weights), CC-BY-SA-4.0 (DDD speech); public YouTube speech used for fine-tuning only (research use; see scraping/AUTO_DATASET_CARD.md)",
        params={**card.KNNVC_COMMON, "target_pool": card.DDD_POOL,
                "target_selection": "random speaker per utterance (any gender), seeded with sha256(utt_id), as B1",
                "vocoder": f"prematched HiFi-GAN fine-tuned on Khmer: {rep.get('steps_done')} updates, "
                           f"checkpoint chosen at step {rep.get('best_step')} by validation mel-L1 "
                           f"({rep.get('val_mel_l1_step0')} at step 0 → {rep.get('best_val_mel_l1')})",
                "vocoder_init_discriminators": rep.get("init_discriminators"),
                "vocoder_data": rep.get("data")},
        entrypoint="systems/b_km_knnvc_vocft/anonymize.py:anonymize",
        run_params={"checkpoint": "data/b_agent/vocft_v2/best_g.pt"})
    # KSA_DEVICE_TESTED: where shared.batch ran (colab_b6_eval.ipynb sets it); card.py's default is the old Mac.
    dev = os.environ.get("KSA_DEVICE_TESTED")
    card.write(SID, extra={**({"device_tested": dev} if dev else {}),
                           "vocoder_sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
                           "vocoder_training_device": rep.get("gpu"), "vocoder_report": "data/b_agent/vocft_v2/finetune_report.json"})


if __name__ == "__main__":
    main()
