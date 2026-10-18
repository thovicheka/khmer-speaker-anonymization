"""Exit 0 if every given system's results/<id>/metrics.json has a semi-informed EER (E1 scored it), else 1.

Used by after_slot.sh (DONE_CMD) so an AGENT-A slot fires only after AGENT-E's E1 run for those systems has finished
(LEAD 2026-10-08 10:05: ⑦ A11 after the E1 remainder = B4 x3 + b_km_private_knnvc_enpred).
  python3 systems/a_common/semi_done.py b_km_sslsas_kmpool b_en_sslsas ...
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for sid in sys.argv[1:]:
    try:
        if json.loads((REPO / "results" / sid / "metrics.json").read_text()).get("eer_semi") is None:
            sys.exit(1)
    except (OSError, ValueError):
        sys.exit(1)
sys.exit(0)
