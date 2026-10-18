"""Identity 'system' used for the reference row results/original/ (no anonymization)."""

import shutil


def anonymize(in_wav: str, out_wav: str) -> None:
    shutil.copyfile(in_wav, out_wav)
