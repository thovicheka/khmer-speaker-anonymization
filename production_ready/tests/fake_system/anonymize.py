"""Stand-in system for tests: no models. Inverts and halves the signal; can fail or hang on request."""

import time

import soundfile as sf


def anonymize(in_wav, out_wav, mode="ok", **_):
    x, sr = sf.read(in_wav, dtype="float32")
    if mode == "fail":
        raise ValueError("fake failure with a secret transcript that must not leak")
    if mode == "hang":
        time.sleep(30)
    if mode == "no_output":
        return {}
    sf.write(out_wav, -0.5 * x, sr, subtype="PCM_16")
    return {"note": "fake"}
