"""shared/io.py: any rate/channels → 16 kHz mono float32, active-RMS loudness target, peak limit, optional trim."""

import io
from math import ceil

import numpy as np
import pytest
import soundfile as sf

import shared.io as sio
from conftest import synth_voice, write_csv, write_wav


def _sine(f, dur, sr, amp=0.1, phase=0.3):
    t = np.arange(int(round(dur * sr))) / sr
    return (amp * np.sin(2 * np.pi * f * t + phase)).astype(np.float32)


def _dbfs_rms(x):
    return 20 * np.log10(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 24000, 44100, 48000])
@pytest.mark.parametrize("channels", [1, 2])
def test_load_audio_any_rate_and_channels_to_16k_mono(tmp_path, sr, channels):
    x = _sine(1000.0, 1.0, sr)
    data = np.stack([x] * channels, axis=1) if channels > 1 else x
    p = write_wav(tmp_path / "in.wav", data, sr=sr, subtype="FLOAT")
    y = sio.load_audio(str(p), normalize=False)
    assert y.dtype == np.float32 and y.ndim == 1
    assert len(y) == ceil(len(x) * sio.SR / sr)            # resample_poly output length
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    peak_hz = np.argmax(spec) * sio.SR / len(y)
    assert abs(peak_hz - 1000.0) <= 2.0                     # the tone stays at 1 kHz


def test_mono_is_mean_of_channels(tmp_path):
    x = _sine(440.0, 0.5, 16000, amp=0.4)
    p = write_wav(tmp_path / "st.wav", np.stack([x, np.zeros_like(x)], axis=1), subtype="FLOAT")
    y = sio.load_audio(str(p), normalize=False)
    np.testing.assert_allclose(y, 0.5 * x, atol=1e-6)


def test_file_like_input(tmp_path):
    buf = io.BytesIO()
    sf.write(buf, _sine(300.0, 0.5, 48000), 48000, format="WAV")
    buf.seek(0)
    y = sio.load_audio(buf, normalize=False)
    assert len(y) == 8000


def test_loudness_target_is_active_rms(tmp_path):
    # quiet tone (-46 dBFS RMS) followed by digital silence: only the active part counts
    x = np.concatenate([_sine(220.0, 1.0, 16000, amp=0.007), np.zeros(16000, np.float32)])
    y = sio.load_audio(str(write_wav(tmp_path / "q.wav", x, subtype="FLOAT")))
    assert _dbfs_rms(y[:16000]) == pytest.approx(sio.TARGET_DBFS, abs=0.1)
    assert _dbfs_rms(y) < sio.TARGET_DBFS - 2.5               # whole-file RMS is lower (silence half)
    assert np.all(y[16400:] == 0)                              # silence stays silence


def test_peak_limit(tmp_path):
    x = np.zeros(16000, np.float32)
    x[::400] = 1.0                                             # one click per frame: RMS -26 dB, crest factor 20
    y = sio.load_audio(str(write_wav(tmp_path / "c.wav", x, subtype="FLOAT")))
    assert np.abs(y).max() == pytest.approx(sio.PEAK, abs=1e-6)  # gain to -25 dBFS would clip → limited


def test_normalize_false_keeps_values(tmp_path):
    x = synth_voice(1, 1.0)
    y = sio.load_audio(str(write_wav(tmp_path / "v.wav", x, subtype="FLOAT")), normalize=False)
    np.testing.assert_array_equal(y, x)


def test_all_zero_input_no_nan(tmp_path):
    y = sio.load_audio(str(write_wav(tmp_path / "z.wav", np.zeros(8000, np.float32))))
    assert np.all(y == 0) and not np.isnan(y).any()


def test_trim_only_when_asked_and_keeps_the_speech(tmp_path):
    tone = _sine(200.0, 1.0, 16000, amp=0.3)
    x = np.concatenate([np.zeros(8000, np.float32), tone, np.zeros(8000, np.float32)])
    p = write_wav(tmp_path / "t.wav", x, subtype="FLOAT")
    assert len(sio.load_audio(str(p), normalize=False)) == len(x)          # default: no trim
    y = sio.load_audio(str(p), normalize=False, trim=True)
    margin = int(0.05 * sio.SR)
    assert len(tone) <= len(y) <= len(tone) + 2 * (margin + sio.FRAME)
    assert np.sum(y.astype(np.float64) ** 2) == pytest.approx(np.sum(tone.astype(np.float64) ** 2), rel=1e-6)


def test_trim_noop_without_silence():
    x = synth_voice(2, 1.0)
    assert len(sio.trim_silence(x)) == len(x)


def test_save_audio_pcm16_16k_clipped(tmp_path):
    p = tmp_path / "sub" / "o.wav"
    sio.save_audio(p, np.array([0.0, 0.5, 1.7, -3.0], np.float32))
    info = sf.info(str(p))
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    y, _ = sf.read(str(p), dtype="float32")
    assert y.max() <= 1.0 and y.min() >= -1.0 and y[1] == pytest.approx(0.5, abs=1e-4)


def test_read_manifest_names_and_paths(tmp_path, monkeypatch):
    rows = [{"utt_id": "a", "speaker": "s", "gender": "male", "dataset": "x", "text": "t", "path": "data/a.wav"}]
    write_csv(tmp_path / "sets" / "foo.csv", rows)
    write_csv(tmp_path / "sets" / "bar" / "utts.csv", rows)
    monkeypatch.setattr(sio, "SETS", tmp_path / "sets")
    assert sio.read_manifest("foo") == rows
    assert sio.read_manifest("bar") == rows                    # 'bar' → bar/utts.csv
    assert sio.read_manifest(tmp_path / "sets" / "foo.csv") == rows
    assert sio.abspath("data/a.wav") == sio.REPO / "data/a.wav"
