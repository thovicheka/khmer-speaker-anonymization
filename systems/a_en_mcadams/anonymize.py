"""a_en_mcadams: VoicePrivacy 2024 baseline B2 (McAdams coefficient), run as released.

Algorithm code below (`anonym_v2`) is copied verbatim from the official VPC 2024 repository:
  https://github.com/Voice-Privacy-Challenge/Voice-Privacy-Challenge-2024
  anonymization/modules/mcadams/anonymise_dir_mcadams_rand_seed.py  (GPL-3.0;
  authors: Patino, Todisco, Bachhav, Evans, EURECOM; modified by N.T.)
Settings follow configs/anon_mcadams.yaml: LPC order 20, 20 ms window, 10 ms shift, McAdams
coefficient drawn uniformly from [0.5, 0.9] per utterance (`anon_level_utt` for libri_dev/test).

Only change vs. the official pipeline (TASKS.md §2 rule: I/O only): the official script draws all
coefficients from one RNG seeded with hash("VPC2024") in wav.scp order, so an utterance's
coefficient depends on which other files are in the set. Here each utterance gets its own RNG
seeded with hash(utt_id), so the output for a clip is the same in every set and in the live demo.
"""

import sys
from pathlib import Path

import librosa
import librosa.core.spectrum
import numpy as np
import scipy
import scipy.signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a_common.runner import audio_seed, load_16k_mono, stable_seed, write_16k  # noqa: E402

# configs/anon_mcadams.yaml (VPC 2024)
VPC_B2 = {"n_coeffs": 20, "mc_coeff_min": 0.5, "mc_coeff_max": 0.9,
          "winLengthinms": 20, "shiftLengthinms": 10}


# ---------------------------------------------------------------- official VPC 2024 code (verbatim)

def anonym_v2(freq, samples, winLengthinms=20, shiftLengthinms=10, lp_order=20, mcadams=0.8):
    """anonymized_data = anonym_v2(freq, samples,
                                    winLengthinms=20, shiftLengthinms=10, lp_order=20, mcadams=0.8)

    input
    -----
      freq:              sampling frequency (Hz), scalar
      samples:           input waveform data,     np.array float32, (N, )
      winLengthinms:     analysis window length (ms), default 20ms
      shiftLengthinms:   analysis window shift (ms), default 10ms
      lp_order:          order of linear prediction analysis, default 20
      mcadams:           value of McAdam coef, default 0.8

    output
    ------
      anonymized_data:   anonymized data, np.array float32, (N, )
    """

    # to prevent numerical issue
    eps = np.finfo(np.float32).eps
    samples = samples + eps

    # short-time analysis parameters
    winlen = np.floor(winLengthinms * 0.001 * freq).astype(int)
    shift = np.floor(shiftLengthinms * 0.001 * freq).astype(int)
    length_sig = len(samples)

    # fft processing parameters
    NFFT = 2 ** (np.ceil((np.log2(winlen)))).astype(int)

    # anaysis and synth window which satisfies the constraint
    wPR = np.hanning(winlen)
    K = np.sum(wPR) / shift
    win = np.sqrt(wPR / K)
    Nframes = 1 + np.floor((length_sig - winlen) / shift).astype(int) # nr of complete frames

    # framing
    frames = librosa.util.frame(samples, frame_length=winlen, hop_length=shift).T

    # windowing
    windowed_frames = frames * win

    # number of frames
    nframe = windowed_frames.shape[0]

    # LP analysis on all frames
    lpc_coefs = librosa.core.lpc(windowed_frames + eps, order=lp_order, axis=1)

    # get Poles for LP AR transfer function
    # tf2zpk only accepts a single transfunction function,
    # we have to create a list
    ar_poles = np.array([scipy.signal.tf2zpk(np.array([1]), x)[1] for x in lpc_coefs])

    def _mcadam_angle(poles, mcadams):
        """new_angles = _mcadam_angle(poles, mcadams)
        Adjust the angle of imaginary poles

        poles: np.array, pole of AR function, (n, )
        mcadams: scalar, value of mcadams
        new_angles: np.array, (n, )
        """
        old_angles = np.angle(poles)
        # buffer to save
        new_angles = np.zeros_like(old_angles) + old_angles

        # real poles
        real_idx = ~np.isreal(poles)

        # imaginary with positive angle
        neg_idx = np.bitwise_and(real_idx, old_angles < 0.0)
        # imaginary with negative angle
        pos_idx = np.bitwise_and(real_idx, old_angles > 0.0)
        #
        new_angles[neg_idx] = -((-np.angle(poles[neg_idx])) ** mcadams)
        # conjugate pair
        new_angles[pos_idx] = np.angle(poles[pos_idx]) ** mcadams

        # no need to constrain the range of the angle
        # new_angles[np.where(new_angles >= np.pi)] = np.pi
        # new_angles[np.where(new_angles <= 0)] = 0

        return new_angles

    def _new_poles(old_poles, new_angles):
        """new_poles = _new_poles(old_poles, new_angles)
        create new poles using amplitude of original pole and new angle

        old_poles: np.array, pole of AR function, (n, )
        new_angles: np.array, (n, )
        """
        new_poles = np.zeros_like(old_poles)
        #new_poles[idx] = np.abs(old_poles[idx]) * np.exp(1j * new_angles[idx])
        #new_poles[idx+1] = np.abs(old_poles[idx] + 1) * np.exp(-1j * new_angles[idx])
        new_poles = np.abs(old_poles) * np.exp(1j * new_angles)
        return new_poles

    def _lpc_ana_syn(old_lpc_coef, new_lpc_coef, data):
        """new_data = _lpc_ana_syn(old_lpc_coef, new_lpc_coef, data)
        get excitation using old LPC, synthesize using new LPC coef

        old_lpc_coef: np.array, old LPC coef, (p, )
        new_lpc_coef: np.array, new LPC coef, (p, )
        data: np.array, data to be analyzed / synthesized (N, )
        """
        res = scipy.signal.lfilter(old_lpc_coef, np.array(1), data)
        return scipy.signal.lfilter(np.array([1]), new_lpc_coef, res)

    pole_new_angles = _mcadam_angle(ar_poles, mcadams)
    poles_new = _new_poles(ar_poles, pole_new_angles)

    # reconstruct frame using new LPC coef
    recon_frames = [_lpc_ana_syn(lpc_coefs[x], np.real(np.poly(poles_new[x])), windowed_frames[x]) for x in np.arange(nframe)]
    recon_frames = np.stack(recon_frames, axis=0) * win

    # overlap-add
    anonymized_data = np.zeros_like(samples)
    librosa.core.spectrum.__overlap_add(anonymized_data, recon_frames.T, shift)

    # convert to int16
    #anonymized_data = (anonymized_data / np.max(np.abs(anonymized_data)) * (np.iinfo(np.int16).max - 1)).astype(np.int16)
    return anonymized_data


# ---------------------------------------------------------------- plug-in interface (TASKS.md §1.1)

def pick_coefficient(utt_id=None, wav=None):
    """VPC 2024 B2 utterance-level coefficient ~ U(0.5, 0.9), seeded per utterance."""
    seed = stable_seed(utt_id) if utt_id else audio_seed(wav)
    return float(np.random.default_rng(seed).uniform(VPC_B2["mc_coeff_min"], VPC_B2["mc_coeff_max"]))


def anonymize(in_wav: str, out_wav: str, mcadams: float = None, utt_id: str = None,
              item: dict = None, **_) -> dict:
    """Anonymize one file. mcadams=None draws the coefficient like VPC 2024 B2 (per utterance)."""
    utt_id = utt_id or (item or {}).get("utt_id")
    wav = load_16k_mono(in_wav).astype(np.float64)
    coef = mcadams if mcadams is not None else pick_coefficient(utt_id, wav)
    out = anonym_v2(16000, wav, VPC_B2["winLengthinms"], VPC_B2["shiftLengthinms"],
                    VPC_B2["n_coeffs"], coef)
    write_16k(out_wav, out)
    return {"mcadams": round(coef, 4)}
