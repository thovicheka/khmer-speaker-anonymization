"""shared/eval/scoring.py: EER (in %), speaker-level bootstrap CI, Khmer CER normalization."""

import numpy as np
import pytest

from shared.eval.scoring import bootstrap_eer_ci, corpus_cer, edit_distance, eer, normalize_khmer


def _lab(t, n):
    return np.r_[np.ones(len(t)), np.zeros(len(n))].astype(int), np.r_[t, n]


# ------------------------------------------------------------------ EER

def test_eer_perfect_separation_is_zero():
    lab, s = _lab([0.9, 0.8, 0.7], [0.3, 0.2, 0.1, 0.0])
    assert eer(s, lab) == 0.0


def test_eer_reversed_is_hundred():
    lab, s = _lab([0.1, 0.2], [0.8, 0.9, 0.95])
    assert eer(s, lab) == pytest.approx(100.0)


def test_eer_hand_computed_25_percent():
    # Sorted: .9T .7N .6T .4T .3N .2N .1N. Between .6 and .4 → FNR 1/3, FPR 1/4; between .4 and .3 → FNR 0,
    # FPR 1/4. FPR is flat at 1/4 while FNR falls through it, so the crossing is at 25 %.
    lab, s = _lab([0.9, 0.6, 0.4], [0.7, 0.3, 0.2, 0.1])
    assert eer(s, lab) == pytest.approx(25.0)


def test_eer_hand_computed_exact_crossing_50_percent():
    # .8T .6N .4T .2N: threshold between .6 and .4 → FNR = FPR = 1/2
    lab, s = _lab([0.8, 0.4], [0.6, 0.2])
    assert eer(s, lab) == pytest.approx(50.0)


def test_eer_same_distribution_is_about_50():
    rng = np.random.default_rng(0)
    lab, s = _lab(rng.normal(size=4000), rng.normal(size=4000))
    assert eer(s, lab) == pytest.approx(50.0, abs=2.0)


def test_eer_known_gaussian_value():
    # targets N(2,1), non-targets N(0,1): EER = Phi(-1) = 15.87 %
    rng = np.random.default_rng(1)
    lab, s = _lab(rng.normal(2, 1, 20000), rng.normal(0, 1, 20000))
    assert eer(s, lab) == pytest.approx(15.87, abs=0.6)


def test_eer_invariant_to_monotone_transform_and_order():
    rng = np.random.default_rng(2)
    lab, s = _lab(rng.normal(1, 1, 300), rng.normal(0, 1, 500))
    perm = rng.permutation(len(s))
    assert eer(np.exp(3 * s + 1), lab) == pytest.approx(eer(s, lab))
    assert eer(s[perm], lab[perm]) == pytest.approx(eer(s, lab))


def test_eer_nan_without_both_classes():
    assert np.isnan(eer([0.1, 0.2], [1, 1])) and np.isnan(eer([0.1, 0.2], [0, 0]))


def test_eer_tied_scores_depend_on_input_order():
    """DOCUMENTS A LIMITATION (not a requirement): tied scores are swept one trial at a time in input order,
    so an all-tied score set gives 0 or 100 instead of 50. Real cosine scores are practically never tied."""
    s = np.zeros(4)
    assert eer(s, [1, 1, 0, 0]) == pytest.approx(0.0)
    assert eer(s, [0, 0, 1, 1]) == pytest.approx(100.0)


# ------------------------------------------------------------------ bootstrap CI over speakers

def _speaker_trials(n_spk=20, seed=3):
    rng = np.random.default_rng(seed)
    s, lab, g = [], [], []
    for k in range(n_spk):
        shift = rng.normal(1.2, 0.6)            # speakers differ in how separable they are
        s += list(rng.normal(shift, 1, 10)) + list(rng.normal(0, 1, 40))
        lab += [1] * 10 + [0] * 40
        g += [f"spk{k}"] * 50
    return np.array(s), np.array(lab), np.array(g)


def test_bootstrap_ci_contains_point_estimate_and_is_percent():
    s, lab, g = _speaker_trials()
    point = eer(s, lab)
    lo, hi = bootstrap_eer_ci(s, lab, g, n_boot=300, seed=0)
    assert 0.0 <= lo <= point <= hi <= 100.0
    assert hi - lo > 1.0                          # a real interval on the percent scale, not a fraction
    assert isinstance(lo, float) and round(lo, 2) == lo


def test_bootstrap_ci_deterministic_with_seed():
    s, lab, g = _speaker_trials()
    a = bootstrap_eer_ci(s, lab, g, n_boot=200, seed=7)
    assert a == bootstrap_eer_ci(s, lab, g, n_boot=200, seed=7)
    assert a != bootstrap_eer_ci(s, lab, g, n_boot=200, seed=8)


def test_bootstrap_resamples_speakers_not_trials():
    # one speaker only: every speaker-level resample is the full set → zero-width CI at the point estimate
    s, lab, g = _speaker_trials(n_spk=1)
    point = round(eer(s, lab), 2)
    assert bootstrap_eer_ci(s, lab, g, n_boot=50, seed=0) == [point, point]


# ------------------------------------------------------------------ CER

def test_normalize_khmer_spaces_punct_digits_zero_width():
    assert normalize_khmer("ខ្ញុំ ទៅ ផ្សារ។") == normalize_khmer("ខ្ញុំទៅផ្សារ")
    assert normalize_khmer("ក​ខ") == "កខ"
    assert normalize_khmer("៥ ឆ្នាំ") == "5ឆ្នាំ"
    assert "ៗ" in normalize_khmer("ក្មេងៗ")          # lek too is a word, not punctuation
    assert normalize_khmer("Hello, World!") == "helloworld"


def test_edit_distance_known_values():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3 and edit_distance("abc", "") == 3
    assert edit_distance("ab", "ba") == edit_distance("ba", "ab") == 2


def test_corpus_cer_micro_average_in_percent():
    assert corpus_cer(["កខគ"], ["កខគ"]) == 0.0
    assert corpus_cer(["abcd"], ["abxd"]) == pytest.approx(25.0)
    assert corpus_cer(["ab", "cdef"], ["ab", "cxef"]) == pytest.approx(100 / 6)   # 1 edit / 6 ref chars
    assert corpus_cer(["ab cd"], [""]) == pytest.approx(100.0)
    assert corpus_cer(["ab"], ["abxyz"]) == pytest.approx(150.0)                 # insertions can exceed 100
