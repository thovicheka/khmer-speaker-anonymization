"""Pure scoring functions (numpy only): EER, speaker-level bootstrap CI, Khmer CER normalization."""

from __future__ import annotations

import re
import unicodedata

import numpy as np


# ------------------------------------------------------------------ EER

def eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Equal error rate in %. labels: 1 = target (same speaker), 0 = non-target.

    Threshold sweep over all scores; EER is interpolated linearly where FNR and FPR cross.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n_t, n_n = labels.sum(), (1 - labels).sum()
    if n_t == 0 or n_n == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")      # accept from the highest score down
    lab = labels[order]
    tp = np.concatenate([[0], np.cumsum(lab)])
    fp = np.concatenate([[0], np.cumsum(1 - lab)])
    fnr = 1 - tp / n_t       # decreasing
    fpr = fp / n_n           # increasing
    d = fnr - fpr
    i = np.where(d <= 0)[0][0]          # first point where FPR >= FNR
    if i == 0:
        return float(100 * fpr[0])
    # linear interpolation between point i-1 (d>0) and i (d<=0)
    w = d[i - 1] / (d[i - 1] - d[i])
    e = fnr[i - 1] + w * (fnr[i] - fnr[i - 1])
    return float(100 * e)


def bootstrap_eer_ci(scores, labels, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """95% CI of the EER by resampling *speakers* (the trial speaker of each trial) with replacement.

    Speaker-level resampling is more conservative than trial-level resampling, because trials of the
    same speaker are correlated. With ~40 test speakers this is the honest uncertainty.
    """
    scores, labels, groups = map(np.asarray, (scores, labels, groups))
    uniq = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in pick])
        v = eer(scores[idx], labels[idx])
        if not np.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [round(float(lo), 2), round(float(hi), 2)]


# ------------------------------------------------------------------ CER

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_KHMER_DIGITS = {ord("០") + i: str(i) for i in range(10)}
# Khmer punctuation (khan ។, bariyoosan ៕, colon ៖, ៘ ៙ ៚) + general punctuation/symbols.
# NOT removed: ៗ (lek too, U+17D7, repetition mark) because it stands for a repeated word.
_PUNCT = re.compile(r"[។៕៖៘៙៚]|[^\wក-៿᧠-᧿]", re.UNICODE)


def normalize_khmer(text: str) -> str:
    """Space- and punctuation-insensitive form used for CER (same convention as the
    Qwen3-ASR-0.6B-Khmer model card: CER computed without spaces, punctuation removed)."""
    t = unicodedata.normalize("NFC", str(text)).translate(_ZERO_WIDTH).translate(_KHMER_DIGITS)
    t = _PUNCT.sub("", t)
    return re.sub(r"\s+", "", t).lower()


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance on Unicode code points."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def corpus_cer(refs: list[str], hyps: list[str]) -> float:
    """Corpus (micro-averaged) CER in %: total edits / total reference characters."""
    edits = sum(edit_distance(normalize_khmer(r), normalize_khmer(h)) for r, h in zip(refs, hyps))
    n = sum(len(normalize_khmer(r)) for r in refs)
    return 100.0 * edits / max(n, 1)
