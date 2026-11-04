"""Keep AI (text-to-speech) voices out of the dataset.

    python -m scraping.synthetic build             # make voice prints of the known Khmer TTS voices (needs internet once)
    python -m scraping.synthetic check             # which speakers / channels sound like a TTS voice (changes nothing)
    python -m scraping.synthetic check --apply     # ... and reject them (speakers verified=0, channels 'rejected')

Why (2026-11-05): many Khmer YouTube channels (movie recaps, Chinese-drama retellings, story and news channels) are
narrated by a free TTS voice, not a person. Such a voice is not a speaker: it would teach the attacker and the
anonymizers the wrong thing. We make our own samples of the TTS voices that Khmer channels can use for free and
compare their ECAPA voice prints with every channel's voice print:

  * Microsoft Edge / Azure neural voices km-KH-SreymomNeural (female) and km-KH-PisethNeural (male), each at
    normal, +25 % and +50 % speed and with the pitch moved -15 / 0 / +15 Hz (channels often speed voices up);
  * Google Translate's Khmer voice (gTTS), normal and slow;
  * Meta's open MMS-TTS Khmer model (facebook/mms-tts-khm).

Measured on the Kali box 2026-11-05 on the 92 channels probed so far: 15 matched a TTS voice at cosine 0.89-0.96, all
the others were below 0.75 (two different real people reach up to 0.73 with each other). The cut-off
SCRAPE_AI_VOICE_SIM (default 0.80) sits in that empty gap. One of the 15 had been added as speaker S0015.

What this does NOT catch: voices we cannot make samples of (paid voices, CapCut, ElevenLabs, voice clones of a
real person). Two other rules help there: a channel whose name says AI / TTS is skipped without listening, and
find_sources already rejects a voice that is the same as another channel's (one TTS voice is used by many channels).
The last check is a teammate listening during review (review.py).
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402

REF_DIR = config.DATA_DIR / "tts_refs"
REF_FILE = REF_DIR / "refs.npz"
# Our own neutral sentences (cooking, a folk-tale opening, weather, school, a story line, a channel outro).
TEXTS = [
    "សួស្តី ថ្ងៃនេះយើងនឹងនិយាយអំពីរបៀបធ្វើម្ហូបខ្មែរដ៏ឆ្ងាញ់មួយមុខ។",
    "កាលពីព្រេងនាយ មានក្មេងប្រុសម្នាក់រស់នៅក្នុងភូមិតូចមួយជិតមាត់ទន្លេ។",
    "អាកាសធាតុនៅរាជធានីភ្នំពេញថ្ងៃនេះ មានពពកច្រើន និងអាចមានភ្លៀងធ្លាក់នៅពេលល្ងាច។",
    "សិស្សានុសិស្សទាំងអស់ត្រូវរៀនសូត្រឲ្យបានល្អ ដើម្បីអនាគតរបស់ខ្លួន។",
    "បន្ទាប់ពីគាត់បានឃើញរឿងនោះ គាត់ក៏សម្រេចចិត្តចាកចេញពីផ្ទះនៅពេលយប់។",
    "សូមអរគុណដែលបានទស្សនា កុំភ្លេចចុចជាវប៉ុស្តិ៍របស់យើង ដើម្បីទទួលបានវីដេអូថ្មីៗ។",
]
EDGE_VOICES = ("km-KH-SreymomNeural", "km-KH-PisethNeural")
RATES = ("+0%", "+25%", "+50%")
PITCHES = ("-15Hz", "+0Hz", "+15Hz")
# a channel name that says it is AI / text-to-speech ("AI" as its own word, so "Thai" or "Kaidi" do not count)
_AI_NAME = re.compile(r"(?<![A-Za-z])(AI|A\.I\.|TTS)(?![A-Za-z])|text[ -]?to[ -]?speech|សំឡេង\s*AI", re.I)


def ai_name(channel: str | None) -> bool:
    return bool(channel and _AI_NAME.search(channel))


# ------------------------------------------------------------------ build the reference voice prints

async def _edge_all(out: Path) -> None:
    import edge_tts
    jobs = []
    for v in EDGE_VOICES:
        for r in RATES:
            for p in PITCHES:
                for i, t in enumerate(TEXTS):
                    f = out / f"edge-{v.split('-')[2]}_{r}_{p}__{i}.mp3"
                    if not f.exists():
                        jobs.append(edge_tts.Communicate(t, v, rate=r, pitch=p).save(str(f)))
    for k in range(0, len(jobs), 12):                    # a few at a time, to be polite to the service
        await asyncio.gather(*jobs[k:k + 12])


def _google(out: Path) -> None:
    import gtts
    for slow in (False, True):
        for i, t in enumerate(TEXTS):
            f = out / f"google_{'slow' if slow else 'normal'}__{i}.mp3"
            if not f.exists():
                gtts.gTTS(t, lang="km", slow=slow).save(str(f))


def _mms(out: Path) -> None:
    import soundfile as sf
    import torch
    from transformers import AutoTokenizer, VitsModel
    model = VitsModel.from_pretrained("facebook/mms-tts-khm")
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-khm")
    for i, t in enumerate(TEXTS):
        f = out / f"mms-khm__{i}.wav"
        if not f.exists():
            with torch.no_grad():
                w = model(**tok(t, return_tensors="pt")).waveform[0].numpy()
            sf.write(f, w, model.config.sampling_rate)


def build() -> Path:
    """Make the TTS samples (kept in DATA_DIR/tts_refs, never in git) and save one voice print per voice setting."""
    import librosa
    from scraping.segment import embed
    config.use_cpus()
    REF_DIR.mkdir(parents=True, exist_ok=True)
    for name, make in (("Edge", lambda: asyncio.run(_edge_all(REF_DIR))), ("Google", lambda: _google(REF_DIR)),
                       ("MMS", lambda: _mms(REF_DIR))):
        try:
            make()
        except Exception as e:  # noqa: BLE001  one service down must not stop the others
            print(f"{name} TTS samples failed: {e}")
    groups: dict[str, list[np.ndarray]] = {}
    for f in sorted(REF_DIR.glob("*__*.*")):
        if f.suffix in (".mp3", ".wav"):
            groups.setdefault(f.stem.split("__")[0], []).append(librosa.load(f, sr=16000)[0])
    if not groups:
        sys.exit("no TTS samples could be made (internet?)")
    names = sorted(groups)
    vecs = []
    for n in names:
        c = embed(groups[n]).mean(axis=0)
        vecs.append(c / np.linalg.norm(c))
    np.savez(REF_FILE, names=np.array(names), vecs=np.stack(vecs).astype(np.float32))
    print(f"saved {len(names)} TTS voice prints to {REF_FILE}")
    refs.cache_clear()
    return REF_FILE


@lru_cache(maxsize=1)
def refs() -> tuple[list[str], np.ndarray]:
    if not REF_FILE.exists():
        build()
    z = np.load(REF_FILE)
    return [str(n) for n in z["names"]], z["vecs"]


def match(centroid: np.ndarray) -> tuple[float, str]:
    """Highest cosine between this voice print and any known TTS voice, and that voice's name."""
    names, vecs = refs()
    c = np.asarray(centroid, np.float32)
    s = vecs @ (c / np.linalg.norm(c))
    k = int(np.argmax(s))
    return float(s[k]), names[k]


def is_ai(centroid: np.ndarray | None) -> str | None:
    """A reason string when the voice print matches a TTS voice, else None."""
    if centroid is None:
        return None
    score, name = match(centroid)
    return f"AI voice: sounds like TTS {name} (cosine {score:.2f})" if score >= config.AI_VOICE_SIM else None


# ------------------------------------------------------------------ check what we already have

def check(con, apply: bool) -> list[tuple[str, str]]:
    found = []
    for r in con.execute("SELECT speaker_id, centroid, verified FROM speakers WHERE centroid IS NOT NULL").fetchall():
        why = is_ai(np.frombuffer(r["centroid"], np.float32))
        if why:
            found.append((r["speaker_id"], why))
            if apply:                          # also overwrites an older reason (e.g. "too short"), so the file says why
                cur = con.execute("UPDATE speakers SET verified=0, verified_by='auto', "
                                  "verified_at=strftime('%Y-%m-%dT%H:%M:%SZ','now'), review_note=? "
                                  "WHERE speaker_id=? AND COALESCE(review_note,'') NOT LIKE 'AI voice%'",
                                  (why, r["speaker_id"]))
                if cur.rowcount:
                    db.say(con, "find", f"rejected: {why}", r["speaker_id"])
    for r in con.execute("SELECT channel_id, channel, centroid FROM candidates WHERE status='accepted'").fetchall():
        why = "AI voice: channel name says AI/TTS" if ai_name(r["channel"]) else \
            is_ai(np.frombuffer(r["centroid"], np.float32) if r["centroid"] else None)
        if why:
            found.append((r["channel"], why))
            if apply:
                con.execute("UPDATE candidates SET status='rejected', reason=? WHERE channel_id=?", (why, r["channel_id"]))
                db.say(con, "find", f"channel {r['channel']}: {why}")
    return found


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    c = sub.add_parser("check")
    c.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        build()
        return
    with db.connect() as con:
        found = check(con, a.apply)
    for who, why in found:
        print(f"{who}: {why}")
    print(f"{len(found)} AI voices found" + ("" if a.apply else " (nothing changed; add --apply to reject them)"))


if __name__ == "__main__":
    main()
