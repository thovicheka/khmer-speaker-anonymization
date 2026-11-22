"""Hands-on demo: anonymize real Khmer speech and measure how much identity leaks.

What it does
  1. Downloads Khmer clips from OpenSLR SLR42 (HF mirror djsamseng/openslr-khmer-tts-asr):
       - speaker A and speaker B: "people we want to protect"
       - speaker T: ~5 min of speech used as the kNN-VC target pool (the "new voice")
  2. Anonymizes A's and B's clips with two systems:
       - McAdams  : signal processing (VoicePrivacy baseline B2), no training, language independent
       - kNN-VC   : WavLM features + nearest-neighbour matching against speaker T + HiFi-GAN vocoder
  3. Plays the attacker: ECAPA-TDNN speaker embeddings (SpeechBrain, VoxCeleb) + cosine similarity.
       If anonymization works, anonymized(A) should no longer match A's original voice.
  4. Writes notebooks/examples/first_week_demo/outputs/index.html: listen to originals vs. anonymized versions side by side.

Run (from repo root):
  .venv/bin/python notebooks/examples/first_week_demo/khmer_anonymization_demo.py
Then open notebooks/examples/first_week_demo/outputs/index.html in a browser.

Note: 2-3 clips per speaker give an illustration, not an EER. The real evaluation uses
hundreds of trials (see research/02_requirements_analysis.md).
"""

import argparse
import html
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import scipy.signal
import soundfile as sf
import torch

DATASET = "djsamseng/openslr-khmer-tts-asr"
ROWS_API = "https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length=100"
N_ROWS = 2906
SR = 16000
OUT = Path(__file__).parent / "outputs"


# ---------------------------------------------------------------- data

def fetch(url, retries=5):
    """GET with retries: the HF datasets-server occasionally returns 5xx."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            if attempt == retries - 1:
                raise
            print(f"  retrying after {e} ...")
            time.sleep(2 ** attempt)


def index_dataset():
    """Return {speaker_id: [(filename, audio_url, khmer_text), ...]} for the whole mirror."""
    by_spk = {}
    for off in range(0, N_ROWS, 100):
        rows = json.loads(fetch(ROWS_API.format(ds=DATASET, off=off)))["rows"]
        for row in rows:
            x = row["row"]
            spk = x["filename"].split("_")[1]
            by_spk.setdefault(spk, []).append((x["filename"], x["audio"][0]["src"], x["khmer"]))
    return by_spk


def download(url, path):
    """Download one clip, resample to 16 kHz mono, trim silence, peak-normalize."""
    data, sr = sf.read(io.BytesIO(fetch(url)), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = librosa.resample(data, orig_sr=sr, target_sr=SR)
    data, _ = librosa.effects.trim(data, top_db=35)
    data = 0.9 * data / (np.abs(data).max() + 1e-9)
    sf.write(path, data, SR)
    return data


# ---------------------------------------------------------------- anonymizers

def mcadams(sig, sr=SR, alpha=0.8, winlen=0.02, shift=0.01, lp_order=20):
    """McAdams-coefficient anonymization (VoicePrivacy baseline B2).

    Frame-wise LPC; the angle phi of every complex pole becomes phi**alpha, which moves the
    formants (vocal-tract resonances) and so changes the perceived speaker. No training data.
    """
    eps = np.finfo(np.float32).eps
    sig = sig.astype(np.float64) + eps
    winlen, shift = int(winlen * sr), int(shift * sr)
    win = np.sqrt(np.hanning(winlen) / (np.hanning(winlen).sum() / shift))
    n_frames = 1 + (len(sig) - winlen) // shift
    out = np.zeros(len(sig))
    for m in range(n_frames):
        idx = np.arange(m * shift, m * shift + winlen)
        frame = sig[idx] * win
        a = librosa.lpc(frame + eps, order=lp_order)
        poles = np.roots(a)
        # one pole of each complex-conjugate pair (positive imaginary part)
        cplx = np.where(np.imag(poles) > 0)[0]
        new_poles = poles.copy()
        for k in cplx:
            ang = np.clip(np.angle(poles[k]) ** alpha, 0, np.pi)
            new_poles[k] = np.abs(poles[k]) * np.exp(1j * ang)
            conj = np.argmin(np.abs(poles - np.conj(poles[k])))
            new_poles[conj] = np.abs(poles[conj]) * np.exp(-1j * ang)
        a_new = np.real(np.poly(new_poles))
        residual = scipy.signal.lfilter(a, [1.0], frame)
        out[idx] += scipy.signal.lfilter([1.0], a_new, residual) * win
    return (0.9 * out / (np.abs(out).max() + 1e-9)).astype(np.float32)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", nargs=2, default=["7548", "3154"], help="speakers to protect")
    ap.add_argument("--target", default="6753", help="speaker used as kNN-VC target pool")
    ap.add_argument("--clips", type=int, default=3, help="clips per protected speaker (1st = enrollment)")
    ap.add_argument("--pool-clips", type=int, default=100, help="target-pool clips (~5 min)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = "cpu"  # small demo; CPU is reliable on Apple Silicon

    print("Indexing Khmer dataset ...")
    by_spk = index_dataset()

    print("Downloading clips ...")
    clips = {}  # spk -> [(name, wav, text)]
    for spk in args.speakers:
        clips[spk] = []
        for fname, url, text in by_spk[spk][: args.clips]:
            p = OUT / f"orig_{Path(fname).stem}.wav"
            clips[spk].append((p.name, download(url, p), text))
    pool_dir = OUT / "target_pool"
    pool_dir.mkdir(exist_ok=True)
    pool_paths = []
    for fname, url, _ in by_spk[args.target][: args.pool_clips]:
        p = pool_dir / f"{Path(fname).stem}.wav"
        download(url, p)
        pool_paths.append(str(p))
    pool_sec = sum(sf.info(p).duration for p in pool_paths)
    print(f"Target pool: speaker {args.target}, {len(pool_paths)} clips, {pool_sec / 60:.1f} min")

    print("Loading kNN-VC (first run downloads WavLM-Large + HiFi-GAN, ~1.3 GB) ...")
    knn_vc = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True,
                            pretrained=True, device=device)
    matching_set = knn_vc.get_matching_set(pool_paths)

    print("Loading ECAPA-TDNN attacker ...")
    from speechbrain.inference.speaker import EncoderClassifier
    ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                           savedir=str(Path.home() / ".cache/speechbrain_ecapa"))

    def emb(wav):
        with torch.no_grad():
            e = ecapa.encode_batch(torch.from_numpy(wav).unsqueeze(0)).squeeze()
        return torch.nn.functional.normalize(e, dim=0)

    def cos(e1, e2):
        return float((e1 * e2).sum())

    target_emb = emb(np.concatenate([sf.read(p, dtype="float32")[0] for p in pool_paths[:5]]))

    rows, results = [], []
    for spk in args.speakers:
        enroll_name, enroll_wav, _ = clips[spk][0]
        enroll_emb = emb(enroll_wav)
        for name, wav, text in clips[spk][1:]:
            stem = name.removeprefix("orig_").removesuffix(".wav")
            mc = mcadams(wav)
            sf.write(OUT / f"mcadams_{stem}.wav", mc, SR)
            query = knn_vc.get_features(str(OUT / name))
            kv = knn_vc.match(query, matching_set, topk=4).cpu().numpy()
            sf.write(OUT / f"knnvc_{stem}.wav", kv, SR)

            r = {
                "speaker": spk, "clip": stem, "text": text,
                "orig": cos(enroll_emb, emb(wav)),
                "mcadams": cos(enroll_emb, emb(mc)),
                "knnvc": cos(enroll_emb, emb(kv)),
                "knnvc_vs_target": cos(target_emb, emb(kv)),
            }
            results.append(r)
            rows.append((r, name, f"mcadams_{stem}.wav", f"knnvc_{stem}.wav", enroll_name))

    # impostor reference: different real speakers
    a, b = args.speakers
    impostor = cos(emb(clips[a][0][1]), emb(clips[b][0][1]))

    print("\nECAPA cosine similarity to the speaker's own enrollment clip (higher = more recognizable):")
    print(f"{'speaker/clip':<22}{'original':>10}{'McAdams':>10}{'kNN-VC':>10}{'kNN-VC→T':>11}")
    for r in results:
        print(f"{r['speaker'] + '/' + r['clip'][-6:]:<22}{r['orig']:>10.3f}{r['mcadams']:>10.3f}"
              f"{r['knnvc']:>10.3f}{r['knnvc_vs_target']:>11.3f}")
    print(f"Different real speakers ({a} vs {b}): {impostor:.3f}")

    write_html(rows, impostor, args, pool_sec)
    (OUT / "results.json").write_text(json.dumps({"results": results, "impostor": impostor},
                                                 ensure_ascii=False, indent=2))
    print(f"\nOpen {OUT / 'index.html'} in your browser to listen.")


def write_html(rows, impostor, args, pool_sec):
    def verdict(s, own):
        # Judge against the data itself, not a fixed threshold: how far has the score moved from
        # "same person" (original) toward "a stranger" (different real speaker)?
        leak = (s - impostor) / max(own - impostor, 1e-6)
        if leak <= 0.15:
            return f"✅ like a stranger (leakage {max(leak, 0):.0%})"
        if leak <= 0.5:
            return f"⚠️ partly recognizable (leakage {leak:.0%})"
        return f"❌ still recognized (leakage {leak:.0%})"

    body = []
    for r, orig, mc, kv, enroll in rows:
        body.append(f"""
<section>
  <h3>Speaker {r['speaker']} · {html.escape(r['clip'])}</h3>
  <p class="km">{html.escape(r['text'])}</p>
  <table>
    <tr><th>Version</th><th>Audio</th><th>Similarity to own voice</th><th>Attacker verdict</th></tr>
    <tr><td>Enrollment (attacker's reference)</td><td><audio controls src="{enroll}"></audio></td><td>—</td><td>—</td></tr>
    <tr><td>Original</td><td><audio controls src="{orig}"></audio></td><td>{r['orig']:.3f}</td><td>same person (reference)</td></tr>
    <tr><td>McAdams (signal processing)</td><td><audio controls src="{mc}"></audio></td><td>{r['mcadams']:.3f}</td><td>{verdict(r['mcadams'], r['orig'])}</td></tr>
    <tr><td>kNN-VC (neural, target pool = speaker {args.target})</td><td><audio controls src="{kv}"></audio></td><td>{r['knnvc']:.3f}</td><td>{verdict(r['knnvc'], r['orig'])}</td></tr>
  </table>
  <p class="small">kNN-VC output similarity to the target voice {args.target}: {r['knnvc_vs_target']:.3f}</p>
</section>""")
    page = f"""<!doctype html><meta charset="utf-8"><title>Khmer anonymization demo</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #ccc;padding:.4rem;text-align:left}}
audio{{height:32px}} .km{{font-size:1.2rem}} .small{{color:#555;font-size:.9rem}}
section{{margin-bottom:2rem}}
</style>
<h1>Khmer voice anonymization: hands-on demo</h1>
<p>Data: OpenSLR SLR42 (Khmer, CC-BY-SA-4.0). Attacker: ECAPA-TDNN (SpeechBrain, VoxCeleb), cosine similarity.
Reference points: the <em>original</em> clip vs. its own speaker = "same person"; two <em>different</em> real speakers
score {impostor:.3f} = "stranger". <b>Leakage</b> = how much of the gap between the two the anonymized clip still keeps
(0% = sounds like a stranger to the attacker, 100% = no protection).
kNN-VC target pool: speaker {args.target}, {pool_sec / 60:.1f} min.</p>
<p>Listen for: (1) does it still sound like the same person? (2) can you still understand every Khmer word?
(3) does it sound natural? These are exactly the three axes of the project: privacy, intelligibility, naturalness.</p>
{''.join(body)}
<p class="small">Illustration only: a few clips, one attacker level (ignorant/lazy). The real evaluation uses hundreds of
trials, three attacker levels, CER with Khmer ASR, and a listening test.</p>"""
    (OUT / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
