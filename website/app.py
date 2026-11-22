"""Khmer Speaker Anonymization: listen to, compare, rank and try speaker-anonymization systems on Khmer speech.

The site reads ONLY results/* (TASKS.md §1); live demos import the system's own entrypoint (live.py).
With no real results yet it falls back to website/mock_results/ and shows a banner.

    .venvs/website/bin/python website/app.py                      # http://127.0.0.1:7860
    RESULTS_DIR=website/build/synthetic_results .venvs/website/bin/python website/app.py
"""

from __future__ import annotations

import html
import json
import os
import re
import threading
import time
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

import live
import loader
from loader import METRICS, TRACK_LABEL

# Khmer UI strings in one place so a native speaker can check them. [verify] wording with the team.
KM = {
    "title": "ឯកជនភាពសំឡេងខ្មែរ",
    "listen": "ស្តាប់ និងប្រៀបធៀប",        # "listen and compare"
    "leaderboard": "តារាងលទ្ធផល",          # "results table"
    "systems": "ប្រព័ន្ធ",                  # "systems"
    "try": "សាកល្បងជាមួយសំឡេងរបស់អ្នក",    # "try with your voice"
    "about": "អំពីគម្រោង",                  # "about the project"
}

TRACK_STYLE = {  # colour + marker shape, so tracks differ by more than colour alone
    "REF": ("#6b7280", "star"),
    "A": ("#2563eb", "circle"),
    "B": ("#ea580c", "diamond"),
    "?": ("#7c3aed", "square"),
}
TRACK_SHORT = {"REF": "Reference", "A": "Track A", "B": "Track B", "?": "Other"}
ATTACKERS = {
    "Lazy-informed": "eer_lazy",
    "Ignorant": "eer_ignorant",
    "Semi-informed": "eer_semi",
}
ATTACKER_NAME = {v: k.lower() for k, v in ATTACKERS.items()}
STATUS_COLOR = {"done": "#16a34a", "running": "#2563eb", "planned": "#6b7280", "failed": "#dc2626"}

# Datasets whose clips may appear on the site (redistribution allowed). build_space.py refuses others.
DATASETS = {
    "slr42": ("OpenSLR SLR42: multi-speaker Khmer TTS data", "Google", "CC BY-SA 4.0",
              "https://www.openslr.org/42/"),
    "iany": ("iAny Khmer Voice", "E-KHMER Technology Co., Ltd and 79 community contributors", "CC BY-SA 4.0",
             "https://huggingface.co/datasets/sengtha/iany-khmer-voice"),
}
# Every dataset the site uses anywhere, so each tab can link to it: key → (name, URL, license, use on this site).
# DATASETS above stays the stricter list (audio we may redistribute); this one is only for links.
DATA_LINKS = {
    "slr42": ("OpenSLR 42 (Khmer)", "https://www.openslr.org/42/", "CC BY-SA 4.0",
              "Khmer test speakers: demo clips, evaluation set, listening test (read via the HF mirror "
              "[djsamseng/openslr-khmer-tts-asr](https://huggingface.co/datasets/djsamseng/openslr-khmer-tts-asr))"),
    "iany": ("iAny Khmer Voice", "https://huggingface.co/datasets/sengtha/iany-khmer-voice", "CC BY-SA 4.0",
             "Khmer test speakers (adults only): demo clips, evaluation set, listening test"),
    "ddd": ("DDD Khmer speech dataset", "https://huggingface.co/datasets/Digital-Divide-Data/khmer-speech-dataset",
            "CC BY-SA 4.0", "Khmer target voices (Track B pools) and Khmer predictor training. Never used for CER: "
            "the Khmer recognizer was trained on it"),
    "librispeech": ("LibriSpeech", "https://www.openslr.org/12/", "CC BY 4.0",
                    "English target voices of some Track A systems, semi-informed attacker training "
                    "(train-clean-100), English pipeline check (dev-clean)"),
    "libritts": ("LibriTTS", "https://www.openslr.org/60/", "CC BY 4.0", "English target voices / pools of some Track A systems"),
    "voxceleb": ("VoxCeleb", "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/", "CC BY 4.0",
                 "Training data of the ECAPA-TDNN attacker"),
}
DATA_PATTERNS = {   # how each dataset is named in system.json params (matched case-insensitively)
    "slr42": r"slr\s?42", "iany": r"iany", "ddd": r"\bddd\b|digital-divide-data",
    "librispeech": r"librispeech", "libritts": r"libritts|libri_tts", "voxceleb": r"voxceleb",
}
EVAL_DATA = ("slr42", "iany")   # shared/sets/eval_v1 + demo_v1 (shared/sets/README.md)


def data_link(key: str, html_out=False) -> str:
    """One dataset as a clickable link (Markdown, or HTML for the system cards); unknown keys stay plain text."""
    if key not in DATA_LINKS:
        return esc(key) if html_out else key
    name, url, *_ = DATA_LINKS[key]
    return link(url, name) if html_out else f"[{name}]({url})"


def data_links(keys, html_out=False) -> str:
    return " · ".join(data_link(k, html_out) for k in keys)


def datasets_in(text: str) -> list[str]:
    """Keys of DATA_LINKS named in `text`, in DATA_LINKS order."""
    return [k for k, pat in DATA_PATTERNS.items() if re.search(pat, text, re.IGNORECASE)]


def system_datasets(s) -> list[str]:
    """Datasets a system uses, read from its card: name, how_it_works and params (not notes / khmer_adaptation,
    which also name data a system does NOT use, e.g. "instead of 40 English LibriSpeech speakers")."""
    if s.track == "REF":
        return list(EVAL_DATA)
    c = s.card
    return datasets_in(" ".join([str(c.get("name") or ""), str(c.get("how_it_works") or ""),
                                 json.dumps(c.get("params") or {}, ensure_ascii=False)]))


EVAL_DATA_MD = (f"Khmer test speakers come from {data_links(EVAL_DATA)}. "
                f"The attacker (ECAPA-TDNN) was trained on {data_link('voxceleb')}; the semi-informed attacker is "
                f"retrained on anonymized {data_link('librispeech')} train-clean-100. "
                f"{data_link('ddd')} is used only inside Track B systems (target voices, predictor training), never "
                "for CER (the Khmer recognizer was trained on it). All datasets: About tab.")

EVAL_MODELS = [
    ("Attacker: ECAPA-TDNN (SpeechBrain, VoxCeleb)", "Apache-2.0", "https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb"),
    ("Khmer ASR for CER: Qwen3-ASR-0.6B-Khmer", "Apache-2.0", "https://huggingface.co/seanghay/Qwen3-ASR-0.6B-Khmer"),
    ("Naturalness: UTMOSv2", "MIT", "https://github.com/sarulab-speech/UTMOSv2"),
]

CSS = """
.km, .km * { font-family: 'Noto Sans Khmer', system-ui, sans-serif; }
.km-text, .km-text p { font-size: 1.4rem !important; line-height: 2.2rem !important; }
.banner { border-left: 4px solid #d97706; background: rgba(217,119,6,.12); padding: .6rem .9rem; border-radius: 6px; }
.note { border-left: 4px solid #2563eb; background: rgba(37,99,235,.10); padding: .6rem .9rem; border-radius: 6px; }
.sim { font-size: .95rem; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }
.card { border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 14px 16px;
        background: var(--background-fill-secondary); overflow-wrap: anywhere; }
.card h3 { margin: 0 0 4px; font-size: 1.05rem; }
.card code { font-size: .8rem; }
.card p { margin: 8px 0; font-size: .92rem; line-height: 1.45; }
.card table { font-size: .82rem; width: 100%; }
.card td { padding: 2px 6px 2px 0; vertical-align: top; border: none; }
.card details { margin-top: 6px; font-size: .88rem; }
.card summary { cursor: pointer; }
.badge { display: inline-block; font-size: .75rem; padding: 1px 8px; border-radius: 999px; margin: 2px 4px 2px 0;
         border: 1px solid currentColor; }
.kpis { display: flex; gap: 14px; flex-wrap: wrap; font-size: .85rem; margin: 6px 0; }
.kpis b { font-size: 1rem; }
/* W7 listening test: no playback-speed button (speed changes pitch and naturalness ratings) */
.lt-audio button.playback { display: none !important; }
/* Markdown tables (How to read, sanity check, About): Gradio lets cells break anywhere, which squeezes columns on
   phones until words split ("hig her"); break between words only */
.md table th, .md table td { overflow-wrap: break-word !important; word-break: normal !important; }
.md table a { overflow-wrap: anywhere !important; }   /* long link texts may still break, so a column can shrink */
@media (max-width: 600px) { .md table th, .md table td { padding: 6px 7px !important; } }
/* Leaderboard: column widths are set in leaderboard(); header words stay whole (else a narrow column wraps letter by
   letter and the header row grows to ~250 px) */
.lb-table th, .lb-table th * { overflow-wrap: normal !important; word-break: normal !important; }
/* ... and the System column stays visible while the metrics scroll sideways (Gradio 6.29 stores pinned_columns but
   draws no sticky column; these are its own cell classes) */
.lb-table .body-cell.first-column, .lb-table th.first-column { position: sticky; left: 0; z-index: 3;
  box-shadow: 1px 0 0 var(--border-color-primary); }
.lb-table .body-cell.first-column { background: inherit; }
.lb-table th.first-column { background: var(--background-fill-primary); }
/* Phones: the scatter is too narrow for 9+ point labels (tap a point for its name) and the line notes cover points;
   the note under the plot explains the lines. The "no data yet" message (an annotation on an empty plot) stays. */
@media (max-width: 600px) {
  .js-plotly-plot:has(.scatterlayer .trace) g.annotation { display: none; }
  .js-plotly-plot g.shape-label { display: none; }
}
"""
HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Khmer:wght@400;600&display=swap" rel="stylesheet">')

DATA = loader.load()
ABOUT_MD_PATH = Path(__file__).with_name("about.md")
ABOUT_MD = ABOUT_MD_PATH.read_text(encoding="utf-8")


# ------------------------------------------------------------------ helpers

def fmt(x, digits=1):
    return "—" if x is None else f"{x:.{digits}f}"


def esc(x) -> str:
    return html.escape(str(x)) if x is not None else ""


def link(url, text=None) -> str:
    """Clickable only for http(s) URLs; anything else (repo paths) is shown as code."""
    if not url:
        return ""
    u = str(url)
    if u.startswith(("http://", "https://")):
        return f'<a href="{esc(u)}" target="_blank" rel="noopener">{esc(text or u)}</a>'
    return f"<code>{esc(u)}</code>"


URL_RE = re.compile(r"https?://[^\s<>()\[\]\"']+")


def source_links(src) -> list[tuple[str, str]]:
    """[(label, url)] from system.json `source`. A value may hold several URLs and notes
    ("https://a + https://b", "https://x (MMS)"): each URL becomes its own link ("code", "code 2")."""
    out = []
    for k, v in (src.items() if isinstance(src, dict) else []):
        urls = [u.rstrip(".,;") for u in URL_RE.findall(str(v or ""))]
        out += [(k if i == 0 else f"{k} {i + 1}", u) for i, u in enumerate(urls)]
    return out


def banner_md(data: loader.Data) -> str:
    if not data.is_mock:
        return ""
    synthetic = any("SYNTHETIC" in s.name for s in data.systems)
    what = ("<b>SYNTHETIC test data.</b> These numbers are random and exist only to test the layout. Not a result."
            if synthetic else
            "<b>Preview with mock data.</b> Audio and similarities come from a 4-clip local demo (2 SLR42 speakers). "
            "EER/CER/UTMOS are empty because the evaluation hasn't run yet.")
    return f'<div class="banner">⚠️ {what}</div>'


def clip_label(c: dict, data: loader.Data) -> str:
    n = data.n_outputs(c["utt_id"])
    bits = [c["utt_id"], f"{n} system{'s' if n != 1 else ''}"]
    if c.get("speaker"):
        bits.append(f"speaker {c['speaker']}")
    if c.get("gender"):
        bits.append(c["gender"])
    if c.get("text"):
        t = c["text"]
        bits.append(t if len(t) <= 40 else t[:40] + "…")
    return " · ".join(bits)


def reference_levels(data: loader.Data):
    """(stranger similarity, (min, max) same-speaker similarity of the original clips) or Nones."""
    ref = data.reference
    if ref is None or ref.metrics.get("demo_similarity_against") != "enrollment":
        return None, None
    stranger = loader._num(ref.metrics.get("demo_stranger_similarity"))
    own = [v for v in (ref.similarity(c["utt_id"]) for c in data.clips) if v is not None]
    return stranger, ((min(own), max(own)) if own else None)


def verdict(sim, clip_id, data: loader.Data) -> str:
    """Plain-language reading of one similarity score, as in notebooks/examples/first_week_demo/outputs/index.html.

    Only possible when similarity is measured against an enrollment clip and the reference
    gives both the original's score ("same person") and a stranger score ("someone else").
    """
    ref = data.reference
    if sim is None or ref is None or ref.metrics.get("demo_similarity_against") != "enrollment":
        return ""
    own = ref.similarity(clip_id)
    stranger = loader._num(ref.metrics.get("demo_stranger_similarity"))
    if own is None or stranger is None or own - stranger < 1e-6:
        return ""
    leak = (sim - stranger) / (own - stranger)
    if leak <= 0.15:
        return f"✅ sounds like a stranger to the attacker (leakage {max(leak, 0):.0%})"
    if leak <= 0.5:
        return f"⚠️ partly recognizable (leakage {leak:.0%})"
    return f"❌ still recognized (leakage {leak:.0%})"


# ------------------------------------------------------------------ W1: listen & compare

def render_listen(clip_id: str, data: loader.Data):
    clip = data.clip(clip_id)
    meta = " · ".join(x for x in [
        f"Speaker **{clip['speaker']}**" if clip.get("speaker") else "",
        clip.get("gender", ""), data_link(clip.get("dataset", "").lower()) if clip.get("dataset") else "",
        f"`{clip_id}`",
    ] if x)
    gr.Markdown(meta)
    if clip.get("text"):
        gr.Markdown(clip["text"], elem_classes=["km", "km-text"])

    against = (data.reference.metrics.get("demo_similarity_against") if data.reference else None) or "same_utterance"
    against_txt = ("the speaker's own voice (the attacker's reference recordings of this speaker)"
                   if against == "enrollment" else "the original version of this clip")

    for track in ("REF", "A", "B", "?"):
        group = [s for s in data.systems if s.track == track]
        if track == "REF" and not group:
            # No results/original/ yet: still play the source clip from demo_v1.csv.
            group = [loader.System(id=loader.REFERENCE_ID, dir=data.results_dir / loader.REFERENCE_ID,
                                   card={"name": "Original (no anonymization)"})]
        if not group:
            continue
        gr.Markdown(f"### {TRACK_LABEL[track]}")
        with gr.Row(equal_height=False):
            for s in group:
                with gr.Column(min_width=260):
                    path = data.original_audio(clip_id) if track == "REF" else s.audio(clip_id)
                    if path:
                        gr.Audio(value=str(path), label=s.name, type="filepath", interactive=False,
                                 buttons=["download"], key=f"a-{s.id}-{clip_id}")
                    else:
                        why = "system failed, see its notes" if s.status == "failed" else "no output for this clip yet"
                        gr.Markdown(f"**{s.name}**  \n_({why})_")
                    sim = s.similarity(clip_id)
                    if sim is not None:
                        label = "same speaker (reference)" if s.track == "REF" else verdict(sim, clip_id, data)
                        gr.Markdown(f"Speaker similarity: **{sim:.3f}**  \n{label}", elem_classes=["sim"])

    if data.n_outputs(clip_id) == 0:
        gr.Markdown("_No anonymized output for this clip yet. Systems appear here once they have run on "
                    "`shared/sets/demo_v1.csv`._")
    stranger, _ = reference_levels(data)
    stranger_txt = (f" Two *different* people score about **{stranger:.2f}** on average." if stranger is not None else "")
    gr.Markdown(
        f"*Speaker similarity* = how close an automatic speaker-recognition model (ECAPA-TDNN) thinks this "
        f"output is to {against_txt}. **Lower = the voice is better hidden.**{stranger_txt} "
        "Listen for three things: does it still sound like the same person? Can you understand every Khmer word? "
        "Does it sound natural?"
    )


# ------------------------------------------------------------------ W2: leaderboard

# Leaderboard columns in display order, with widths in px. Metrics come right after the name so EER (all attackers),
# CER and UTMOS fit on a laptop screen; on phones the System column stays pinned while the rest scrolls sideways.
# Without fixed widths Gradio sizes columns from their content: an all-"—" column wraps its header letter by letter.
# Phone (390 px): System 165 + one EER column 155 fill the screen; an EER value with its CI stays on one line.
LB_WIDTHS = {"System": 165, "ID": 200, **{label: 155 if key.startswith("eer") else 80 for key, label, _ in METRICS},
             "RTF": 70, "Track": 70, "Status": 100, "Demo similarity (mean)": 110, "Speakers": 95, "Trials": 75}


def leaderboard_df(data: loader.Data, sort_key: str | None) -> pd.DataFrame:
    rows = []
    for s in data.systems:
        row = {"System": s.name, "ID": s.id}
        for key, label, _ in METRICS:
            v = s.metric(key)
            ci = s.ci(key)
            row[label] = fmt(v, 2 if key in ("utmos", "rho_f0") else 1) + (
                f" [{ci[0]:.1f}–{ci[1]:.1f}]" if ci and v is not None else "")
        row["RTF"] = fmt(loader._num(s.card.get("rtf")), 2)
        row["Track"] = "Ref" if s.track == "REF" else s.track
        row["Status"] = s.status
        row["Demo similarity (mean)"] = fmt(s.mean_similarity(), 3)
        row["Speakers"] = fmt(s.metric("n_speakers"), 0)
        row["Trials"] = fmt(s.metric("n_trials"), 0)
        row["_sort"] = s.metric(sort_key) if sort_key else None
        row["_ref"] = s.track == "REF"
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=list(LB_WIDTHS))
    if sort_key:
        direction = next((d for k, _, d in METRICS if k == sort_key), +1)
        # Reference first, then best → worst on the chosen metric, missing values last.
        df["_missing"] = df["_sort"].isna()
        df["_val"] = df["_sort"].fillna(0) * -direction
        df = df.sort_values(["_ref", "_missing", "_val"], ascending=[False, True, True], kind="stable")
    else:
        df = df.sort_values("_ref", ascending=False, kind="stable")
    return df.drop(columns=[c for c in df.columns if c.startswith("_")]).reset_index(drop=True)


Y_MAX = 55
PLOT_W, PLOT_H = 1000.0, 430.0   # approximate plot area in px on desktop; the label layout is computed for this
LABEL_SPOTS = {"top center": (0, 1), "bottom center": (0, -1), "middle right": (1, 0), "middle left": (-1, 0),
               "top right": (1, 1), "top left": (-1, 1), "bottom right": (1, -1), "bottom left": (-1, -1)}
FAR_RADII = (45, 75, 110, 150)   # px; labels this far away get a leader line to their point


def _overlap(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _label_box(sid, cx, cy):
    w, h = 6.3 * len(sid) + 4, 14
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def label_positions(points, x_max, y_max=Y_MAX, w_px=PLOT_W, h_px=PLOT_H, reserved=()):
    """Greedy label placement for the scatter: {id: (dx_px, dy_px, leader_line)} offsets from the point (y up).

    points = [(id, x, y, ci or None)] in data units. Each label tries 8 spots right next to its point, then spots
    further out (FAR_RADII, 16 directions) that get a leader line. Cost = overlap (px²) with markers, error bars,
    earlier labels and reserved boxes + a small distance penalty + leader lines crossing other things; the cheapest
    spot wins, so a label moves away from its point only when the space next to it is taken.
    """
    import math
    sx, sy = w_px / x_max, h_px / y_max
    obstacles = list(reserved)
    for _, x, y, ci in points:
        obstacles.append((x * sx - 8, y * sy - 8, x * sx + 8, y * sy + 8))              # marker
        if ci:
            obstacles.append((x * sx - 2, ci[0] * sy, x * sx + 2, ci[1] * sy))          # error bar
    out = {}
    for sid, x, y, _ in sorted(points, key=lambda p: (-p[2], p[1])):
        px, py = x * sx, y * sy
        w, h = 6.3 * len(sid) + 4, 14
        cands = [(dx * (w / 2 + 8), dy * (h / 2 + 8), False) for dx, dy in LABEL_SPOTS.values()]
        cands += [(r * math.cos(a) + math.copysign(w / 2, math.cos(a)) * (abs(math.cos(a)) > 0.3),
                   r * math.sin(a), True)
                  for r in FAR_RADII for a in (i * math.pi / 8 for i in range(16))]
        best = None
        for dx, dy, far in cands:
            box = _label_box(sid, px + dx, py + dy)
            cost = sum(_overlap(box, o) for o in obstacles)
            if box[0] < 0 or box[2] > w_px or box[1] < 0 or box[3] > h_px:
                cost += 1e6                                                              # off the plot
            if far:
                cost += 30 + 0.4 * math.hypot(dx, dy)
                for t in (0.35, 0.55, 0.75):                                             # leader line crossings
                    qx, qy = px + t * dx, py + t * dy
                    cost += 60 * sum(o[0] <= qx <= o[2] and o[1] <= qy <= o[3] for o in obstacles)
            if best is None or cost < best[0]:
                best = (cost, (dx, dy, far), box)
            if cost == 0:
                break
        out[sid] = best[1]
        obstacles.append(best[2])
    return out


def scatter(data: loader.Data, eer_key: str) -> go.Figure:
    fig = go.Figure()
    pts_all = [(s, s.metric("cer"), s.metric(eer_key), s.ci(eer_key)) for s in data.systems
               if s.metric("cer") is not None and s.metric(eer_key) is not None]
    # Broken axis: a system whose CER is far beyond the others (A4 Private kNN-VC: 114%) would squeeze everyone
    # else into a corner. Such points sit at the right edge as ▶ with their true CER in the label and hover.
    cers = sorted(p[1] for p in pts_all if p[0].track != "REF")
    cut = max(60.0, 2.5 * cers[(len(cers) - 1) // 2]) if cers else float("inf")   # lower median
    inside = [p[1] for p in pts_all if p[1] <= cut]
    x_max = max(inside + [10.0]) * 1.08 + 2
    if any(p[1] > cut for p in pts_all):
        x_max = max(inside + [10.0]) * 1.15 + 6
    # (system, x drawn, y, ci, true CER, off-scale, label)
    plotted = [(s, min(x, x_max * 0.975), y, ci, x, x > cut, s.id + (f" → CER {x:.0f}%" if x > cut else ""))
               for s, x, y, ci in pts_all]
    # Notes on the reference lines sit where they collide least; the label placer keeps clear of them.
    sx, sy = PLOT_W / x_max, PLOT_H / Y_MAX
    ref = data.reference
    ref_cer = ref.metric("cer") if ref else None
    # "50% = ..." sits above its line in the centre, or at the left / right end if fewer markers + error bars are there
    marks = [(x * sx - 8, y * sy - 8, x * sx + 8, y * sy + 8) for _, x, y, *_ in plotted]
    marks += [(x * sx - 2, ci[0] * sy, x * sx + 2, ci[1] * sy) for _, x, _, ci, *_ in plotted if ci]
    spans = {"middle": (335, 665), "start": (5, 335), "end": (PLOT_W - 335, PLOT_W - 5)}
    note_pos = min(spans, key=lambda k: sum(_overlap((spans[k][0], 50 * sy, spans[k][1], 50 * sy + 18), m) > 0
                                            for m in marks))
    reserved = [(spans[note_pos][0], 50 * sy, spans[note_pos][1], 50 * sy + 18)]
    if ref_cer is not None:
        reserved.append((ref_cer * sx, Y_MAX * sy - 18, ref_cer * sx + 95, Y_MAX * sy))   # "original CER", top
        reserved.append((ref_cer * sx - 2, 0, ref_cer * sx + 2, PLOT_H))                 # its dotted line
    reserved.append((0, 50 * sy - 2, PLOT_W, 50 * sy + 2))         # the 50% line: a label on it looks struck through
    spots =label_positions([(p[6], p[1], p[2], p[3]) for p in plotted], x_max, reserved=reserved)
    for track in ("REF", "A", "B", "?"):
        pts = [p for p in plotted if p[0].track == track]
        if not pts:
            continue
        color, symbol = TRACK_STYLE[track]
        fig.add_trace(go.Scatter(
            x=[p[1] for p in pts], y=[p[2] for p in pts], mode="markers",
            name=TRACK_LABEL[track], text=[p[0].id for p in pts],   # ids kept in the data; drawn as annotations
            marker=dict(color=color, symbol=["triangle-right" if p[5] else symbol for p in pts],
                        size=15 if track == "REF" else 12, line=dict(width=1, color="white")),
            error_y=dict(type="data", symmetric=False, color=color, thickness=1,
                         array=[(p[3][1] - p[2]) if p[3] else 0 for p in pts],
                         arrayminus=[(p[2] - p[3][0]) if p[3] else 0 for p in pts]),
            customdata=[[fmt(p[0].metric("utmos"), 2), p[0].name, p[4],
                         " (off the scale, drawn at the edge)" if p[5] else ""] for p in pts],
            hovertemplate="<b>%{customdata[1]}</b><br>CER %{customdata[2]:.1f}%%{customdata[3]}<br>EER %{y:.1f}%"
                          "<br>UTMOS %{customdata[0]}<extra></extra>",
        ))
    # Line notes are shape labels, not annotations: annotations are only point labels (hidden on phones by CSS).
    fig.add_hline(y=50, line_dash="dot", line_color="#9ca3af",
                  label=dict(text="50% = attacker is guessing (ideal privacy)", textposition=note_pos,
                             yanchor="bottom", font=dict(size=12, color="#888888")))
    if ref_cer is not None and plotted:
        fig.add_vline(x=ref_cer, line_dash="dot", line_color="#9ca3af",
                      label=dict(text="original CER", textposition="end", textangle=0, xanchor="left",
                                 font=dict(size=12, color="#888888")))
    for s, x, y, *_, label in plotted:
        dx, dy, far = spots[label]
        fig.add_annotation(x=x, y=y, text=label, font=dict(size=11), showarrow=far, arrowhead=0, arrowwidth=0.7,
                           arrowcolor="#9ca3af", standoff=7, ax=dx if far else 0, ay=-dy if far else 0,
                           xshift=0 if far else dx, yshift=0 if far else dy)
    if not fig.data:
        who = ATTACKER_NAME.get(eer_key, eer_key)
        msg = (f"No system has a {who} EER yet." if not any(s.metric(eer_key) is not None for s in data.systems)
               else "No system has both EER and CER yet.") + "<br>The plot fills in once the evaluation has run."
        fig.add_annotation(text=msg,
                           showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper", font=dict(size=14))
    grid = "rgba(128,128,128,0.25)"
    fig.update_layout(
        xaxis=dict(title="CER (%) — lower = content kept", range=[0, x_max], gridcolor=grid, zeroline=False),
        yaxis=dict(title=f"EER (%), {eer_key.removeprefix('eer_')} attacker — higher = more private",
                   range=[0, Y_MAX], gridcolor=grid, zeroline=False),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#888888"),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        margin=dict(l=60, r=20, t=20, b=20), height=560,
    )
    return fig


def scatter_note(data: loader.Data, eer_key: str) -> str:
    """What the plot shows, and which systems are not in it and why (incomplete results are normal, not errors)."""
    who = ATTACKER_NAME.get(eer_key, eer_key)
    no_metrics = [s for s in data.systems if not s.metrics]
    failed = [s.id for s in no_metrics if s.status == "failed"]
    pending = [s.id for s in no_metrics if s.pending == "evaluation"]
    running = [s.id for s in no_metrics if s.pending == "run"]
    broken = [s.id for s in no_metrics if s.id not in failed + pending + running]
    no_eer = [s.id for s in data.systems if s.metrics and s.metric(eer_key) is None]
    no_cer = [s.id for s in data.systems if s.metrics and s.metric(eer_key) is not None and s.metric("cer") is None]
    note = ("**Best = top-left**: high EER (attacker fails) and low CER (words kept). "
            "Points are labelled by system ID (see the table); hover for details. Bars = 95% CI. "
            "▶ = CER beyond the axis, drawn at the right edge (true value in the label). Dotted lines: EER 50% = the "
            "attacker is guessing (ideal privacy); vertical = CER of the original audio.")
    if no_eer:
        why = (" The semi-informed attacker is retrained for each system, so it is evaluated later and not for "
               "every system." if eer_key == "eer_semi" else "")
        note += f"  \nNo {who} EER yet: {', '.join(no_eer)}.{why}"
    if no_cer:
        note += f"  \nNo CER: {', '.join(no_cer)}."
    if pending:
        note += f"  \nEvaluation pending: {', '.join(pending)}."
    if running:
        note += f"  \n{RUN_NOT_FINISHED}: {', '.join(running)}."
    if failed:
        note += f"  \nFailed, no numbers (see Systems): {', '.join(failed)}."
    if broken:
        note += f"  \nUnreadable results (see Data problems): {', '.join(broken)}."
    return note


HOW_TO_READ = """
**How to read this**

| Metric | Measures | Better |
|---|---|---|
| **EER** (equal error rate) | How often an automatic speaker-recognition attacker is wrong when deciding "same person or not". 50% = pure guessing | **higher** = more privacy |
| **CER** (character error rate) | Errors when a Khmer speech recognizer (Qwen3-ASR-0.6B-Khmer) transcribes the output. Characters, not words, because Khmer is written without spaces between words. Compare with the *Original* row | **lower** = content kept |
| **UTMOS** | Predicted naturalness, 1 to 5 | **higher** |
| **ρF0** | Correlation between the original and anonymized pitch contours (intonation kept) | **higher** |
| **RTF** | Compute time ÷ audio length. Below 1 = faster than real time | **lower** |

**Attackers** (VoicePrivacy Challenge definitions): *ignorant* = doesn't know anonymization happened, compares against
the real voice. *Lazy-informed* = runs the same anonymizer on their reference recordings too. *Semi-informed* = also
retrains the recognizer on anonymized speech (the strongest attacker). Values in [brackets] are 95% confidence intervals.
*Demo similarity* is an illustration from a handful of clips, not a privacy measurement.
"""


RUN_NOT_FINISHED = "Run not finished (outputs so far, no system.json yet)"


def problems_md(data: loader.Data) -> str:
    """Real file problems. A system that is still running or being evaluated has no numbers yet: listed apart."""
    pending = [s.id for s in data.systems if s.pending == "evaluation"]
    running = [s.id for s in data.systems if s.pending == "run"]
    lines = [f"- **{s.id}**: {'; '.join(s.problems)}" for s in data.systems if s.problems and not s.pending]
    out = "\n".join(lines) if lines else "No problems: every system has readable result files."
    out += f"\n\nEvaluation pending (normal while a system runs): {', '.join(pending)}." if pending else ""
    return out + (f"\n\n{RUN_NOT_FINISHED}, normal while a system runs: {', '.join(running)}." if running else "")


def sanity_md(data: loader.Data) -> str:
    """A11 (AGENT-A): the same attacker on English LibriSpeech, to check the pipeline. Kept apart from the Khmer
    leaderboard on purpose: different language, data and content metric (WER, not CER)."""
    sanity = data.sanity
    if not sanity:
        return ""
    out = ("**Not a Khmer result.** A check of the evaluation pipeline (task A11): the same attacker as on this page "
           "(ECAPA, same-gender trials) and each system's unchanged code, run on 40 English speakers from "
           f"{data_link('librispeech')} dev-clean, so the numbers can be compared with published English VoicePrivacy results. Content is measured "
           "as **WER** with an English recognizer (Whisper-small), not CER, so compare the change from the original "
           "rather than absolute values: the small number under a WER is that change (system − original, in points). "
           "EER brackets = 95% CI. "
           "Published reference numbers and the pass criteria (fixed before the run): "
           "`research/05_existing_systems_survey.md` §6.\n\n")
    if sanity["rows"]:
        # compact (CI on its own small line), so the table fits a phone without sideways scrolling
        out += "| System | EER ignorant (%) | EER lazy (%) | WER (%) |\n|---|---|---|---|\n"
        for r in sanity["rows"]:
            s = data.by_id(r["id"])
            eers = [fmt(r[k]) + (f"<br><small>[{r['ci'][k][0]:.1f}–{r['ci'][k][1]:.1f}]</small>"
                                 if r[k] is not None and r["ci"].get(k) else "") for k in ("eer_ignorant", "eer_lazy")]
            dw = (None if r["id"] == loader.REFERENCE_ID or None in (r["wer"], r["wer_original"])
                  else r["wer"] - r["wer_original"])
            out += (f"| {esc(s.name if s else r['id'])} | {eers[0]} | {eers[1]} | {fmt(r['wer'])}"
                    f"{'' if dw is None else f'<br><small>{dw:+.1f}</small>'} |\n")
    else:
        out += "_No system scored yet._\n"
    if sanity["error"]:
        out += f"\n⚠️ {esc(sanity['error'])}"
    return out


# ------------------------------------------------------------------ W3: systems

def system_card(s: loader.System, live_ok: bool | None) -> str:
    c = s.card
    color = STATUS_COLOR.get(s.status, "#6b7280")
    track_color = TRACK_STYLE[s.track][0]
    badges = [f'<span class="badge" style="color:{track_color}">{TRACK_SHORT[s.track]}</span>',
              f'<span class="badge" style="color:{color}">{esc(s.status)}</span>']
    if c.get("family") and c.get("family") != "none":
        badges.append(f'<span class="badge">{esc(c["family"])}</span>')
    if c.get("origin_language"):
        badges.append(f'<span class="badge">origin: {esc(c["origin_language"])}</span>')
    if live_ok:
        badges.append('<span class="badge" style="color:#16a34a">▶ live demo</span>')

    kpis = []
    for key, label in (("eer_lazy", "EER lazy"), ("cer", "CER"), ("utmos", "UTMOS")):
        v = s.metric(key)
        if v is not None:
            kpis.append(f"<span>{label} <b>{v:.{2 if key == 'utmos' else 1}f}{'' if key == 'utmos' else '%'}</b></span>")
    rtf = loader._num(c.get("rtf"))
    if rtf is not None and s.track != "REF":
        kpis.append(f"<span>RTF <b>{rtf:.3g}</b></span>")

    adaptation = c.get("khmer_adaptation")
    show_adapt = adaptation and (s.track == "B" or str(adaptation).strip().lower() != "none")
    src = c.get("source") if isinstance(c.get("source"), dict) else {}
    src_links = " · ".join([link(u, k) for k, u in source_links(src)] +            # repo paths: shown as code
                           [link(v) for v in src.values() if v and not URL_RE.search(str(v))])
    params = c.get("params") if isinstance(c.get("params"), dict) else {}
    ds = system_datasets(s)
    rows = [("License", esc(c.get("license"))), ("Source", src_links), ("Tested on", esc(c.get("device_tested"))),
            ("Entrypoint", link(c.get("entrypoint"))), ("Run date", esc(c.get("date_run") or ""))]
    rows += [(f"<code>{esc(k)}</code>", esc(v)) for k, v in params.items()]
    table = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows if v)
    notes = f"<details><summary>Notes</summary><p>{esc(c.get('notes'))}</p></details>" if c.get("notes") else ""
    pending = [p for p in s.problems if p == "missing metrics.json"]
    real = [] if s.pending == "run" else [p for p in s.problems if p not in pending]
    problems = (f"<p style='color:#dc2626'>⚠️ {esc('; '.join(real))}</p>" if real else "")
    if s.pending == "run":
        problems += "<p><i>⏳ Run not finished: outputs so far, no system card or metrics yet.</i></p>"
    elif pending and s.status != "failed":
        problems += "<p><i>⏳ Evaluation pending: no metrics yet.</i></p>"
    return f"""<div class="card">
<h3>{esc(s.name)}</h3><code>{esc(s.id)}</code>
<div>{''.join(badges)}</div>
{f'<div class="kpis">{"".join(kpis)}</div>' if kpis else ''}
<p>{esc(c.get('how_it_works') or 'No description yet.')}</p>
{f'<p><b>Khmer adaptation:</b> {esc(adaptation)}</p>' if show_adapt else ''}
{f'<p><b>Data:</b> {data_links(ds, html_out=True)}</p>' if ds else ''}
{problems}
<details><summary>Details</summary><table>{table}</table></details>
{notes}
</div>"""


def systems_html(data: loader.Data, which: str) -> str:
    live_by_id = {sid: ok for sid, _, ok, _ in BACKEND.listing()}
    want = {"All": None, "Reference": "REF", "Track A": "A", "Track B": "B"}[which]
    cards = [system_card(s, live_by_id.get(s.id)) for s in data.systems if want is None or s.track == want]
    if not cards:
        return "<p>No systems in this group yet.</p>"
    return f'<div class="cards">{"".join(cards)}</div>'


# ------------------------------------------------------------------ W4 / W8: try it

class InProcessBackend:
    """Public-Space mode: only `live_demo: true` systems, imported into this process (live.py)."""
    lab = False

    def __init__(self, data: loader.Data):
        # In a Space build, SPACE_BUILD.json says which live systems passed the build's smoke test;
        # the others need data that only the lab computer has.
        marker = loader.WEBSITE_DIR / loader.BUILD_MARKER
        info = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
        self.lab_only = info.get("live_excluded") or {}
        self.lives = [lv for lv in live.discover(data) if lv.system.id not in self.lab_only]
        self.names = {s.id: s.name for s in data.systems}

    def listing(self):
        """[(system_id, name, available, reason)]"""
        return ([(lv.system.id, lv.system.name, lv.ok, lv.error) for lv in self.lives] +
                [(sid, self.names.get(sid, sid), False, "runs only in the full lab (needs data that stays on the "
                  "lab computer)") for sid in self.lab_only])

    def estimate(self, system_id, seconds):
        lv = next((x for x in self.lives if x.system.id == system_id), None)
        rtf = loader._num(lv.system.card.get("rtf")) if lv else None
        return None if rtf is None else rtf * seconds + 1.0

    def busy(self):
        return ""

    def run(self, system_id, clean_in, gender=None):
        lv = next((x for x in self.lives if x.system.id == system_id), None)
        if lv is None or not lv.ok:
            raise RuntimeError("not available on this server")
        out = live._tmp_wav("anon")
        t = time.time()
        params = lv.fn(str(clean_in), str(out)) or {}
        return {"output": out, "params": params if isinstance(params, dict) else {},
                "runtime": time.time() - t, "cold": False}

    def warmup(self):
        live.warmup(self.lives)


class LabBackend:
    """Full-lab mode (W8): every local system with a venv, each in its own subprocess (lab.py)."""
    lab = True

    def __init__(self, data: loader.Data):
        import lab
        self.mod = lab
        self.lab = lab.Lab(data)

    def listing(self):
        return [(ls.system.id, ls.system.name, ls.ok, ls.reason) for ls in self.lab.systems]

    def estimate(self, system_id, seconds):
        ls = self.lab.by_id(system_id)
        return self.lab.estimate(ls, seconds) if ls and ls.ok else None

    def busy(self):
        return self.lab.busy_reason()

    def run(self, system_id, clean_in, gender=None):
        return self.lab.run(self.lab.by_id(system_id), clean_in, gender)

    def warmup(self):
        self.lab.prewarm()
        threading.Thread(target=live.ecapa, daemon=True).start()


BACKEND = InProcessBackend(DATA)   # replaced by LabBackend in __main__ when started with --lab
RUN_ALL = "__all__"

TRY_PRIVACY = """<div class="note">🔒 <b>Your recording is not kept.</b> It is processed on this computer only to produce
the anonymized versions, never saved to a dataset, never used for research, and the temporary files are deleted
automatically within about 15 minutes. Please don't record anyone without their permission.</div>"""


def similarity_md(sim, data: loader.Data) -> str:
    if sim is None:
        return "_Speaker similarity unavailable (the ECAPA model could not be loaded)._"
    stranger, own = reference_levels(data)
    lines = [f"Speaker similarity to your voice: **{sim:.2f}**"]
    if stranger is not None and own:
        if sim <= stranger + 0.05:
            lines.append("➡️ sounds like **another person** to the attacker model")
        elif sim < own[0]:
            lines.append("➡️ **between** a stranger and you: partly hidden")
        else:
            lines.append("➡️ still **close to your own voice**: not well hidden")
    return "  \n".join(lines)


def reference_note(data: loader.Data) -> str:
    stranger, own = reference_levels(data)
    bits = []
    if stranger is not None:
        bits.append(f"two **different** Khmer speakers ≈ **{stranger:.2f}** on average")
    if own:
        bits.append(f"the **same** speaker ≈ **{own[0]:.2f}–{own[1]:.2f}**")
    ref = (f"For comparison, on our Khmer test set ({data_links(EVAL_DATA)}): " + "; ".join(bits) + ". Lower = better hidden. ") if bits else ""
    return (ref + "_One clip and one model's opinion. The leaderboard uses thousands of trials and stronger attackers. "
            "Comparing the same sentence can make this score a little higher than in the test set._")


def _audio_seconds(path):
    try:
        import soundfile as sf
        return min(sf.info(path).duration, live.MAX_SECONDS)
    except Exception:
        return None


def estimate_md(audio_path, system_id) -> str:
    busy = BACKEND.busy()
    head = ("⏳ **The lab computer is busy** with another experiment. New jobs can start once it is free; "
            "try again in a few minutes.  \n") if busy else ""
    secs = _audio_seconds(audio_path) if audio_path else None
    if secs is None:
        return head + "_Record or upload audio to see the estimated time._"
    ids = [sid for sid, _, ok, _ in BACKEND.listing() if ok] if system_id == RUN_ALL else [system_id]
    ests = [BACKEND.estimate(sid, secs) for sid in ids]
    known = [e for e in ests if e is not None]
    if not known:
        return head + f"{secs:.1f} s of audio."
    total = sum(known)
    what = f"all {len(ids)} systems, one after the other" if system_id == RUN_ALL else "this system"
    return head + (f"{secs:.1f} s of audio → estimated **~{total:.0f} s** for {what}"
                   + (" (includes loading the model, first run only)" if total > 10 else "") + ".")


def try_it(audio_path, system_id, gender, data: loader.Data = DATA):
    """Generator: yields (results list, status markdown) after each system, so results appear one by one."""
    if not audio_path:
        raise gr.Error("Record or upload some Khmer speech first.")
    listing = {sid: (name, ok, why) for sid, name, ok, why in BACKEND.listing()}
    ids = [sid for sid, (_, ok, _) in listing.items() if ok] if system_id == RUN_ALL else [system_id]
    if not ids or any(sid not in listing or not listing[sid][1] for sid in ids):
        raise gr.Error("This system is not available on this computer.")
    if busy := BACKEND.busy():
        print(f"[lab] refused a job, .gpu.lock held: {busy}", flush=True)   # details for the operator only
        raise gr.Error("The lab computer is busy with another experiment. Please try again in a few minutes.")
    try:
        clean_in, seconds, cut = live.prepare_input(audio_path)
    except ValueError as e:
        raise gr.Error(str(e))
    g = gender if gender in ("female", "male") else None
    results = []
    note = f" (only the first {live.MAX_SECONDS:.0f} s were used)" if cut else ""
    for i, sid in enumerate(ids, 1):
        name = listing[sid][0]
        est = BACKEND.estimate(sid, seconds)
        yield results, f"Running {i}/{len(ids)}: **{name}**" + (f" (~{est:.0f} s)" if est else "") + "…"
        item = {"id": sid, "name": name}
        try:
            r = BACKEND.run(sid, clean_in, g)
            item.update(output=str(r["output"]), params=r["params"], runtime=r["runtime"], cold=r["cold"],
                        similarity=live.similarity(clean_in, r["output"]))
        except Exception as e:
            if type(e).__name__ == "LabBusy":
                item["error"] = "stopped: the lab computer became busy with another experiment"
                results.append(item)
                break
            item["error"] = f"{type(e).__name__}: {e}"
        results.append(item)
    done = sum(1 for r in results if "output" in r)
    yield results, f"Done: {done}/{len(ids)} system{'s' if len(ids) != 1 else ''}, {seconds:.1f} s of audio{note}."


def render_results(results, data: loader.Data = DATA):
    if not results:
        return
    with gr.Row(equal_height=False):
        for r in results:
            with gr.Column(min_width=260):
                if "output" in r:
                    gr.Audio(value=r["output"], label=r["name"], type="filepath", interactive=False,
                             buttons=["download"])
                    md = [similarity_md(r.get("similarity"), data),
                          f"<small>{r['runtime']:.1f} s{' (incl. loading the model)' if r.get('cold') else ''}"]
                    if r.get("params"):
                        md[-1] += " · " + ", ".join(f"{k}={esc(v)}" for k, v in r["params"].items()
                                                    if k != "asr_text")
                    md[-1] += "</small>"
                    if r.get("params", {}).get("asr_text"):
                        md.append(f"Recognized text: <span class='km'>{esc(r['params']['asr_text'])}</span>")
                    gr.Markdown("  \n".join(md), elem_classes=["sim"])
                else:
                    gr.Markdown(f"**{r['name']}**  \n❌ {esc(r['error'])}")
    gr.Markdown(reference_note(data))


# ------------------------------------------------------------------ W5: about

def about_md(data: loader.Data) -> str:
    used = sorted({c.get("dataset", "").lower() for c in data.clips if c.get("dataset")})
    ds_rows = [f"| [{DATASETS[d][0]}]({DATASETS[d][3]}) | {DATASETS[d][1]} | {DATASETS[d][2]} |"
               for d in used if d in DATASETS]
    unknown = [d for d in used if d not in DATASETS]
    sys_rows = []
    for s in data.systems:
        if s.track == "REF":
            continue
        src = s.card.get("source") if isinstance(s.card.get("source"), dict) else {}
        links = " · ".join(f"[{k}]({u})" for k, u in source_links(src))
        sys_rows.append(f"| {s.name} | {s.card.get('license') or '—'} | {links or '—'} |")
    parts = [ABOUT_MD, "## Data, models and licenses"]
    if ds_rows:
        parts.append("**Audio on this site** comes from these datasets. All clips are from adult speakers. "
                     "The anonymized versions are derived from them and are shared under the same license "
                     "(**CC BY-SA 4.0**, share-alike).\n\n| Dataset | By | License |\n|---|---|---|\n" + "\n".join(ds_rows))
    if unknown:
        parts.append(f"Other datasets in the demo set: {', '.join(unknown)}.")
    parts.append("**All datasets used on this site** (click to open)\n\n| Dataset | License | Used for |\n|---|---|---|\n" +
                 "\n".join(f"| [{n}]({u}) | {lic} | {use} |" for n, u, lic, use in DATA_LINKS.values()))
    parts.append("**Evaluation models**\n\n| Model | License |\n|---|---|\n" +
                 "\n".join(f"| [{n}]({u}) | {lic} |" for n, lic, u in EVAL_MODELS))
    if sys_rows:
        parts.append("**Anonymization systems** (code, weights and any target-voice data, as stated by each system)\n\n"
                     "| System | License | Source |\n|---|---|---|\n" + "\n".join(sys_rows))
    return "\n\n".join(parts)


# ------------------------------------------------------------------ app

def build(data: loader.Data = DATA) -> gr.Blocks:
    with gr.Blocks(title="Khmer Speaker Anonymization", fill_width=False, delete_cache=(300, 600)) as app:
        gr.Markdown(f"# Khmer Speaker Anonymization · <span class='km'>{KM['title']}</span>\n"
                    "Can we hide **who** is speaking in Khmer audio, while keeping **what** they say? "
                    "Listen to many speaker-anonymization systems side by side, and see which one works best for Khmer.")
        if banner := banner_md(data):
            gr.HTML(banner)

        with gr.Tab("Listen"):
            gr.Markdown(f"## Listen & compare · <span class='km'>{KM['listen']}</span>")
            used = [k for k in DATA_LINKS if k in {c.get("dataset", "").lower() for c in data.clips}]
            if used:
                gr.Markdown(f"Clips from {data_links(used)} (CC BY-SA 4.0).")
            if not data.clips:
                gr.Markdown("No demo clips yet (`shared/sets/demo_v1.csv` is missing and no system has audio).")
            else:
                clip_dd = gr.Dropdown(choices=[(clip_label(c, data), c["utt_id"]) for c in data.clips],
                                      value=data.clips[0]["utt_id"], label="Choose a Khmer clip", elem_classes=["km"])

                @gr.render(inputs=clip_dd)
                def _listen(clip_id):
                    render_listen(clip_id, data)

        with gr.Tab("Leaderboard"):
            gr.Markdown(f"## Leaderboard · <span class='km'>{KM['leaderboard']}</span>")
            sort_choices = [(f"{label} ({'high' if d > 0 else 'low'} first)", key) for key, label, d in METRICS]
            gr.Markdown(EVAL_DATA_MD)
            sort_dd = gr.Dropdown(choices=sort_choices, value="eer_lazy", label="Rank by")
            table = gr.Dataframe(value=leaderboard_df(data, "eer_lazy"), interactive=False, wrap=True, max_height=600,
                                 column_widths=list(LB_WIDTHS.values()), pinned_columns=1, elem_classes=["lb-table"])
            sort_dd.change(lambda k: leaderboard_df(data, k), sort_dd, table)

            gr.Markdown("### Privacy vs. intelligibility")
            attacker = gr.Radio(list(ATTACKERS), value="Lazy-informed", label="Attacker")
            plot = gr.Plot(value=scatter(data, "eer_lazy"))
            note = gr.Markdown(scatter_note(data, "eer_lazy"))
            attacker.change(lambda a: (scatter(data, ATTACKERS[a]), scatter_note(data, ATTACKERS[a])),
                            attacker, [plot, note])

            gr.Markdown(HOW_TO_READ)
            with gr.Accordion("Data problems", open=False):
                gr.Markdown(problems_md(data))
            if data.sanity:
                with gr.Accordion("Pipeline sanity check (English LibriSpeech, not Khmer)", open=False):
                    gr.Markdown(sanity_md(data))

        with gr.Tab("Systems"):
            gr.Markdown(f"## Systems · <span class='km'>{KM['systems']}</span>\n"
                        "Every system on this site, including ones that failed on Khmer: a failure is a result too. "
                        "**Data** on a card = the datasets that system uses (target voices, pools, training).")
            which = gr.Radio(["All", "Reference", "Track A", "Track B"], value="All", label="Show")
            cards = gr.HTML(systems_html(data, "All"))
            which.change(lambda w: systems_html(data, w), which, cards)

        with gr.Tab("Try it"):
            if BACKEND.lab:
                intro = ("**Lab mode**: this page runs on the project's lab computer, so **every system** can be "
                         "tried, each in its own environment, one job at a time. Heavy systems take longer; "
                         "the estimate is shown below.")
            else:
                intro = ("Only light systems that run on a CPU in a few seconds are offered here; "
                         "the others are in the Listen tab.")
            gr.Markdown(f"## Try it with your own voice · <span class='km'>{KM['try']}</span>\n"
                        f"Record or upload {live.MIN_SECONDS:.0f}–{live.MAX_SECONDS:.0f} seconds of Khmer speech, "
                        f"pick a system, and hear yourself anonymized. {intro}")
            gr.HTML(TRY_PRIVACY)
            listing = BACKEND.listing()
            ok = [(name, sid) for sid, name, avail, _ in listing if avail]
            missing = [(name, why) for _, name, avail, why in listing if not avail]
            if not ok:
                gr.Markdown("_No system can run live on this server yet._")
            else:
                choices = ok + ([(f"▶ Run all {len(ok)} systems and compare", RUN_ALL)] if len(ok) > 1 else [])
                with gr.Row(equal_height=False):
                    with gr.Column(min_width=280):
                        mic = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your recording")
                    with gr.Column(min_width=280):
                        sys_dd = gr.Dropdown(choices=choices, value=ok[0][1], label="System")
                        gender = gr.Radio(["not specified", "female", "male"], value="not specified",
                                          label="Your voice (only used by systems that pick a same-gender target)")
                        btn = gr.Button("Anonymize", variant="primary")
                        est = gr.Markdown(estimate_md(None, ok[0][1]))
                status = gr.Markdown()
                results = gr.State([])

                @gr.render(inputs=results)
                def _results(res):
                    render_results(res)

                for trigger in (mic.change, sys_dd.change):
                    trigger(estimate_md, [mic, sys_dd], est)
                btn.click(try_it, [mic, sys_dd, gender], [results, status],
                          concurrency_limit=1 if BACKEND.lab else 2
                          ).then(estimate_md, [mic, sys_dd], est)   # models are warm now: refresh the estimate
            if missing:
                where = "on this computer" if BACKEND.lab else "on this server"
                gr.Markdown(f"Not available {where}:\n" +
                            "\n".join(f"- **{name}**: {why}" for name, why in missing))

        if BACKEND.lab:   # W7: human listening test, only where the answers can be stored (the lab computer)
            with gr.Tab("Listening test"):
                import listening
                import listening_ui
                listening_ui.build_tab(listening.load_plan(), sources_md=f"Recordings come from {data_links(EVAL_DATA)} "
                                       "(CC BY-SA 4.0), some changed by the anonymization systems.")

        with gr.Tab("About"):
            gr.Markdown(f"## About · <span class='km'>{KM['about']}</span>")
            gr.Markdown(about_md(data))

        gr.Markdown(f"<small>Data source: `{data.results_dir.name}/` · {len(data.systems)} systems · "
                    f"{len(data.clips)} clips. Research demo, not a production privacy tool. "
                    "Audio: CC BY-SA 4.0 (see About).</small>")
    return app


def main():
    import argparse
    import signal
    import sys
    global BACKEND
    # Ctrl+C, SIGTERM, SIGHUP (closing the terminal) → normal exit, so Gradio closes the share tunnel and lab.py
    # stops its workers via atexit. Without this the tunnel process (frpc) can be left running, and a process
    # started in the background inherits "ignore SIGINT", so Ctrl+C / kill -INT would do nothing.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(0))
    ap = argparse.ArgumentParser(description="Khmer Speaker Anonymization website")
    ap.add_argument("--lab", action="store_true", help="full-lab mode: run every local system live (W8)")
    ap.add_argument("--share", action="store_true", help="also create a temporary public HTTPS link (gradio.live)")
    ap.add_argument("--no-warmup", action="store_true", help="don't load models at start-up")
    args = ap.parse_args()
    if args.lab:
        BACKEND = LabBackend(DATA)
        print("[lab] systems:", ", ".join(f"{sid}{'' if ok else ' (unavailable)'}"
                                          for sid, _, ok, _ in BACKEND.listing()), flush=True)
    if not args.no_warmup:
        BACKEND.warmup()
    extra_paths = []
    if args.lab:
        import listening
        (listening.DATA_DIR / "stim").mkdir(parents=True, exist_ok=True)
        extra_paths.append(str(listening.DATA_DIR / "stim"))
    build().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        share=args.share,
        allowed_paths=DATA.audio_roots() + [str(live.TMP)] + extra_paths,
        css=CSS, head=HEAD,
        run_history=False,  # would keep visitors' recordings in their browser: contradicts the Try-it promise
        footer_links=["gradio", "settings"],
    )


if __name__ == "__main__":
    main()
