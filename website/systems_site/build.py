#!/usr/bin/env python3
"""Build the static "systems explained" site: one self-contained HTML file.

    python website/systems_site/build.py                 # → website/systems_site/build/index.html
    python website/systems_site/build.py --with-audio    # + one demo clip per system (relative links into results/)

Python standard library only. Reads results/*/metrics.json + results/*/system.json (numbers) and
content.py next to this file (prose + diagram specs). Never writes outside --out. See README.md.
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import html
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DEFAULT_RESULTS = REPO / "results"
DEFAULT_OUT = HERE / "build" / "index.html"
FLAGSHIP = "b_km_knnvc_vocft"   # LEAD 2026-11-12 (was b_km_knnvc_kmpool)
REFERENCE = "original"
SKIP = {"a_sanity_libri"}  # English sanity run: no metrics.json, not a system
DASH = "–"

METRICS = [  # key, label, unit, direction text
    ("eer_ignorant", "EER ignorant", "%", "higher = more private"),
    ("eer_lazy", "EER lazy-informed", "%", "higher = more private"),
    ("eer_semi", "EER semi-informed", "%", "higher = more private"),
    ("cer", "CER", "%", "lower = more words kept"),
    ("utmos", "UTMOS", "", "compare with the original"),
    ("rho_f0", "ρF0", "", "1 = pitch contour kept"),
    ("rtf", "RTF", "", "below 1 = faster than real time"),
]
DECIMALS = {"utmos": 2, "rho_f0": 3, "rtf": 2}


def warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


# ------------------------------------------------------------------------------------------------ data
def load_content(path: Path = HERE / "content.py"):
    spec = importlib.util.spec_from_file_location("systems_site_content", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        warn(f"cannot read {p}: {e}")
        return None


def load_results(results_dir: Path) -> dict:
    """{system_id: {"metrics": dict, "system": dict|None, "audio": [names]}} for every system WITH metrics."""
    out = {}
    for d in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        if d.name in SKIP:
            continue
        m = _read_json(d / "metrics.json")
        if not m:
            continue
        audio_dir = d / "audio"
        audio = sorted(f.name for f in audio_dir.glob("*.wav")) if audio_dir.is_dir() else []
        out[d.name] = {"metrics": m, "system": _read_json(d / "system.json") or {}, "audio": audio}
    return out


def metric(res: dict, key: str):
    """A metric value or None. rtf comes from system.json; everything else from metrics.json."""
    if key == "rtf":
        v = res["system"].get("rtf")
    else:
        v = res["metrics"].get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def ci(res: dict, key: str):
    c = (res["metrics"].get("eer_ci95") or {}).get(key)
    if isinstance(c, (list, tuple)) and len(c) == 2 and all(isinstance(x, (int, float)) for x in c):
        return c
    return None


def fmt(v, key: str = "") -> str:
    if v is None:
        return DASH
    return f"{v:.{DECIMALS.get(key, 2)}f}"


def git_info(repo: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    head = run("log", "-1", "--format=%h %cs")
    res = run("log", "-1", "--format=%h %cs", "--", "results")
    dirty = bool(run("status", "--porcelain", "--", "results"))
    return {"head": head or "unknown", "results": res or "unknown", "dirty": dirty}


# ------------------------------------------------------------------------------------------------ text
PLACEHOLDER = re.compile(r"\{(?:([a-z0-9_]+)\.)?([a-z0-9_]+)\}")


def fill(text: str, sid: str, results: dict) -> str:
    """Replace {key} / {system.key} with numbers from results; unknown → '–' (+ warning)."""
    def sub(m):
        other, key = m.group(1) or sid, m.group(2)
        res = results.get(other)
        v = metric(res, key) if res else None
        if v is None:
            warn(f"{sid}: placeholder {m.group(0)} has no value")
        return fmt(v, key)
    return PLACEHOLDER.sub(sub, text)


def rich(text: str) -> str:
    """Escape, then `code` → <code>, [verify] → a marked span."""
    t = html.escape(text)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return t.replace("[verify]", '<span class="verify">[verify]</span>')


# ------------------------------------------------------------------------------------------------ diagrams
BW, BH, GX, GY, PAD = 172, 88, 40, 34, 12


def resolve_diagram(spec: dict, diagrams: dict) -> dict:
    base = copy.deepcopy(diagrams[spec["base"]])
    for bid, fields in (spec.get("replace") or {}).items():
        blk = next((b for b in base["blocks"] if b["id"] == bid), None)
        if blk is None:
            raise KeyError(f"diagram {spec['base']} has no block {bid!r}")
        blk.update(fields)
    for bid in spec.get("changed") or []:
        next(b for b in base["blocks"] if b["id"] == bid)["changed"] = True
    base["changed_note"] = spec.get("changed_note", "")
    return base


def _wrap(lines, limit=24):
    for ln in lines:
        if len(ln) > limit:
            warn(f"diagram text line may overflow its block: {ln!r}")
    return lines


def render_diagram(d: dict, langs: dict, title: str) -> str:
    blocks = {b["id"]: b for b in d["blocks"]}
    rmin = min(b["row"] for b in d["blocks"])
    ncol = max(b["col"] for b in d["blocks"]) + 1
    nrow = max(b["row"] for b in d["blocks"]) - rmin + 1
    W, H = PAD * 2 + ncol * BW + (ncol - 1) * GX, PAD * 2 + nrow * BH + (nrow - 1) * GY

    def box(b):
        x = PAD + b["col"] * (BW + GX)
        y = PAD + (b["row"] - rmin) * (BH + GY)
        return x, y

    out = [f'<svg class="diagram" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="{html.escape(title)}" style="--w:{W}px">']
    # incoming-edge offsets on a block's bottom/top so lines do not overlap
    up_in, down_in = {}, {}
    for s, t in d["edges"]:
        if blocks[s]["row"] > blocks[t]["row"]:
            up_in.setdefault(t, []).append(s)
        elif blocks[s]["row"] < blocks[t]["row"] and blocks[s]["col"] == blocks[t]["col"]:
            down_in.setdefault(t, []).append(s)

    def offset(lst, s):
        lst = sorted(lst, key=lambda k: (blocks[k]["row"], blocks[k]["col"]))
        n, i = len(lst), lst.index(s)
        return 0 if n == 1 else (i - (n - 1) / 2) * 36

    paths = []
    for s, t in d["edges"]:
        a, b = blocks[s], blocks[t]
        ax, ay = box(a)
        bx, by = box(b)
        acx, acy, bcx, bcy = ax + BW / 2, ay + BH / 2, bx + BW / 2, by + BH / 2
        if a["row"] == b["row"]:
            pts = [(ax + BW, acy), (bx, bcy)]
        elif a["row"] > b["row"]:  # feeds upward into b's bottom
            tx = bcx + offset(up_in[t], s)
            pts = [(acx, ay), (tx, by + BH)] if a["col"] == b["col"] else [(ax + BW, acy), (tx, acy), (tx, by + BH)]
        else:  # feeds downward
            if a["col"] == b["col"]:
                tx = bcx + offset(down_in[t], s)
                pts = [(tx, ay + BH), (tx, by)]
            else:
                pts = [(acx, ay + BH), (acx, bcy), (bx, bcy)]
        dstr = "M" + " L".join(f"{x:.0f},{y:.0f}" for x, y in pts)
        paths.append(f'<path class="edge" d="{dstr}" marker-end="url(#arrow)"/>')
    out.extend(paths)
    for b in d["blocks"]:
        x, y = box(b)
        kind = b.get("kind", "block")
        cls = ["blk", f"k-{kind}"]
        if kind == "block":
            cls.append(f"lang-{b.get('lang', 'unknown')}")
        if b.get("changed"):
            cls.append("changed")
        out.append(f'<g class="{" ".join(cls)}" data-block="{html.escape(b["id"])}">')
        rx = BH / 2 if kind == "io" else 8
        if b.get("changed"):
            out.append(f'<rect class="ring" x="{x - 5}" y="{y - 5}" width="{BW + 10}" height="{BH + 10}" rx="{rx + 4}"/>')
        out.append(f'<rect class="box" x="{x}" y="{y}" width="{BW}" height="{BH}" rx="{rx}"/>')
        label = _wrap(b["label"].split("\n"))
        sub = _wrap(b.get("sub", "").split("\n")) if b.get("sub") else []
        cx = x + BW / 2
        if kind == "io":
            y0 = y + BH / 2 - (len(label) - 1) * 8 + 4
            for i, ln in enumerate(label):
                out.append(f'<text class="t-label" x="{cx}" y="{y0 + i * 16}">{html.escape(ln)}</text>')
        else:
            yy = y + 17
            for ln in label:
                out.append(f'<text class="t-label" x="{cx}" y="{yy}">{html.escape(ln)}</text>')
                yy += 14
            yy += 1
            for ln in sub:
                out.append(f'<text class="t-sub" x="{cx}" y="{yy}">{html.escape(ln)}</text>')
                yy += 12.5
            if kind == "block":
                tag = b.get("tag") or langs[b.get("lang", "unknown")]["tag"]
                if b.get("verify"):
                    tag += " [verify]"
                if b.get("changed"):
                    tag = "★ " + tag
                out.append(f'<text class="t-tag" x="{cx}" y="{y + BH - 7}">{html.escape(tag)}</text>')
        out.append("</g>")
    out.append("</svg>")
    return "".join(out)


def render_legend(langs: dict) -> str:
    items = []
    for key, v in langs.items():
        items.append(f'<li><svg width="30" height="20" aria-hidden="true"><g class="blk k-block lang-{key}">'
                     f'<rect class="box" x="2" y="2" width="26" height="16" rx="4"/></g></svg>'
                     f'{html.escape(v["legend"])}</li>')
    items.append('<li><svg width="30" height="20" aria-hidden="true"><g class="blk k-block changed lang-none">'
                 '<rect class="ring" x="1" y="1" width="28" height="18" rx="6"/></g></svg>'
                 '★ Changed compared with the system it is built on</li>')
    return '<ul class="legend">' + "".join(items) + "</ul>"


# ------------------------------------------------------------------------------------------------ scatter
def privacy_point(res: dict):
    """(eer, attacker) with semi-informed preferred, lazy as fallback."""
    v = metric(res, "eer_semi")
    if v is not None:
        return v, "semi"
    v = metric(res, "eer_lazy")
    return (v, "lazy") if v is not None else (None, None)


def render_scatter(rows: list) -> str:
    W, H, ml, mr, mt, mb = 760, 470, 56, 20, 24, 50
    pw, ph = W - ml - mr, H - mt - mb
    pts = [(r, metric(r["res"], "cer"), *privacy_point(r["res"])) for r in rows]
    pts = [p for p in pts if p[1] is not None and p[2] is not None]
    xmax = max(20, math.ceil(max(p[1] for p in pts) / 20) * 20)
    ymax = 55

    def X(v):
        return ml + v / xmax * pw

    def Y(v):
        return mt + (1 - v / ymax) * ph

    o = [f'<svg class="scatter" viewBox="0 0 {W} {H}" role="img" aria-labelledby="scatter-title scatter-desc">',
         '<title id="scatter-title">Privacy versus content: every evaluated system</title>',
         '<desc id="scatter-desc">x axis: CER in percent, lower is better. y axis: EER of the strongest available '
         'attacker in percent, higher is better. The full numbers are in the table below.</desc>']
    for t in range(0, xmax + 1, 20):
        o.append(f'<line class="grid" x1="{X(t):.1f}" y1="{mt}" x2="{X(t):.1f}" y2="{mt + ph}"/>'
                 f'<text class="axis-t" x="{X(t):.1f}" y="{mt + ph + 16}" text-anchor="middle">{t}</text>')
    for t in range(0, ymax + 1, 10):
        o.append(f'<line class="grid" x1="{ml}" y1="{Y(t):.1f}" x2="{ml + pw}" y2="{Y(t):.1f}"/>'
                 f'<text class="axis-t" x="{ml - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{t}</text>')
    o.append(f'<line class="chance" x1="{ml}" y1="{Y(50):.1f}" x2="{ml + pw}" y2="{Y(50):.1f}"/>'
             f'<text class="axis-t" x="{ml + pw - 4}" y="{Y(50) - 5:.1f}" text-anchor="end">50 % = attacker guessing</text>')
    o.append(f'<line class="axis" x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}"/>'
             f'<line class="axis" x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}"/>')
    o.append(f'<text class="axis-l" x="{ml + pw / 2}" y="{H - 8}" text-anchor="middle">CER % (lower = more Khmer '
             f'words kept) →</text>')
    o.append(f'<text class="axis-l" transform="translate(14 {mt + ph / 2}) rotate(-90)" text-anchor="middle">'
             f'EER % (higher = more private) →</text>')
    o.append(f'<text class="axis-t good" x="{ml + 8}" y="{mt + 14}">← best corner: private and understandable</text>')

    placed = []  # label boxes (x0, y0, x1, y1) + point boxes
    for _, cx, cy, _ in pts:
        placed.append((X(cx) - 6, Y(cy) - 6, X(cx) + 6, Y(cy) + 6))
    # draw points, flagship last so it sits on top
    order = sorted(pts, key=lambda p: (p[0]["id"] == FLAGSHIP, p[0]["id"] == REFERENCE))
    labels = []
    for r, cx, cy, att in order:
        sid = r["id"]
        x, y = X(cx), Y(cy)
        track = "ref" if sid == REFERENCE else ("a" if r["track"] == "A" else "b")
        cls = f"pt t-{track} att-{att}" + (" flagship" if sid == FLAGSHIP else "")
        tip = (f'{r["short"]} {sid}: CER {fmt(cx, "cer")} %, EER {"semi-informed" if att == "semi" else "lazy (no semi score)"} '
               f'{fmt(cy)} %' + (" (provisional)" if r["provisional"] else ""))
        o.append(f'<g class="{cls}" data-system="{sid}" data-x="{cx}" data-y="{cy}" data-attacker="{att}">'
                 f'<title>{html.escape(tip)}</title>')
        if sid == FLAGSHIP:
            o.append(f'<circle class="halo" cx="{x:.1f}" cy="{y:.1f}" r="11"/>')
        if sid == REFERENCE:
            o.append(f'<rect class="mk" x="{x - 5.5:.1f}" y="{y - 5.5:.1f}" width="11" height="11" '
                     f'transform="rotate(45 {x:.1f} {y:.1f})"/>')
        else:
            o.append(f'<circle class="mk" cx="{x:.1f}" cy="{y:.1f}" r="5.5"/>')
        o.append("</g>")
        labels.append((r, x, y))
    for r, x, y in sorted(labels, key=lambda t: (t[0]["id"] != FLAGSHIP, t[1])):
        text = r["short"] + (" ★ flagship" if r["id"] == FLAGSHIP else "")
        w, h = 6.4 * len(text) + 4, 13
        best = None
        for dx, dy, anchor in [(9, -7, "start"), (9, 11, "start"), (-9, -7, "end"), (-9, 11, "end"),
                               (0, -12, "middle"), (0, 20, "middle"), (16, 2, "start"), (-16, 2, "end"),
                               (9, -19, "start"), (-9, -19, "end"), (9, 23, "start"), (-9, 23, "end")]:
            x0 = x + dx if anchor == "start" else (x + dx - w if anchor == "end" else x + dx - w / 2)
            bx = (x0, y + dy - h + 3, x0 + w, y + dy + 3)
            inside = ml <= bx[0] and bx[2] <= ml + pw and mt <= bx[1] and bx[3] <= mt + ph
            hits = sum(1 for p in placed if not (bx[2] < p[0] or bx[0] > p[2] or bx[3] < p[1] or bx[1] > p[3]))
            score = hits * 10 + (0 if inside else 5)
            if best is None or score < best[0]:
                best = (score, dx, dy, anchor, bx)
            if score == 0:
                break
        _, dx, dy, anchor, bx = best
        placed.append(bx)
        cls = "pt-label" + (" flagship" if r["id"] == FLAGSHIP else "")
        o.append(f'<text class="{cls}" x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}">{html.escape(text)}</text>')
    o.append("</svg>")
    legend = ('<ul class="legend scatter-legend">'
              '<li><svg width="16" height="16" aria-hidden="true"><circle class="lg t-a" cx="8" cy="8" r="5.5"/></svg>Track A: foreign system, as released</li>'
              '<li><svg width="16" height="16" aria-hidden="true"><circle class="lg t-b" cx="8" cy="8" r="5.5"/></svg>Track B: Khmer-adapted</li>'
              '<li><svg width="16" height="16" aria-hidden="true"><rect class="lg t-ref" x="3" y="3" width="10" height="10" transform="rotate(45 8 8)"/></svg>Original audio (reference)</li>'
              '<li><svg width="18" height="18" aria-hidden="true"><circle class="lg hollow" cx="9" cy="9" r="5.5"/></svg>Hollow = no semi-informed score, lazy EER shown</li>'
              '</ul>')
    return '<div class="chart-scroll">' + "".join(o) + "</div>" + legend


# ------------------------------------------------------------------------------------------------ page parts
def build_rows(results: dict, content) -> list:
    order = list(content.SYSTEMS)
    hidden = getattr(content, "HIDDEN", {})
    ids = sorted((s for s in results if s not in hidden), key=lambda s: (order.index(s) if s in order else len(order), s))
    rows = []
    for sid in ids:
        res = results[sid]
        c = content.SYSTEMS.get(sid)
        if c is None:
            warn(f"{sid} has metrics but no entry in content.py: using system.json text and no diagram")
        track = res["system"].get("track") or ("reference" if sid == REFERENCE else "?")
        rows.append({
            "id": sid, "res": res, "c": c, "track": track,
            "short": (c or {}).get("short") or sid,
            "name": (c or {}).get("name") or res["system"].get("name") or sid,
            "provisional": res["metrics"].get("provisional") or "",
        })
    for sid in content.SYSTEMS:
        if sid not in results and sid not in {n["id"] for n in content.NOT_TESTED}:
            warn(f"content.py has {sid} but results/{sid}/metrics.json is missing")
    return rows


def family_name(row, content) -> str:
    fam = (row["c"] or {}).get("family")
    return content.FAMILIES.get(fam, row["res"]["system"].get("family") or DASH)


def track_text(row) -> str:
    return {"A": "Track A · foreign system, run as released", "B": "Track B · one part changed for Khmer",
            "reference": "Reference"}.get(row["track"], f"Track {row['track']}")


PROV_LINE = ("Provisional: this system picks voices by gender, and its outputs for the 11 SLR42 test speakers (all "
             "women) were made when that corpus was wrongly labelled male. A re-run with the corrected labels is pending, "
             "so its EERs may still move.")


def metric_cards(row) -> str:
    res, sid = row["res"], row["id"]
    ref = None
    cards = []
    for key, label, unit, hint in METRICS:
        v = metric(res, key)
        c = ci(res, key) if key.startswith("eer_") else None
        val = fmt(v, key) + (f" {unit}" if v is not None and unit else "")
        extra = f'<span class="ci">95 % CI [{fmt(c[0])}, {fmt(c[1])}]</span>' if c and v is not None else ""
        if key == "eer_semi" and v is None:
            extra = '<span class="ci">not scored</span>'
        cards.append(f'<div class="card" data-metric="{key}" data-value="{"" if v is None else v}">'
                     f'<span class="k">{html.escape(label)}</span><span class="v">{html.escape(val)}</span>{extra}'
                     f'<span class="hint">{html.escape(hint)}</span></div>')
    alt = metric(res, "cer_alt")
    if alt is not None and sid != REFERENCE:
        alt0 = metric(res, "cer_alt_original")
        cards.append(f'<div class="card" data-metric="cer_alt" data-value="{alt}"><span class="k">CER, independent '
                     f'ASR</span><span class="v">{fmt(alt)} %</span><span class="ci">original: {fmt(alt0)} %</span>'
                     f'<span class="hint">Whisper-Khmer, iAny clips only</span></div>')
    return '<div class="cards">' + "".join(cards) + "</div>"


def system_section(row, content, results, with_audio: bool, out_dir: Path, results_dir: Path, clip: str | None,
                   prev_row=None, next_row=None) -> str:
    sid, c, res = row["id"], row["c"] or {}, row["res"]
    m = res["metrics"]
    badges = [f'<span class="badge track-{html.escape(row["track"].lower())}">{html.escape(track_text(row))}</span>',
              f'<span class="badge">{html.escape(family_name(row, content))}</span>']
    if sid == FLAGSHIP:
        badges.append('<span class="badge flag">★ Current flagship</span>')
    if row["provisional"]:
        badges.append('<span class="badge prov" data-provisional="1">Provisional</span>')
    parts = [f'<section class="system" id="sys-{sid}" data-system="{sid}">',
             f'<h3><span class="short">{html.escape(row["short"])}</span> {html.escape(row["name"])}</h3>',
             f'<p class="sid"><code>{sid}</code></p><p class="badges">{"".join(badges)}</p>']
    if row["provisional"]:
        parts.append(f'<p class="provnote"><strong>{html.escape(PROV_LINE)}</strong> '
                     f'<span class="raw">({html.escape(row["provisional"])})</span></p>')
    # Results first: switching systems keeps the numbers in the same place on screen, easy to compare.
    parts.append('<h4>Results on the Khmer test set</h4>' + metric_cards(row))
    parts.append(f'<p class="fine">Test split <code>{html.escape(str(m.get("eval_set", DASH)))}</code>, '
                 f'{html.escape(str(m.get("n_speakers", DASH)))} speakers, scored {html.escape(str(m.get("date", DASH)))} '
                 f'(<code>results/{sid}/metrics.json</code>; RTF from <code>system.json</code>).'
                 + (f' Sources: {rich("; ".join(c["sources"]))}.' if c.get("sources") else "") + "</p>")
    parts.append('<h4>How it is built</h4>')
    if c.get("compare"):
        parts.append(f'<p class="compare"><strong>Compared with:</strong> {rich(c["compare"])}</p>')
    if c.get("diagram"):
        d = resolve_diagram(c["diagram"], content.DIAGRAMS)
        parts.append(f'<figure class="diag-wrap">{render_diagram(d, content.LANGS, "Architecture of " + row["name"])}'
                     + (f'<figcaption>★ {rich(d["changed_note"])}</figcaption>' if d.get("changed_note") else "")
                     + "</figure>")
    else:
        parts.append('<p class="muted">Diagram not written yet: add an entry for this system in '
                     '<code>website/systems_site/content.py</code>.</p>')
    how = c.get("how") or res["system"].get("how_it_works") or DASH
    parts.append(f'<h4>How it works</h4><p>{rich(fill(how, sid, results))}</p>')
    parts.append(data_box(sid, content))
    if c.get("khmer"):
        parts.append(f'<h4>What happened on Khmer</h4><p>{rich(fill(c["khmer"], sid, results))}</p>')
    if with_audio and clip and clip in res["audio"]:
        src = Path(os.path.relpath(results_dir.resolve() / sid / "audio" / clip, out_dir.resolve())).as_posix()
        parts.append(f'<p class="audio"><span>Demo clip <code>{html.escape(clip)}</code>:</span> '
                     f'<audio controls preload="none" src="{html.escape(src)}"></audio></p>')
    if prev_row or next_row:
        def step(r, cls, arrow_first):
            if not r:
                return '<span></span>'
            txt = (f'← <span class="short">{html.escape(r["short"])}</span> {html.escape(r["name"])}' if arrow_first
                   else f'<span class="short">{html.escape(r["short"])}</span> {html.escape(r["name"])} →')
            return f'<a class="{cls}" href="#sys-{r["id"]}">{txt}</a>'
        parts.append(f'<nav class="pager" aria-label="Previous and next system">{step(prev_row, "prev", True)}'
                     f'{step(next_row, "next", False)}</nav>')
    parts.append('<p class="top"><a href="#overview">↑ back to the overview</a></p></section>')
    return "".join(parts)


def data_box(sid: str, content) -> str:
    """What data the system was trained on: what we trained or chose, then each part's training data."""
    d = getattr(content, "DATA", {}).get(sid)
    if not d:
        return ('<h4>What data it uses</h4><p class="muted">Not written yet: add an entry for this system in '
                '<code>DATA</code> in <code>website/systems_site/content.py</code>.</p>')
    rows = "".join(f'<tr><td>{rich(a)}</td><td>{rich(b)}</td></tr>' for a, b in d["parts"])
    table = (f'<div class="tbl-wrap"><table class="datatab"><thead><tr><th>Part</th><th>Trained on / uses</th></tr></thead>'
             f'<tbody>{rows}</tbody></table></div>') if rows else ""
    return (f'<h4>What data it uses</h4><div class="databox" data-data="{sid}"><p><strong>What we trained or chose:</strong> '
            f'{rich(d["ours"])}</p>{table}</div>')


def track_b_types(rows, content) -> str:
    """The Track B tab sorted by the KIND of Khmer change: one card per type, its systems, data and two headline numbers."""
    types = getattr(content, "TRACK_B_TYPES", [])
    by_id = {r["id"]: r for r in rows}
    data = getattr(content, "DATA", {})

    def line(sid, role):
        r = by_id.get(sid)
        if r is None:            # no results yet, or hidden on purpose
            return ""
        c = r["c"] or {}
        flag = ' <span class="mk-flag" title="Current flagship">★</span>' if sid == FLAGSHIP else ""
        role_html = f'<br><span class="role">{role}</span>' if role else ""
        return (f'<tr data-type-sys="{sid}"><td class="nowrap"><a href="#sys-{sid}"><span class="short">{html.escape(r["short"])}</span></a>{flag}'
                f'{role_html}</td>'
                f'<td>{html.escape(r["name"])}<br><span class="fine">{rich(c.get("compare") or DASH)}</span></td>'
                f'<td>{rich((data.get(sid) or {}).get("ours") or DASH)}</td>'
                f'<td class="num" data-k="CER % ↓">{fmt(metric(r["res"], "cer"), "cer")}</td>'
                f'<td class="num" data-k="EER semi % ↑">{fmt(metric(r["res"], "eer_semi"), "eer_semi")}</td></tr>')

    cards = []
    for i, t in enumerate(types, 1):
        body = "".join(line(s, "") for s in t["systems"]) + "".join(line(s, "control") for s in t["controls"])
        n = sum(s in by_id for s in t["systems"])
        cards.append(
            f'<section class="btype" id="type-{t["id"]}"><h3><span class="tnum">{i}</span> {html.escape(t["title"])} '
            f'<span class="muted">({n} system{"s" if n != 1 else ""})</span></h3>'
            f'<p>{rich(t["what"])}</p><p class="fine"><strong>Training:</strong> {rich(t["training"])}</p>'
            f'<div class="tbl-wrap"><table class="typetab"><thead><tr><th>System</th><th>Name · compared with</th>'
            f'<th>Data we trained or chose</th><th class="num">CER % ↓</th><th class="num">EER semi % ↑</th></tr></thead>'
            f'<tbody>{body}</tbody></table></div></section>')
    ref = by_id.get(REFERENCE)
    ref_txt = (f' On the original recordings CER is {fmt(metric(ref["res"], "cer"), "cer")} % and semi-informed EER '
               f'{fmt(metric(ref["res"], "eer_semi"), "eer_semi")} %.') if ref else ""
    return (f'<section id="track-b-types"><h2>Track B by type of change</h2>'
            f'<p>Every Track B system is an existing system with <strong>one</strong> Khmer change. "One change" can mean '
            f'quite different things, so here they are sorted into five types. Read the type first, then its systems. '
            f'Click a system ID to open its full page (diagram, how it works, all numbers).</p>'
            f'<p class="fine"><strong>Control</strong> = an experiment built only to explain another result (for example the '
            f'same change with English voices), not a candidate system. <strong>Track A</strong> is the "before": the '
            f'foreign systems run as released on Khmer, with nothing trained by us. Lower CER = more Khmer words kept; '
            f'higher EER = harder for the attacker (50 % = guessing).{ref_txt} Every training set listed here is open '
            f'data (DDD, LibriSpeech, LibriTTS, SLR42, iAny); none of these systems uses our own scraped recordings.</p>'
            + "".join(cards) + '</section>')


def system_tabs(rows, group: str, label: str, render) -> str:
    """One track's systems as tabs: a list of systems (left on wide screens, on top on phones) + one system shown.

    Without JavaScript every section is shown and the list works as jump links."""
    links = []
    for r in rows:
        marks = (' <span class="mk-flag" title="Current flagship">★</span>' if r["id"] == FLAGSHIP else "") + \
                (' <span class="mk-prov" title="Provisional">P</span>' if r["provisional"] else "")
        links.append(f'<a class="sys-link" role="tab" href="#sys-{r["id"]}" data-sys="{r["id"]}" title="{html.escape(r["name"])}">'
                     f'<span class="short">{html.escape(r["short"])}</span><span class="nm">{html.escape(r["name"])}</span>'
                     f'{marks}</a>')
    secs = [render(r, rows[i - 1] if i else None, rows[i + 1] if i + 1 < len(rows) else None) for i, r in enumerate(rows)]
    # sysbar = the phone switcher (‹ current ▾ ›), pinned under the top tabs; hidden on wide screens and without JS
    sysbar = ('<div class="sysbar"><button type="button" class="sb-prev" aria-label="Previous system">‹</button>'
              '<button type="button" class="sb-cur" aria-expanded="false"><span class="sb-lab"></span>'
              '<span class="sb-caret" aria-hidden="true">▾</span></button>'
              '<button type="button" class="sb-next" aria-label="Next system">›</button></div>')
    return (f'<div class="systabs" data-group="{group}"><nav class="sysnav" role="tablist" aria-label="{html.escape(label)}">'
            f'<p class="sysnav-h">{html.escape(label)} ({len(rows)})</p>{sysbar}<div class="sys-links">{"".join(links)}</div></nav>'
            f'<div class="sys-panes" tabindex="-1">{"".join(secs)}</div></div>')


def summary_table(rows) -> str:
    head = ["System", "Track", "EER ign.", "EER lazy", "EER semi", "CER", "UTMOS", "ρF0", "Status"]
    o = ['<div class="tbl-wrap"><table class="sortable" id="summary"><caption>All evaluated systems '
         '(click a column title to sort; EER and CER in %)</caption><thead><tr>']
    for i, h in enumerate(head):
        o.append(f'<th scope="col" data-col="{i}" tabindex="0" aria-sort="none">{html.escape(h)}</th>')
    o.append("</tr></thead><tbody>")
    for r in rows:
        res = r["res"]
        cls = " ".join(x for x in ["flagship" if r["id"] == FLAGSHIP else "", "ref" if r["id"] == REFERENCE else ""] if x)
        o.append(f'<tr class="{cls}" data-system="{r["id"]}">')
        o.append(f'<th scope="row" data-sort="{html.escape(r["short"])}"><a href="#sys-{r["id"]}">'
                 f'<span class="short">{html.escape(r["short"])}</span></a> <small>{html.escape(r["name"])}</small>'
                 + (" ★" if r["id"] == FLAGSHIP else "") + "</th>")
        o.append(f'<td data-sort="{html.escape(r["track"])}">{html.escape(r["track"])}</td>')
        for key in ["eer_ignorant", "eer_lazy", "eer_semi", "cer", "utmos", "rho_f0"]:
            v = metric(res, key)
            o.append(f'<td class="num" data-metric="{key}" data-sort="{"" if v is None else v}">{fmt(v, key)}</td>')
        st = "provisional" if r["provisional"] else "evaluated"
        o.append(f'<td data-sort="{st}">{st}</td></tr>')
    o.append("</tbody></table></div>")
    return "".join(o)


def not_tested(content, results) -> str:
    items = [n for n in content.NOT_TESTED if n["id"] not in results]
    if not items:
        return ""
    o = ['<section id="todo"><h2>Not tested yet, or not testable</h2><p>These systems have no results on Khmer. '
         'A system leaves this list by itself as soon as its <code>metrics.json</code> exists.</p><ul class="todo">']
    for n in items:
        o.append(f'<li data-system="{html.escape(n["id"])}"><strong><span class="short">{html.escape(n["short"])}'
                 f'</span> {html.escape(n["name"])}</strong> <span class="badge">{html.escape(n["status"])}</span>'
                 f'<br>{rich(n["why"])} <span class="src">Source: {rich(n["source"])}</span></li>')
    o.append("</ul></section>")
    return "".join(o)


CSS = r"""
:root{color-scheme:light;--bg:#fcfcfb;--panel:#ffffff;--ink:#0b0b0b;--ink2:#52514e;--line:#d6d5cf;--grid:#e8e7e2;
--accent:#1f5fae;--en:#2a78d6;--zh:#eb6834;--km:#1baf7a;--en-f:#e3eefb;--zh-f:#fde9e1;--km-f:#dcf3ea;--none-f:#f0efec;
--unk-f:#ffffff;--hatch:#b9b7d6;--hatch-bg:#f4f3fb;--ring:#b45309;--prov:#9a3412;--prov-bg:#fff1e6;--flag-bg:#eef6ff;
--a:#2a78d6;--b:#eb6834;--ref:#52514e}
:root[data-theme=dark]{color-scheme:dark;--bg:#1a1a19;--panel:#222220;--ink:#f0efec;--ink2:#c3c2b7;--line:#45443f;
--grid:#2f2e2b;--accent:#8fb8f0;--en:#3987e5;--zh:#d95926;--km:#199e70;--en-f:#1d2b40;--zh-f:#3a2318;--km-f:#15322a;
--none-f:#2c2b28;--unk-f:#222220;--hatch:#5d5a7a;--hatch-bg:#26253a;--ring:#f59e0b;--prov:#fdba74;--prov-bg:#3a2414;
--flag-bg:#1b2a3d;--a:#3987e5;--b:#d95926;--ref:#c3c2b7}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1200px;margin:0 auto;padding:0 16px 48px}
header.hero{max-width:1200px;margin:0 auto;padding:28px 16px 8px}
main p,main li,main dl,header.hero p{max-width:82ch}
h1{font-size:1.7rem;line-height:1.25;margin:0 0 .3em}h2{font-size:1.35rem;margin:2em 0 .5em;border-bottom:1px solid var(--line);padding-bottom:.2em}
h3{font-size:1.15rem;margin:0 0 .2em}h4{font-size:1rem;margin:1.1em 0 .3em}
a{color:var(--accent)}code{font:.88em ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}
p,li{overflow-wrap:break-word}.muted,.fine,.src,.raw{color:var(--ink2)}.fine{font-size:.85rem}
nav.tabs{display:flex;gap:4px;overflow-x:auto;-webkit-overflow-scrolling:touch;border-bottom:1px solid var(--line);margin:.8em 0 0;scrollbar-width:thin}
nav.tabs a{flex:0 0 auto;padding:8px 14px;text-decoration:none;color:var(--ink2);border:1px solid transparent;border-bottom:none;border-radius:8px 8px 0 0;font-size:.95rem;margin-bottom:-1px}
nav.tabs a:hover{color:var(--ink);background:var(--panel)}
nav.tabs a[aria-selected=true]{color:var(--accent);background:var(--bg);border-color:var(--line);font-weight:600}
.hero-top{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}
button.theme{flex:0 0 auto;font:inherit;font-size:.88rem;padding:6px 12px;border-radius:999px;border:1px solid var(--line);background:var(--panel);color:var(--ink);cursor:pointer}
button.theme:hover{border-color:var(--accent)}
html.js .tab-panel{display:none}html.js .tab-panel.active{display:block}
.tab-panel>section:first-child>h2{margin-top:1em}
.box-note{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 16px}
dl.metrics{display:grid;grid-template-columns:max-content 1fr;gap:6px 14px;margin:0}dl.metrics dt{font-weight:600}dl.metrics dd{margin:0}
@media (max-width:600px){dl.metrics{grid-template-columns:1fr}dl.metrics dd{margin-bottom:6px}}
.verify{background:var(--prov-bg);color:var(--prov);font-weight:600;padding:0 3px;border-radius:3px;font-size:.85em}
section.system{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin:18px 0}
section.system.flag,section.system#sys-b_km_knnvc_kmpool{border:2px solid var(--accent)}
.short{display:inline-block;font-weight:700;font-size:.85em;padding:0 6px;border-radius:5px;border:1px solid var(--line);margin-right:2px}
.sid{margin:0 0 .4em}.badges{margin:.2em 0 .6em;display:flex;flex-wrap:wrap;gap:6px}
.badge{display:inline-block;font-size:.78rem;padding:2px 8px;border-radius:999px;border:1px solid var(--line);color:var(--ink2)}
.badge.flag{border-color:var(--accent);color:var(--accent);font-weight:600}
.badge.prov{background:var(--prov-bg);color:var(--prov);border-color:var(--prov);font-weight:600}
.provnote{background:var(--prov-bg);color:var(--prov);border-radius:8px;padding:8px 12px;font-size:.92rem}
.provnote .raw{display:block;font-size:.8rem;color:inherit;opacity:.85}
.diag-wrap{margin:10px 0;overflow-x:auto;-webkit-overflow-scrolling:touch;border:1px solid var(--line);border-radius:10px;padding:6px;background:var(--bg)}
.diag-wrap figcaption{font-size:.85rem;color:var(--ink2);padding:2px 6px}
svg.diagram{display:block;width:100%;height:auto;min-width:calc(var(--w) * .72);max-width:var(--w)}
.edge{fill:none;stroke:var(--ink2);stroke-width:1.6}.arrowhead{fill:var(--ink2)}
.blk .box{stroke-width:2;fill:var(--none-f);stroke:var(--ink2)}
.blk.k-io .box{fill:var(--panel);stroke:var(--ink);stroke-width:1.5}.blk.k-data .box{fill:var(--bg);stroke:var(--ink2);stroke-dasharray:2 3}
.lang-en .box{fill:var(--en-f);stroke:var(--en)}.lang-zh .box{fill:var(--zh-f);stroke:var(--zh)}.lang-km .box{fill:var(--km-f);stroke:var(--km)}
.lang-multi .box{fill:url(#hatch);stroke:var(--ink2)}.lang-none .box{fill:var(--none-f);stroke:var(--ink2)}
.lang-unknown .box{fill:var(--unk-f);stroke:var(--ink2);stroke-dasharray:6 4}
.hatch-bg{fill:var(--hatch-bg)}.hatch-line{stroke:var(--hatch);stroke-width:3}
.ring{fill:none;stroke:var(--ring);stroke-width:2.5;stroke-dasharray:7 4}
.t-label{font:600 12.5px system-ui,sans-serif;fill:var(--ink);text-anchor:middle}
.t-sub{font:11px system-ui,sans-serif;fill:var(--ink2);text-anchor:middle}
.t-tag{font:italic 10.5px system-ui,sans-serif;fill:var(--ink);text-anchor:middle}
.changed .t-tag{font-weight:700}
ul.legend{list-style:none;padding:0;margin:.5em 0;display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.9rem}
ul.legend li{display:flex;align-items:center;gap:6px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.card{border:1px solid var(--line);border-radius:8px;padding:8px 10px;display:flex;flex-direction:column;background:var(--bg)}
.card .k{font-size:.8rem;color:var(--ink2)}.card .v{font-size:1.25rem;font-weight:700;font-variant-numeric:tabular-nums}
.card .ci{font-size:.78rem;color:var(--ink2);font-variant-numeric:tabular-nums}.card .hint{font-size:.74rem;color:var(--ink2)}
.btype{border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin:14px 0;background:var(--panel)}
.btype h3{margin:.1em 0 .4em}.btype .tnum{display:inline-grid;place-items:center;width:1.6em;height:1.6em;border-radius:50%;
background:var(--accent);color:var(--panel);font-size:.85em;margin-right:4px}
.typetab td,.datatab td{vertical-align:top}.typetab .nowrap{white-space:nowrap}.typetab .role{font-size:.75rem;color:var(--ink2)}
.typetab td.num,.typetab th.num{text-align:right;white-space:nowrap}
@media (max-width:700px){.typetab thead{display:none}.typetab,.typetab tbody,.typetab tr,.typetab td{display:block;width:auto}
.typetab tr{border-bottom:1px solid var(--line);padding:8px 10px}.typetab td{border:0;padding:2px 0}
.typetab td.num{display:inline-block;text-align:left;margin-right:14px}
.typetab td.num::before{content:attr(data-k) ' ';color:var(--ink2);font-size:.8rem}}
.databox{border:1px solid var(--line);border-radius:10px;padding:8px 12px;background:var(--bg)}.databox p{margin:.3em 0 .6em}
.tbl-wrap{overflow-x:auto;-webkit-overflow-scrolling:touch;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
caption{text-align:left;padding:8px 10px;color:var(--ink2);font-size:.85rem}
th,td{padding:6px 8px;border-top:1px solid var(--line);text-align:left;vertical-align:top}
td.num{text-align:right;white-space:nowrap}thead th{cursor:pointer;white-space:nowrap;background:var(--panel);user-select:none}
thead th[aria-sort=ascending]::after{content:" ▲"}thead th[aria-sort=descending]::after{content:" ▼"}
tbody th{font-weight:400;min-width:180px}tbody th small{color:var(--ink2)}
tr.flagship{background:var(--flag-bg)}tr.flagship th{font-weight:700}tr.ref{font-style:italic}
figure{margin:0}.chart{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:8px;margin:12px 0}
.chart-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
svg.scatter{display:block;width:100%;height:auto;min-width:600px}
.grid{stroke:var(--grid);stroke-width:1}.axis{stroke:var(--ink2);stroke-width:1}.chance{stroke:var(--ink2);stroke-dasharray:5 4}
.axis-t{font:11px system-ui,sans-serif;fill:var(--ink2)}.axis-t.good{font-style:italic}.axis-l{font:12px system-ui,sans-serif;fill:var(--ink)}
.pt .mk,.lg{stroke:var(--panel);stroke-width:2}.t-a .mk,.lg.t-a{fill:var(--a)}.t-b .mk,.lg.t-b{fill:var(--b)}.t-ref .mk,.lg.t-ref{fill:var(--ref)}
.att-lazy .mk{fill:var(--panel)!important;stroke-width:2.5}.t-a.att-lazy .mk{stroke:var(--a)}.t-b.att-lazy .mk{stroke:var(--b)}
.lg.hollow{fill:none;stroke:var(--ink2);stroke-width:2}
.halo{fill:none;stroke:var(--accent);stroke-width:2.5}
.pt-label{font:600 11px system-ui,sans-serif;fill:var(--ink)}.pt-label.flagship{fill:var(--accent);font-size:12px}
ul.todo{padding-left:1.1em}ul.todo li{margin:.6em 0}.src{font-size:.85rem;display:block}
footer{max-width:1200px;margin:0 auto;padding:16px;border-top:1px solid var(--line);font-size:.85rem;color:var(--ink2)}
.audio{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.audio audio{max-width:100%}
.top{font-size:.85rem;margin:.8em 0 0}
.systabs{display:grid;grid-template-columns:300px minmax(0,1fr);gap:20px;align-items:start;margin-top:14px}
.sysnav{position:sticky;top:calc(var(--bar,48px) + 8px);max-height:calc(100vh - var(--bar,48px) - 16px);overflow-y:auto;
padding:8px;border:1px solid var(--line);border-radius:12px;background:var(--panel)}
.sys-links{display:flex;flex-direction:column;gap:3px}
.sysnav-h{margin:2px 6px 6px;font-size:.78rem;color:var(--ink2);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.sys-link{display:flex;gap:8px;align-items:baseline;padding:7px 9px;border-radius:8px;text-decoration:none;color:var(--ink);
font-size:.88rem;line-height:1.3;border:1px solid transparent}
.sys-link .short{flex:0 0 auto}.sys-link .nm{flex:1 1 auto;min-width:0}
.sys-link:hover{background:var(--bg);border-color:var(--line)}
.sys-link[aria-selected=true]{background:var(--flag-bg);border-color:var(--accent);font-weight:600}
.mk-flag{color:var(--accent);flex:0 0 auto}
.mk-prov{flex:0 0 auto;font-size:.68rem;font-weight:700;color:var(--prov);background:var(--prov-bg);border-radius:4px;padding:0 4px}
.sys-panes>section.system{margin-top:0;scroll-margin-top:calc(var(--bar,48px) + var(--sb,0px) + 10px)}
html.js .sys-panes>section.system{display:none}html.js .sys-panes>section.system.active{display:block}
.sysbar{display:none;gap:6px;align-items:stretch}
.sysbar button{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:8px;padding:7px 10px;cursor:pointer}
.sysbar button:disabled{opacity:.35;cursor:default}
.sb-prev,.sb-next{flex:0 0 auto;min-width:44px;font-size:1.25rem!important;line-height:1}
.sb-cur{flex:1 1 auto;min-width:0;display:flex;align-items:center;gap:6px;text-align:left;font-size:.9rem!important}
.sb-lab{flex:1 1 auto;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.sb-caret{flex:0 0 auto;color:var(--ink2)}.sysnav.open .sb-caret{transform:rotate(180deg)}
.pager{display:flex;justify-content:space-between;gap:10px;margin-top:18px;padding-top:12px;border-top:1px solid var(--line)}
.pager a{flex:0 1 48%;text-decoration:none;padding:8px 10px;border:1px solid var(--line);border-radius:8px;font-size:.86rem;background:var(--bg)}
.pager a.next{text-align:right;margin-left:auto}.pager a:hover{border-color:var(--accent)}
.tabbar{position:sticky;top:0;z-index:30;background:var(--bg);box-shadow:0 1px 0 var(--line)}
.tabbar nav.tabs{max-width:1200px;margin:0 auto;padding:6px 16px 0;border-bottom:none}
details.legend-box{margin:.6em 0;border:1px solid var(--line);border-radius:10px;padding:6px 12px;background:var(--panel)}
details.legend-box summary{cursor:pointer;font-size:.9rem;color:var(--ink2)}
details.legend-box[open] summary{margin-bottom:.4em}
@media (max-width:820px){.systabs{grid-template-columns:minmax(0,1fr);gap:12px}
.sysnav{position:static;max-height:none}
.sys-links{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:4px}
.sys-link{font-size:.8rem;padding:6px 7px;border-color:var(--line)}
.sys-link .nm{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
html.js .sysnav{position:sticky;top:var(--bar,48px);z-index:20;padding:6px;overflow:visible;box-shadow:0 4px 10px rgba(0,0,0,.08)}
html.js .sysnav-h{display:none}html.js .sysbar{display:flex}
html.js .sys-links{display:none;position:absolute;left:0;right:0;top:calc(100% + 4px);max-height:60vh;overflow-y:auto;
grid-template-columns:minmax(0,1fr);padding:6px;background:var(--panel);border:1px solid var(--line);border-radius:12px;
box-shadow:0 8px 24px rgba(0,0,0,.18)}
html.js .sysnav.open .sys-links{display:grid}
html.js .sys-link .nm{-webkit-line-clamp:3}}
/* Track heads: title + fold-out description/colour key */
.track-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 14px;border-bottom:1px solid var(--line);margin:1.2em 0 .4em}
.track-head h2{border:none;margin:0;padding:0}
details.track-info{position:relative}
details.track-info summary{cursor:pointer;font-size:.88rem;color:var(--accent);list-style:none;padding:4px 0}
details.track-info summary::-webkit-details-marker{display:none}
.ti-body{padding:6px 0 10px}.ti-body p{margin:.3em 0}
/* App mode (JS + a track tab open): the page stands still, only the system details scroll */
html.app,html.app body{height:100%;overflow:hidden;overflow:clip}
html.app body{display:flex;flex-direction:column;height:100vh;height:100dvh}
html.app header.hero{flex:0 0 auto;width:100%;padding:8px 16px 2px}
html.app header.hero h1{font-size:1.05rem;margin:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
html.app header.hero .hero-top{align-items:center}html.app header.hero p.muted{display:none}
html.app button.theme{padding:3px 10px;font-size:.8rem}
html.app .tabbar{flex:0 0 auto;position:relative}
html.app main{flex:1 1 auto;min-height:0;width:100%;display:flex;flex-direction:column;padding-bottom:10px}
html.app footer{display:none}
html.app .tab-panel.active{flex:1 1 auto;min-height:0;display:flex;flex-direction:column}
html.app section.track{flex:1 1 auto;min-height:0;display:flex;flex-direction:column}
html.app .track-head{flex:0 0 auto;margin:.5em 0 0;position:relative;z-index:25}
html.app .track-head h2{font-size:1.1rem}
html.app details.track-info{position:static}
html.app .ti-body{position:absolute;left:0;right:0;top:100%;max-height:60vh;overflow-y:auto;background:var(--panel);
border:1px solid var(--line);border-radius:12px;padding:10px 14px;box-shadow:0 8px 24px rgba(0,0,0,.18)}
html.app .systabs{flex:1 1 auto;min-height:0;margin-top:10px;grid-template-rows:minmax(0,1fr);align-items:stretch}
html.app .sysnav,html.app .sys-panes{min-width:0}
html.app .sysnav{position:static;top:auto;height:100%;max-height:none;overflow-y:auto}
html.app .sys-panes{min-height:0;height:100%;overflow-y:auto;overscroll-behavior:contain;border-radius:12px;outline:none}
html.app .sys-panes>section.system{margin:0;scroll-margin-top:0}
html.app .sys-panes>section.system.flag,html.app .sys-panes>section.system#sys-b_km_knnvc_kmpool{border-width:2px}
@media (max-width:820px){html.app .systabs{display:flex;flex-direction:column;gap:8px}
html.app .sysnav{flex:0 0 auto;height:auto;position:relative;top:auto;overflow:visible;box-shadow:none}
html.app .sys-panes{flex:1 1 auto;height:auto}}
@media (max-width:600px){.sys-links{grid-template-columns:minmax(0,1fr)}.pager{flex-direction:column}.pager a{flex-basis:auto}.pager a.next{margin-left:0}}
"""

SVG_DEFS = ('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path class="arrowhead" d="M0,0 L10,5 L0,10 z"/></marker>'
            '<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<rect class="hatch-bg" width="7" height="7"/><line class="hatch-line" x1="0" y1="0" x2="0" y2="7"/>'
            '</pattern></defs>')

HEAD_JS = r"""
(function(){var d=document.documentElement;d.className+=' js';var t='light';
try{t=localStorage.getItem('ksa-theme')==='dark'?'dark':'light'}catch(e){}d.setAttribute('data-theme',t)})();
"""

JS = r"""
(function(){var d=document.documentElement,b=document.getElementById('theme-toggle');
function label(){var dark=d.getAttribute('data-theme')==='dark';b.textContent=dark?'☀️ Light':'🌙 Dark';b.setAttribute('aria-pressed',dark?'true':'false')}
if(b){label();b.addEventListener('click',function(){var t=d.getAttribute('data-theme')==='dark'?'light':'dark';
d.setAttribute('data-theme',t);try{localStorage.setItem('ksa-theme',t)}catch(e){}label()})}})();
(function(){var D=document,R=D.documentElement,panels=[].slice.call(D.querySelectorAll('.tab-panel')),
tabs=[].slice.call(D.querySelectorAll('nav.tabs a')),bar=D.querySelector('.tabbar');
if(!panels.length)return;
function narrow(){return !!(window.matchMedia&&window.matchMedia('(max-width:820px)').matches)}
function sizes(){R.style.setProperty('--bar',(bar?bar.offsetHeight:0)+'px');
var n=D.querySelector('.tab-panel.active .sysnav');R.style.setProperty('--sb',(narrow()&&n?n.offsetHeight+8:0)+'px')}
function closeAll(){[].forEach.call(D.querySelectorAll('details.track-info[open]'),function(d){d.open=false});[].forEach.call(D.querySelectorAll('.sysnav.open'),function(n){n.classList.remove('open');
var b=n.querySelector('.sb-cur');if(b)b.setAttribute('aria-expanded','false')})}
function list(g){return [].slice.call(g.querySelectorAll('.sys-panes>section.system'))}
function go(g,d){var ss=list(g),i=ss.indexOf(g._cur)+d;if(g._cur&&i>=0&&i<ss.length)location.hash='sys-'+ss[i].getAttribute('data-system')}
function show(hash){var id=(hash||'').replace(/^#/,''),el=null;try{el=id&&D.getElementById(decodeURIComponent(id))}catch(e){}
var p=el&&el.closest?el.closest('.tab-panel'):null;if(!p)p=panels[0];var name=p.getAttribute('data-tab');
panels.forEach(function(x){x.classList.toggle('active',x===p)});var app=!!p.querySelector('.systabs');R.classList.toggle('app',app);
tabs.forEach(function(a){var y=a.getAttribute('data-tab')===name;a.setAttribute('aria-selected',y?'true':'false');
if(y&&a.parentNode){var nv=a.parentNode;if(a.offsetLeft<nv.scrollLeft||a.offsetLeft+a.offsetWidth>nv.scrollLeft+nv.clientWidth)nv.scrollLeft=a.offsetLeft-16}});
var sys=el&&el.closest?el.closest('section.system'):null,grp=null;
[].forEach.call(p.querySelectorAll('.systabs'),function(g){var ss=list(g);if(!ss.length)return;
var cur=(sys&&g.contains(sys))?sys:(g._cur||ss[0]);if(sys&&g.contains(sys))grp=g;g._moved=g._cur!==cur;g._cur=cur;
ss.forEach(function(s){s.classList.toggle('active',s===cur)});var sid=cur.getAttribute('data-system'),on=null;
[].forEach.call(g.querySelectorAll('.sys-link'),function(a){var y=a.getAttribute('data-sys')===sid;a.setAttribute('aria-selected',y?'true':'false');if(y)on=a});
var lab=g.querySelector('.sb-lab');if(lab&&on)lab.innerHTML=on.querySelector('.short').outerHTML+' '+on.querySelector('.nm').innerHTML;
var i=ss.indexOf(cur),pv=g.querySelector('.sb-prev'),nx=g.querySelector('.sb-next');if(pv)pv.disabled=i<=0;if(nx)nx.disabled=i>=ss.length-1});
closeAll();sizes();
var top=p.querySelector('section'),deep=el&&el!==top&&el.id!==name;setTimeout(function(){
if(app){window.scrollTo(0,0);[].forEach.call(p.querySelectorAll('.systabs'),function(g){var pn=g.querySelector('.sys-panes');if(pn&&g._moved){pn.scrollTop=0;g._moved=false}if(pn&&g===grp){try{pn.focus({preventScroll:true})}catch(e){}}});return}
if(grp){var lim=(bar?bar.offsetHeight:0)+(narrow()?grp.querySelector('.sysnav').offsetHeight:0),y=sys.getBoundingClientRect().top;
if(y<lim||y>window.innerHeight*.6)sys.scrollIntoView()}else if(deep){el.scrollIntoView()}else{window.scrollTo(0,0)}},0)}
D.addEventListener('click',function(e){var t=e.target.closest?e.target.closest('.sb-prev,.sb-next,.sb-cur'):null;
if(t){var g=t.closest('.systabs'),n=t.closest('.sysnav');if(t.classList.contains('sb-cur')){var o=!n.classList.contains('open');closeAll();
if(o){n.classList.add('open');t.setAttribute('aria-expanded','true')}}else{go(g,t.classList.contains('sb-prev')?-1:1)}return}
if(e.target.closest&&e.target.closest('details.track-info'))return;
if(!e.target.closest||!e.target.closest('.sysnav')||e.target.closest('.sys-link'))closeAll()});
D.addEventListener('keydown',function(e){if(e.key==='Escape'){closeAll();return}
if((e.key!=='ArrowLeft'&&e.key!=='ArrowRight')||e.altKey||e.ctrlKey||e.metaKey||e.shiftKey)return;
var t=e.target,tag=t&&t.tagName;if(tag==='INPUT'||tag==='TEXTAREA'||tag==='SELECT'||(t&&t.closest&&t.closest('.diag-wrap,.chart-scroll,.tbl-wrap')))return;
var g=D.querySelector('.tab-panel.active .systabs');if(!g)return;e.preventDefault();go(g,e.key==='ArrowLeft'?-1:1)});
window.addEventListener('resize',sizes);
window.addEventListener('hashchange',function(){show(location.hash)});show(location.hash)})();
(function(){var t=document.getElementById('summary');if(!t)return;var hs=t.tHead.rows[0].cells;
function key(r,i){var c=r.cells[i];return c?c.getAttribute('data-sort'):''}
function sort(i){var b=t.tBodies[0],rows=[].slice.call(b.rows),h=hs[i],dir=h.getAttribute('aria-sort')==='ascending'?-1:1;
[].forEach.call(hs,function(x){x.setAttribute('aria-sort','none')});h.setAttribute('aria-sort',dir>0?'ascending':'descending');
rows.sort(function(a,c){var x=key(a,i),y=key(c,i);if(x===''&&y==='')return 0;if(x==='')return 1;if(y==='')return -1;
var nx=parseFloat(x),ny=parseFloat(y);if(!isNaN(nx)&&!isNaN(ny))return (nx-ny)*dir;return x.localeCompare(y)*dir});
rows.forEach(function(r){b.appendChild(r)})}
[].forEach.call(hs,function(h,i){h.addEventListener('click',function(){sort(i)});
h.addEventListener('keydown',function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();sort(i)}})})})();
"""


def intro(results) -> str:
    def o(key):
        return fill("{original." + key + "}", REFERENCE, results)
    return f"""
<section id="intro"><h2>What this page is</h2>
<p><strong>Speaker anonymization</strong> changes a recording so that nobody (and no computer) can tell <em>who</em>
is speaking, while keeping <em>what</em> is said. This page explains every anonymization system our team has
tested on Khmer speech so far: how each one works (with a block diagram), and how well it did. All numbers come
from the same evaluation on the same Khmer test set: 43 speakers we never used for anything else.</p>
<h3>The three attackers</h3>
<p>Privacy is measured with a speaker-verification model (ECAPA-TDNN) playing the attacker. It hears an
"enrollment" recording of a known person and a "trial" recording, and decides if they are the same person.</p>
<ul>
<li><strong>Ignorant attacker:</strong> knows nothing about the anonymization. Enrollment = the person's real voice.</li>
<li><strong>Lazy-informed attacker:</strong> knows which system was used, so it anonymizes its enrollment recordings
with the same system before comparing.</li>
<li><strong>Semi-informed attacker:</strong> also re-trains its model on speech anonymized by that system (English
LibriSpeech speakers, because every usable Khmer speaker already has another job in this project). This is the
strongest attacker and the main privacy number.</li>
</ul>
<h3>How to read the numbers</h3>
<dl class="metrics">
<dt>EER (equal error rate) ↑</dt><dd>How often the attacker is wrong, in %. Higher = more private. 50 % = pure
guessing. On the original recordings it is {o("eer_ignorant")} % (ignorant) to {o("eer_semi")} % (semi-informed),
so the attacker is almost always right on real voices. "95 % CI" is the range the true value probably lies in, given
only 43 speakers.</dd>
<dt>CER (character error rate) ↓</dt><dd>How many characters a Khmer speech recognizer (Qwen3-ASR-0.6B-Khmer)
gets wrong, in %. Lower = more words kept. We use characters, not words, because Khmer is written without spaces
between words. On the original recordings: {o("cer")} %. Above 100 % means the output is mostly wrong or invented.</dd>
<dt>UTMOS</dt><dd>A predicted naturalness score (1–5). The predictor was trained on English, so read it only relative
to the original Khmer recordings ({o("utmos")}).</dd>
<dt>ρF0</dt><dd>How well the pitch curve (intonation) is kept: 1 = identical to the original, 0 = unrelated.</dd>
<dt>RTF (real-time factor)</dt><dd>Seconds of computing per second of audio on the laptop that ran it. Below 1 = faster than real time.</dd>
</dl>
<h3>Words used on this page</h3>
<dl class="metrics">
<dt>Vocoder</dt><dd>The last part of most systems: turns internal features back into a sound wave.</dd>
<dt>SSL features</dt><dd>Features from a large model trained by "self-supervised learning" on thousands of hours of
unlabelled speech (WavLM, HuBERT). Our ones were trained on English.</dd>
<dt>kNN (k nearest neighbours)</dt><dd>Find the k most similar items in a collection. kNN-VC replaces each 20 ms of
speech with the average of the 4 most similar 20 ms pieces of another person's speech.</dd>
<dt>Target pool</dt><dd>The collection of other people's voices a system can borrow from.</dd>
<dt>Pseudo-speaker</dt><dd>A made-up voice, for example the average of several real voices, so that it belongs to nobody.</dd>
<dt>Track A / Track B</dt><dd>Track A = a foreign (English or Chinese) system run exactly as released. Track B = the
same kind of system with one part replaced by a Khmer version, compared with its Track A version.</dd>
<dt>Provisional</dt><dd>A result that will be re-run (see the note on those systems).</dd>
</dl>
</section>"""


def build(results_dir: Path = DEFAULT_RESULTS, out: Path = DEFAULT_OUT, with_audio: bool = False,
          content_path: Path = HERE / "content.py") -> str:
    content = load_content(content_path)
    results = load_results(results_dir)
    if REFERENCE not in results:
        warn("results/original/metrics.json missing: reference values will show '–'")
    rows = build_rows(results, content)
    clip = None
    if with_audio and REFERENCE in results and results[REFERENCE]["audio"]:
        common = set(results[REFERENCE]["audio"])
        for r in rows:
            if r["res"]["audio"]:
                common &= set(r["res"]["audio"])
        clip = sorted(common)[0] if common else results[REFERENCE]["audio"][0]
    g = git_info(REPO)
    dates = sorted({str(r["res"]["metrics"].get("date")) for r in rows if r["res"]["metrics"].get("date")})
    harness = sorted({str((r["res"]["metrics"].get("harness") or {}).get("version")) for r in rows
                      if (r["res"]["metrics"].get("harness") or {}).get("version")})
    n_a = sum(r["track"] == "A" for r in rows)
    n_b = sum(r["track"] == "B" for r in rows)
    track_a = [r for r in rows if r["track"] == "A"]
    track_b = [r for r in rows if r["track"] == "B"]
    ref = [r for r in rows if r["id"] == REFERENCE]
    other = [r for r in rows if r not in track_a + track_b + ref]

    def secs(rs):
        return "".join(system_section(r, content, results, with_audio, out.parent, results_dir, clip) for r in rs)

    def tabbed(rs, group, label):
        return system_tabs(rs, group, label, lambda r, p, n: system_section(
            r, content, results, with_audio, out.parent, results_dir, clip, p, n))

    flag = next((r for r in rows if r["id"] == FLAGSHIP), None)
    flag_txt = ""
    if flag:
        flag_txt = (f'<p class="box-note"><strong>Current flagship: <a href="#sys-{FLAGSHIP}">{html.escape(flag["short"])} '
                    f'{html.escape(flag["name"])}</a></strong>. Rule fixed in advance (lead, 2026-10-08): the lowest CER '
                    f'among systems whose semi-informed EER is at least 30 %. It has semi-informed EER '
                    f'{fmt(metric(flag["res"], "eer_semi"))} % and CER {fmt(metric(flag["res"], "cer"))} % '
                    f'(original {fill("{original.cer}", REFERENCE, results)} %). Source: research/06 §6, research/09 §14.7.</p>')
    diagrams_html = f"""<h2>Reading the diagrams</h2>
<p>Every diagram reads left to right: Khmer speech goes in, anonymized speech comes out. Each block is one part of
the system. Its <strong>colour and the small italic text</strong> say what language that part was trained on. This is
the main point of the project: parts trained only on English (or Chinese) data do not know Khmer sounds, and that is
where Khmer content gets lost. Track B systems replace exactly one such part with a Khmer one; that block has a
dashed orange ring and a ★.</p>
{render_legend(content.LANGS)}
<p class="fine">"No training" = a fixed rule or plain signal processing. "[verify]" on a block = the training
language of that part is not confirmed in our documents yet. Diagrams scroll sideways on small screens.</p>
"""
    def track_head(title, desc):
        # Title on one line; description + colour key in a fold-out that opens over the page (does not push it down)
        return (f'<div class="track-head"><h2>{title}</h2><details class="track-info"><summary>ⓘ About this track · colour key'
                f'</summary><div class="ti-body"><p>{desc}</p><p class="fine">Block colours = the language each part was '
                f'trained on (details in the Introduction tab).</p>{render_legend(content.LANGS)}</div></details></div>')
    body = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Khmer Anonymization Systems</title>
<meta name="description" content="Every speaker-anonymization system tested on Khmer: diagrams, plain explanations, results.">
<style>{CSS}</style>
<script>{HEAD_JS}</script></head><body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">{SVG_DEFS}</svg>
<header class="hero"><div class="hero-top"><h1>Khmer speaker anonymization: every system we tested</h1>
<button class="theme" id="theme-toggle" type="button" aria-label="Switch between light and dark mode">🌙 Dark</button></div>
<p class="muted">Capstone Group 11 (CADT). {len(rows) - len(ref)} systems with results ({n_a} Track A, {n_b} Track B)
plus the original audio as reference. For the team and the advisor; not a public page.</p></header>
<div class="tabbar"><nav class="tabs" role="tablist" aria-label="Page sections"><a role="tab" href="#intro" data-tab="intro">Introduction</a>
<a role="tab" href="#overview" data-tab="overview">Overview</a><a role="tab" href="#track-a" data-tab="track-a">Track A systems</a>
<a role="tab" href="#track-b" data-tab="track-b">Track B systems</a><a role="tab" href="#track-b-types" data-tab="track-b-types">Track B types</a><a role="tab" href="#todo" data-tab="todo">Not tested yet</a></nav></div>
<main>
<div class="tab-panel" data-tab="intro" role="tabpanel">
{intro(results)}
<section id="diagrams">{diagrams_html}</section>
</div>
<div class="tab-panel" data-tab="overview" role="tabpanel">
<section id="overview"><h2>Overview: privacy versus content</h2>
<p>Each dot is one system. Further <strong>up</strong> = harder for the attacker (more private). Further
<strong>left</strong> = more Khmer words survive. The ideal system sits in the top-left corner; nothing is there yet.
The y value is the semi-informed EER where it exists; hollow dots show the lazy-informed EER instead, because that
system has no semi-informed score (so they look more private than they would against the strongest attacker).
Hover or tap a dot for its numbers; on a phone the chart scrolls sideways.</p>
{flag_txt}
<figure class="chart">{render_scatter(rows)}</figure>
{summary_table(rows)}
</section>
<section id="reference"><h2>Reference: the original audio</h2>{secs(ref)}</section>
</div>
<div class="tab-panel" data-tab="track-a" role="tabpanel">
<section id="track-a" class="track">{track_head("Track A: foreign systems, run as released",
"Official code, official weights, default settings. Only file input/output and resampling were changed (research/05 R.3).")}
{tabbed(track_a, "track-a", "Track A systems")}</section>
</div>
<div class="tab-panel" data-tab="track-b" role="tabpanel">
<section id="track-b" class="track">{track_head("Track B: one part changed for Khmer",
"An existing system plus <strong>one</strong> Khmer-specific change, compared with the Track A system without that "
"change (research/06 §1). Some rows are controls or ablations: experiments that only exist to explain another result.")}
{tabbed(track_b, "track-b", "Track B systems")}</section>
</div>
<div class="tab-panel" data-tab="track-b-types" role="tabpanel">
{track_b_types(rows, content)}
</div>
<div class="tab-panel" data-tab="todo" role="tabpanel">
{('<section id="other" class="track">' + track_head("Other", "Systems that are neither Track A nor Track B.") + tabbed(other, "other", "Other systems") + "</section>") if other else ""}
{not_tested(content, results) or "<section id=\"todo\"><h2>Not tested yet</h2><p>Every planned system has results.</p></section>"}
</div>
</main>
<footer><p>Generated by <code>website/systems_site/build.py</code> on {_dt.date.today().isoformat()} from
repository commit <code>{html.escape(g["head"])}</code>; results last changed in commit
<code>{html.escape(g["results"])}</code>{" (plus uncommitted changes in results/)" if g["dirty"] else ""}.
Scores dated {html.escape(dates[0] if dates else DASH)} to {html.escape(dates[-1] if dates else DASH)}, evaluation
harness {html.escape(", ".join(harness) or DASH)}. Every number is read from <code>results/*/metrics.json</code>
(RTF from <code>system.json</code>); the master table is <code>shared/eval/reports/leaderboard.md</code>.
Explanations come from <code>research/05</code>, <code>research/06</code>, <code>research/09</code> and each
<code>systems/&lt;id&gt;/README.md</code>.{" Audio: demo clips from SLR42 (Google, CC BY-SA 4.0) and iAny (CC BY-SA 4.0); real voices, do not publish." if with_audio else ""}</p></footer>
<script>{JS}</script>
</body></html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    return body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="results directory (default: repo results/)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output HTML file")
    ap.add_argument("--with-audio", action="store_true",
                    help="add one demo clip per system as <audio> with a relative link into results/ (real voices: "
                         "keep the page private)")
    a = ap.parse_args(argv)
    body = build(a.results, a.out, a.with_audio)
    print(f"wrote {a.out} ({len(body.encode()) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
