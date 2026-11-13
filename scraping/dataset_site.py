"""Dataset website: browse the automatically quality-checked datasets (scraped_auto_v1, chosen_auto_v1, ...). Read-only.

    KSA_DATASETS="scraped_auto_v1=/srv/storage/ksa-data/scraped_auto_v1,chosen_auto_v1=/srv/storage/ksa-data/chosen_auto_v1" \
      .venvs/scraping/bin/uvicorn scraping.dataset_site:app --host 100.115.39.121 --port 8769

Tailnet only: the pages play real people's voices (same rule as the scraping dashboard; never behind Funnel).
A dataset appears as a tab once its folder has summary.json (written by scraping/build_auto_dataset.py).
Audio is served only for clips listed in that dataset's manifest.csv / rejects.csv (no other path can be read).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

DATASETS = dict(x.split("=", 1) for x in os.environ.get(
    "KSA_DATASETS", "scraped_auto_v1=/srv/storage/ksa-data/scraped_auto_v1").split(",") if "=" in x)
# logs that show how far a dataset that is still being built has got ("name=log1;log2,...")
LOGS = {k: v.split(";") for k, v in (x.split("=", 1) for x in os.environ.get("KSA_DATASET_LOGS", "").split(",") if "=" in x)}
STEP_NAMES = {"import_external": "Import the Mac's downloads", "discover": "List videos", "download": "Download",
              "segment": "Cut speech + voice prints", "link": "Find the chosen voice", "synthetic": "AI-voice check",
              "asr_pack": "Pack pieces for the GPU", "modal_asr.py": "GPU transcription (Modal)",
              "asr_import": "Save the transcripts", "export_manifest": "Export clips", "backup_r2": "Backup to R2"}
app = FastAPI(title="KSA datasets", docs_url=None, redoc_url=None)


def root(ds: str) -> Path:
    if ds not in DATASETS:
        raise HTTPException(404, "unknown dataset")
    p = Path(DATASETS[ds])
    if not (p / "summary.json").exists():
        raise HTTPException(404, "dataset not built yet")
    return p


@lru_cache(maxsize=8)
def _load(ds: str, stamp: float) -> dict:
    r = root(ds)
    rd = lambda n: list(csv.DictReader(open(r / n, newline="", encoding="utf-8"))) if (r / n).exists() else []  # noqa: E731
    man, rej = rd("manifest.csv"), rd("rejects.csv")
    by_spk: dict[str, dict[str, list]] = {}
    for row in man:
        by_spk.setdefault(row["speaker_id"], {"A": [], "B": [], "reject": []})[row["tier"]].append(row)
    for row in rej:
        by_spk.setdefault(row["speaker_id"], {"A": [], "B": [], "reject": []})["reject"].append(row)
    audio = {row["clip_id"]: r / row["path"] for row in man}
    audio.update({row["clip_id"]: r / "source" / row["src"] for row in rej})
    return {"summary": json.loads((r / "summary.json").read_text()), "speakers": rd("speakers.csv"),
            "by_spk": by_spk, "audio": audio,
            "card": (r / "DATASET_CARD.md").read_text(encoding="utf-8") if (r / "DATASET_CARD.md").exists() else ""}


def load(ds: str) -> dict:
    return _load(ds, (root(ds) / "summary.json").stat().st_mtime)   # reloads after a rebuild


@app.get("/api/datasets")
def datasets():
    return [{"id": k, "ready": (Path(v) / "summary.json").exists()} for k, v in DATASETS.items()]


@app.get("/api/{ds}/status")
def status(ds: str):
    """For a dataset still being built: the pipeline steps seen in its logs (done / running) and the last lines."""
    import re
    steps, tail = [], []
    for log in LOGS.get(ds, []):
        p = Path(log)
        if not p.exists():
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = (tail + [ln for ln in lines if ln.strip()])[-14:]
        for ln in lines:
            m = re.match(r"\[([\d\- :]+)\] == .*?(?:-m scraping\.(\w+)|scraping/(modal_asr\.py))", ln)
            if m:
                key = m.group(2) or m.group(3)
                if steps and steps[-1]["state"] == "running":
                    steps[-1]["state"] = "stopped"          # interrupted and started again later
                steps.append({"step": STEP_NAMES.get(key, key), "started": m.group(1), "state": "running"})
            m = re.match(r"\[[\d\- :]+\]\s+exit (\d+)", ln)
            if m and steps:
                steps[-1]["state"] = "done" if m.group(1) == "0" else f"exit {m.group(1)}"
            m = re.match(r"\[([\d\- :]+)\] (\d)/5 (.*)", ln)
            if m:
                if steps and steps[-1]["state"] == "running" and steps[-1]["step"].startswith("Quality"):
                    steps[-1]["state"] = "done"
                steps.append({"step": "Quality check " + m.group(2) + "/5: " + m.group(3), "started": m.group(1), "state": "running"})
    return {"ready": (Path(DATASETS.get(ds, "/nonexistent")) / "summary.json").exists(), "steps": steps, "tail": tail}


@app.get("/api/{ds}/summary")
def summary(ds: str):
    s = dict(load(ds)["summary"])
    s.pop("human_check", None)
    return s


@app.get("/api/{ds}/speakers")
def speakers(ds: str):
    return load(ds)["speakers"]


@app.get("/api/{ds}/card", response_class=PlainTextResponse)
def card(ds: str):
    return load(ds)["card"]


@app.get("/api/{ds}/speaker/{sid}")
def speaker_clips(ds: str, sid: str, n: int = 4):
    d = load(ds)
    groups = d["by_spk"].get(sid, {"A": [], "B": [], "reject": []})
    rng = random.Random(int(hashlib.sha256(f"{ds}{sid}".encode()).hexdigest()[:8], 16))
    out = {}
    for tier, rows in groups.items():
        pick = rng.sample(rows, min(n, len(rows)))
        out[tier] = [{"clip_id": x["clip_id"], "duration_s": x.get("duration_s"), "split": x.get("split", ""),
                      "transcript": x.get("transcript_asr", ""), "why": x.get("fails_tier_b") or x.get("fails_tier_a", ""),
                      "channel": x.get("channel", ""), "source": x.get("source_url_at", "")} for x in pick]
        out[f"n_{tier}"] = len(rows)
    return out


@app.get("/audio/{ds}/{clip_id}.wav")
def audio(ds: str, clip_id: str):
    p = load(ds)["audio"].get(clip_id)
    if not p or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav")


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>KSA datasets</title><style>
:root{--bg:#f7f7f5;--fg:#1d1d1b;--mute:#6b6b66;--card:#fff;--line:#e3e2dc;--acc:#2b6cb0;--ok:#2f855a;--bad:#c53030;--warn:#b7791f}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#151514;--fg:#ececea;--mute:#a3a39c;--card:#1f1f1d;--line:#33332f;--acc:#7fb3f0;--ok:#68d391;--bad:#fc8181;--warn:#f6c26b}}
:root[data-theme=dark]{--bg:#151514;--fg:#ececea;--mute:#a3a39c;--card:#1f1f1d;--line:#33332f;--acc:#7fb3f0;--ok:#68d391;--bad:#fc8181;--warn:#f6c26b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,-apple-system,"Noto Sans Khmer",sans-serif}
header{display:flex;gap:12px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--bg);z-index:2;flex-wrap:wrap}
header b{font-size:1.05rem}nav{display:flex;gap:6px;flex-wrap:wrap}nav button,.tb{border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:8px;padding:6px 10px;cursor:pointer;font:inherit}
nav button[aria-pressed=true]{border-color:var(--acc);color:var(--acc);font-weight:600}.sp{flex:1}
main{max-width:1150px;margin:0 auto;padding:16px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-bottom:14px}
.c{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.c .v{font-size:1.45rem;font-weight:650}.c .l{color:var(--mute);font-size:.85rem}
.tabs{display:flex;gap:6px;margin:6px 0 12px}.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
tbody tr{cursor:pointer}tbody tr:hover{background:color-mix(in srgb,var(--acc) 8%,transparent)}.keep{color:var(--ok);font-weight:600}.drop{color:var(--bad);font-weight:600}
.mute{color:var(--mute)}input,select{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
.clip{border-top:1px solid var(--line);padding:8px 0}.clip audio{width:100%;max-width:420px;height:34px}.km{font-family:"Noto Sans Khmer",system-ui;font-size:1rem}
.md h1{font-size:1.25rem}.md h2{font-size:1.05rem;margin-top:1.2em}.md pre{white-space:pre-wrap}.tag{display:inline-block;padding:1px 6px;border-radius:6px;font-size:.8rem;border:1px solid var(--line)}
@media (max-width:640px){th:nth-child(n+7),td:nth-child(n+7){display:none}}
</style></head><body>
<header><b>KSA datasets</b><nav id="ds"></nav><span class="sp"></span><button class="tb" id="theme">◐</button></header>
<main><div class="cards" id="cards"></div>
<div class="tabs"><button class="tb" data-v="speakers">Speakers</button><button class="tb" data-v="card">Dataset card</button></div>
<div id="view" class="box"></div></main>
<script>
const $=s=>document.querySelector(s), esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const api=p=>fetch(p).then(r=>{if(!r.ok)throw new Error(r.status);return r.headers.get("content-type").includes("json")?r.json():r.text()});
let DS=null, SPK=[], VIEW="speakers";
try{const t=localStorage.getItem("ksa-ds-theme");if(t)document.documentElement.dataset.theme=t}catch(e){}
$("#theme").onclick=()=>{const r=document.documentElement,n=r.dataset.theme==="dark"?"light":"dark";r.dataset.theme=n;try{localStorage.setItem("ksa-ds-theme",n)}catch(e){}};
document.querySelectorAll(".tabs .tb").forEach(b=>b.onclick=()=>{VIEW=b.dataset.v;draw()});
async function init(){const list=await api("api/datasets");
  $("#ds").innerHTML=list.map(d=>`<button data-id="${d.id}" data-ready="${d.ready}">${esc(d.id)}${d.ready?"":" (building)"}</button>`).join("");
  $("#ds").querySelectorAll("button").forEach(b=>b.onclick=()=>b.dataset.ready==="true"?open(b.dataset.id):building(b.dataset.id));
  const first=(location.hash.slice(1)||"").split("/")[0]; open(list.find(d=>d.id===first&&d.ready)?first:(list.find(d=>d.ready)||{}).id)}
let TIMER=null;
async function building(id){DS=id;clearInterval(TIMER);$("#ds").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.id===id));
  document.querySelector(".tabs").style.display="none";
  const show=async()=>{const s=await api(`api/${id}/status`);if(s.ready){clearInterval(TIMER);location.reload();return}
    $("#cards").innerHTML=`<div class="c"><div class="v">building</div><div class="l">${esc(id)}: the page refreshes every 30 s and opens the dataset when it is ready</div></div>`;
    $("#view").innerHTML=`<h3>Steps</h3>`+(s.steps.length?`<table><tbody>${s.steps.map(x=>`<tr><td>${x.state==="done"?"✅":x.state==="running"?"⏳":"⚠️"}</td><td>${esc(x.step)}</td><td class="mute">${esc(x.started)}</td><td class="mute">${esc(x.state)}</td></tr>`).join("")}</tbody></table>`:"<p class=mute>no step started yet</p>")+
      `<h3>Latest log lines</h3><pre class="mute" style="white-space:pre-wrap;font-size:.8rem">${esc(s.tail.join("\n"))}</pre>`;};
  await show();TIMER=setInterval(show,30000);}
async function open(id){if(!id)return;clearInterval(TIMER);document.querySelector(".tabs").style.display="";DS=id;$("#ds").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.id===id));
  const s=await api(`api/${id}/summary`);SPK=await api(`api/${id}/speakers`);
  const sh=s.split_hours||{},g=(k)=>Object.values(sh).reduce((a,v)=>a+(v[k]||0),0);
  const card=(v,l)=>`<div class="c"><div class="v">${v}</div><div class="l">${l}</div></div>`;
  $("#cards").innerHTML=card(`${s.speakers_kept} / ${s.speakers_in}`,`speakers kept (${s.kept_f} women, ${s.kept_m} men)`)+
    card(`${s.hours_A} h`,"Tier A: clean")+card(`${s.hours_B} h`,"Tier B: usable")+card(s.clips_kept.toLocaleString(),"clips kept")+
    card(`${(g("f_A")+g("f_B")).toFixed(1)} / ${(g("m_A")+g("m_B")).toFixed(1)} h`,"women / men")+
    card(["train","dev","test"].map(k=>Object.values(sh[k]||{}).reduce((a,b)=>a+b,0).toFixed(1)).join(" · ")+" h","train · dev · test")+
    card(s.built,"built");draw();}
function draw(){if(VIEW==="card")return drawCard();
  $("#view").innerHTML=`<p class="mute">Click a speaker to listen to some of its clips. ${SPK.length} speakers.</p>
  <p><select id="f"><option value="">all</option><option value="keep">kept</option><option value="drop">dropped</option></select>
  <select id="g"><option value="">both genders</option><option value="f">women</option><option value="m">men</option></select></p>
  <table><thead><tr><th>Speaker</th><th>Gender</th><th>Decision</th><th>Reason</th><th>Split</th><th>Tier A h</th><th>Tier B h</th><th>Khmer</th><th>Music</th><th>Sound (DNSMOS)</th><th>Pitch Hz</th><th>Channel</th></tr></thead><tbody id="rows"></tbody></table><div id="clips"></div>`;
  const fill=()=>{const f=$("#f").value,gg=$("#g").value;$("#rows").innerHTML=SPK.filter(r=>(!f||r.decision===f)&&(!gg||r.gender===gg)).map(r=>
    `<tr data-id="${r.speaker_id}"><td>${r.speaker_id}</td><td>${r.gender==="f"?"woman":"man"}</td><td class="${r.decision}">${r.decision}</td><td>${esc((r.reasons||"").replaceAll(";",", "))}${r.music_bed==="True"?' <span class=tag>music bed</span>':""}${r.similar_to_many==="True"?' <span class=tag>sounds like others</span>':""}</td><td>${r.split||""}</td><td>${r.hours_A}</td><td>${r.hours_B}</td><td>${r.lid_med}</td><td>${r.mus_med}</td><td>${r.dns_med}</td><td>${r.f0_med}</td><td class="km">${esc((r.channels||"").slice(0,40))}</td></tr>`).join("");
    document.querySelectorAll("#rows tr").forEach(tr=>tr.onclick=()=>clips(tr.dataset.id));};
  $("#f").onchange=fill;$("#g").onchange=fill;fill();}
async function clips(id){const d=await api(`api/${DS}/speaker/${id}`);location.hash=`${DS}/${id}`;
  const part=(t,label)=>`<h3>${label} <span class="mute">(${d["n_"+t]} clips, ${Math.min(4,d["n_"+t])} shown)</span></h3>`+(d[t]||[]).map(c=>
    `<div class="clip"><div class="mute">${esc(c.clip_id)} · ${(+c.duration_s).toFixed(1)} s ${c.split?"· "+c.split:""} ${c.why?"· <span class=tag>"+esc(c.why.replaceAll(";",", "))+"</span>":""}</div>
     <audio controls preload="none" src="audio/${DS}/${encodeURIComponent(c.clip_id)}.wav"></audio><div class="km">${esc(c.transcript)}</div></div>`).join("");
  $("#clips").innerHTML=`<h2>${id}</h2>`+part("A","Tier A: clean")+part("B","Tier B: usable")+part("reject","Rejected clips");
  $("#clips").scrollIntoView({behavior:"smooth"});}
async function drawCard(){const md=await api(`api/${DS}/card`);
  const html=md.split("\n").map(l=>l.startsWith("# ")?`<h1>${esc(l.slice(2))}</h1>`:l.startsWith("## ")?`<h2>${esc(l.slice(3))}</h2>`:
    l.startsWith("|")?(l.includes("---")?"":`<div class="mute" style="font-family:monospace">${esc(l)}</div>`):l.trim()?`<p>${esc(l).replace(/\*\*(.+?)\*\*/g,"<b>$1</b>").replace(/`(.+?)`/g,"<code>$1</code>")}</p>`:"").join("");
  $("#view").innerHTML=`<div class="md">${html}</div>`;}
init();
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def page():
    return HTMLResponse(PAGE, headers={"Cache-Control": "no-cache"})
