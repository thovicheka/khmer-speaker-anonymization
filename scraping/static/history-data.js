// Shared by the Results, History, Architecture and Speed & timing pages: the facts (from PROGRESS.md and git;
// times UTC+7) and the functions that draw them. Load at the end of <body>, after the page's containers and #tip.
const T = s => Date.parse(s + "+07:00");
const VERSIONS = [
  {v: "v0", at: "2026-11-04T12:00", day: true, title: "Manual pipeline: 7 steps, sources by hand",
   why: "First design (LEAD). A teammate writes each person's channel into sources.csv; each step is one command.",
   changed: ["discover, download, segment, link, transcribe, review, export_manifest", "SQLite database; every step can be re-run safely"],
   result: ["Smoke test on one 25-min podcast: download 14 s, segment 31 s, 164 pieces, all kept as the host",
            "Qwen3-ASR wrote 16 pieces in 2 min 22 s on a CPU"],
   limit: "Someone has to find every speaker by hand: too slow for 100 people.",
   flow: {rows: [["sources.csv (by hand)", "1 discover", "2 download", "3 segment", "4 link", "5 transcribe", "6 review", "7 export"]], hl: [0]}},
  {v: "v1", at: "2026-11-04T22:09", title: "Automatic: the pipeline finds speakers itself",
   why: "Team leader: no manual source list; goal 50 women + 50 men, 1–2 h each; a live progress website.",
   changed: ["find_sources: YouTube search → channel size → 3 voice samples (Khmer? one main voice? gender from pitch?)",
             "auto.py repeats every step in rounds until the goal; drops speakers who cannot reach 1 h",
             "dashboard on port 8766"],
   result: ["Round 1 (22:21–22:31): 60 searches → 993 channels found",
            "First man complete at 23:36; 10 men by 01:18 (5 Nov)"],
   limit: "One step at a time: the CPU waited ~25 min per round for YouTube (load ~0.5 of 12). Women: 0 of the first 14 speakers.",
   flow: {rows: [["find speakers", "discover", "download", "segment", "link", "transcribe", "↺ next round"]], hl: [0, 6]}},
  {v: "v2", at: "2026-11-04T23:24", title: "Cut several videos at once",
   why: "Cutting (segment) was the slowest step on Kali's CPU.",
   changed: ["segment runs 7 videos in parallel worker processes", "keeps a CPU and memory reserve; caps torch threads"],
   result: ["14.1 h of video cut in 22.8 min = 37× real time (20× with 1 worker)"],
   limit: "Only 1.8× faster: the laptop CPU slows from 4.6 to ~2 GHz under full load. The real waste was idle time between steps.",
   flow: {rows: [["find speakers", "discover", "download", "segment ×7", "link", "transcribe"]], hl: [3]}},
  {v: "v3", at: "2026-11-05T00:16", title: "Four lanes side by side + data rules",
   why: "Stop the idle time, find more women, and keep the data clean and safe.",
   changed: ["4 lanes run at the same time: finder, downloader, processor (segment + link), transcriber",
             "women first: 21 women-oriented topics, same voice in 2 of 3 samples, men wait when 10 ahead",
             "caps: 3 h downloaded and 2.5 h kept per speaker (00:29, 01:33)",
             "no AI voices: compare with free Khmer TTS voices (03:16); one loop only + nightly R2 backup (14:38)"],
   result: ["10 women complete by 08:35, 25 by 18:03 (5 Nov)", "50 men complete at 05:17 (6 Nov)",
            "17 TTS-like channels found (cosine 0.81–0.96), all rejected", "First R2 backup: 24.03 GiB in 71 min, 0 errors"],
   limit: "Transcription on the CPU: ~170 pieces per hour while sharing the CPU → about 20 days for the backlog (estimate).",
   flow: {lanes: ["finder", "downloader", "processor", "transcriber"],
          rows: [["find speakers"], ["discover", "download (≤ 3 h)"], ["segment", "link", "AI-voice check"], ["transcribe (CPU)"]],
          hl: [[0, 0], [1, 1], [2, 2]]}},
  {v: "v4", at: "2026-11-06T01:16", title: "Transcription on rented GPUs (Modal)",
   why: "The CPU was far too slow for the transcription backlog (155 h of speech).",
   changed: ["asr_pack: Kali cuts the pieces into FLAC packs of ~2,000 and uploads them to R2",
             "modal_asr: Modal runs the same Qwen3-ASR model on L4 GPUs (4 at once)",
             "asr_import: text back into the database; never overwrites human text",
             "similarity cut-off 0.55 → 0.70 (team leader)"],
   result: ["Run 1: 81,022 pieces, 151.5 h of speech in 118.7 min", "Run 2: 25,180 pieces, 49.5 h in 54.1 min",
            "Same text as Kali on 94 of 100 pieces (0.3 % characters differ)", "Goal reached 6 Nov 11:03: 50 women + 50 men"],
   limit: "The 0.70 cut-off removed 21.2 of 223.9 h kept; 6 speakers fell below 1 h and were replaced. GPU cost: ≈ $9.77 + $3.23 (the script's estimates; the real amount is on Modal's usage page). No clip has a human transcript yet.",
   flow: {lanes: ["Kali", "R2 storage", "Modal GPUs", "Kali"],
          rows: [["pieces to transcribe", "asr_pack (FLAC packs)"], ["packs (13 GB)"], ["modal_asr ×4 L4"], ["asr_import", "export_manifest"]],
          hl: [[0, 1], [2, 0], [3, 0]], ext: [1, 2]}},
];
const EVENTS = [
  ...VERSIONS.map(v => ({at: v.at, day: v.day, kind: "ver", title: `${v.v} · ${v.title}`, text: v.why})),
  {at: "2026-11-04T23:36", kind: "", title: "First speaker complete (a man)", text: "Women: none yet."},
  {at: "2026-11-05T00:16", kind: "bug", title: "Commit pushed straight to main by mistake", text: "Fix: check the branch right before every commit."},
  {at: "2026-11-05T01:35", kind: "", title: "First woman complete", text: "2 h after the first man; women stayed behind men until the end."},
  {at: "2026-11-05T03:43", kind: "bug", title: "A STOP during cutting dropped 2 speakers at 0 h", text: "Fix: judge speakers only after a finished link step; both restored."},
  {at: "2026-11-05T14:38", kind: "bug", title: "The loop had been running twice", text: "Two downloaders deleted each other's files: 381 videos broken. Fix: a lock file; the 381 were downloaded again."},
  {at: "2026-11-06T01:16", kind: "bug", title: "Kali's CPU transcription too slow", text: "170 pieces/h → ~20 days for the backlog (estimate). Led to v4."},
  {at: "2026-11-06T05:17", kind: "goal", title: "50 men complete", text: ""},
  {at: "2026-11-06T10:03", kind: "goal", title: "50 women complete", text: ""},
  {at: "2026-11-06T11:03", kind: "goal", title: "Goal reached: the loop stopped itself", text: "100 speakers, 222.1 h kept; first dataset export (207.4 h, 108,066 clips)."},
  {at: "2026-11-06T14:21", kind: "goal", title: "Dataset exported with every transcript", text: "108,066 clips, all with GPU text (0 with a human transcript yet)."},
].sort((a, b) => T(a.at) - T(b.at));
const DURATIONS = [
  ["Download one 25-min podcast", "25 min of video", "14 s", "Mac", "4 Nov"],
  ["Cut it into speech pieces", "164 pieces", "31 s", "Mac", "4 Nov"],
  ["Transcribe pieces on a CPU", "16 pieces", "2 min 22 s", "Mac", "4 Nov"],
  ["Listen to one channel (3 samples)", "1 channel", "≈ 45 s", "Mac / Kali", "4 Nov"],
  ["Cut videos, 7 workers", "14.1 h of video", "22.8 min", "Kali CPU", "5 Nov"],
  ["Transcribe on Kali's CPU (shared)", "200 pieces", "21–66 min", "Kali CPU", "5 Nov"],
  ["First backup to R2", "24.03 GiB, 3,998 files", "71 min", "Kali → R2", "5 Nov"],
  ["Pack pieces for the GPU, run 1", "42 packs, 9.77 GB", "27 min", "Kali → R2", "6 Nov"],
  ["GPU test (pack 0), run 1", "500 pieces, 0.96 h", "11.6 min (3.8 min ASR)", "Modal 1× L4", "6 Nov"],
  ["GPU transcription, run 1", "81,022 pieces, 151.5 h", "118.7 min", "Modal 4× L4", "6 Nov"],
  ["Import the text, run 1", "80,922 transcripts", "≈ 1.5 min", "Kali", "6 Nov"],
  ["Pack pieces, run 2", "14 packs, 3.22 GB", "9 min", "Kali → R2", "6 Nov"],
  ["GPU transcription, run 2", "25,180 pieces, 49.5 h", "54.1 min", "Modal 4× L4", "6 Nov"],
  ["Whole collection: first round → goal", "100 speakers, 222.1 h kept", "36 h 42 min", "Kali", "4–6 Nov"],
];
const DASH = [
  {at: "2026-11-04T22:09", title: "One page", text: "Women/men done, hours, speakers table, live log, clip player."},
  {at: "2026-11-04T22:23", title: "Pipeline strip, progress chart, machine card", text: "Running step highlighted; a point after every step."},
  {at: "2026-11-05T03:52", title: "A page per speaker", text: "Every judged clip with filters, sorting and paging."},
  {at: "2026-11-05T14:57", title: "Backup to R2 card", text: "Progress, speed, time left, errors."},
  {at: "2026-11-05T17:08", title: "Tab bar + Full logs page", text: "The tabs were jump links on one long page."},
  {at: "2026-11-06T14:14", title: "Real pages + light/dark switch", text: "Overview, Speakers, Channels, Machine & backup, Full logs."},
  {at: "2026-11-06T14:26", title: "Speaker list 40× faster", text: "8.6 s → 0.22 s (one database query was reading every speaker's pieces)."},
];
// transcription speed: hours of speech per clock hour (Kali: 170 pieces/h × 7.2 s average piece, both measured)
const ASR = [["Kali CPU (shared)", 170 * 7.2 / 3600], ["GPU run 1 (4× L4)", 151.54 / (118.7 / 60)], ["GPU run 2 (4× L4)", 49.53 / (54.1 / 60)]];
const SEG = [["1 worker", 20], ["7 workers", 37]];

// ---------------------------------------------------------------- helpers
const fmtT = (t, day) => { const d = new Date(t); return d.toLocaleDateString([], {day: "numeric", month: "short"}) +
  (day ? "" : " " + d.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", hour12: false})); };
const tip = $("#tip");
function showTip(e, html) { tip.innerHTML = html; tip.style.display = "block";
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8), y = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8);
  tip.style.left = x + "px"; tip.style.top = y + "px"; }
const hideTip = () => { tip.style.display = "none"; };
const card = (label, value, sub) => `<div class="card"><div class="mute">${label}</div><div class="big">${value}</div><div class="mute">${sub}</div></div>`;

// ---------------------------------------------------------------- tiles
function renderTiles() {
$("#tiles").innerHTML =
  card("Speakers complete", "100", "50 women · 50 men") +
  card("Speech in the dataset", "207.4 h", "108,066 clips, at most 2.5 h each") +
  card("Transcribed", "100 %", "all 108,066 clips (GPU); 0 checked by a human yet") +
  card("Channels found", "4,195", "252 kept as speakers") +
  card("Time to the goal", "36.7 h", "first round 4 Nov 22:21 → 6 Nov 11:03");
}
// ---------------------------------------------------------------- timelines
function timeline(el, items) {
  el.innerHTML = items.map(e => `<div class="ev ${e.kind || ""}"><div class="when">${fmtT(T(e.at), e.day)}</div><div class="rail"><i></i></div>
    <div class="what"><b>${esc(e.title)}</b>${e.text ? `<span class="mute">${esc(e.text)}</span>` : ""}</div></div>`).join("");
}
function renderTimeline() { timeline($("#timeline"), EVENTS); }
function renderDashVersions() { timeline($("#dash"), DASH); }
// ---------------------------------------------------------------- architecture diagrams
function flow(f) {
  const BW = 128, BH = 40, GX = 26, GY = 16, LW = f.lanes ? 92 : 0, P = 6;
  const cols = Math.max(...f.rows.map(r => r.length));
  const W = LW + cols * BW + (cols - 1) * GX + 2 * P, H = f.rows.length * BH + (f.rows.length - 1) * GY + 2 * P;
  const isHl = (r, c) => (f.hl || []).some(h => Array.isArray(h) ? h[0] === r && h[1] === c : f.rows.length === 1 && h === c);
  const wrap = s => { const w = s.split(" "), out = [""]; for (const x of w) { if ((out[out.length - 1] + " " + x).trim().length > 17) out.push(x); else out[out.length - 1] = (out[out.length - 1] + " " + x).trim(); } return out.slice(0, 2); };
  let g = `<defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--mute)"/></marker></defs>`;
  const pos = [];
  f.rows.forEach((row, r) => {
    const y = P + r * (BH + GY);
    if (f.lanes) g += `<text class="lane" x="${P}" y="${y + BH / 2 + 4}">${esc(f.lanes[r])}</text>`;
    row.forEach((label, c) => {
      const x = P + LW + c * (BW + GX), ext = (f.ext || []).includes(r);
      pos.push({r, c, x, y});
      const lines = wrap(label);
      g += `<rect class="${isHl(r, c) ? "hl" : ""} ${ext ? "ext" : ""}" x="${x}" y="${y}" width="${BW}" height="${BH}" rx="7"/>` +
        lines.map((ln, i) => `<text x="${x + BW / 2}" y="${y + BH / 2 + 4 + (i - (lines.length - 1) / 2) * 13}" text-anchor="middle"${isHl(r, c) ? ' font-weight="700"' : ""}>${esc(ln)}</text>`).join("");
      if (c > 0) g += `<path class="arrow" marker-end="url(#ah)" d="M${x - GX + 1},${y + BH / 2} H${x - 3}"/>`;
    });
    if (r > 0 && f.lanes) {                       // hand-off: last box of the lane above → first box of this lane
      const a = pos.filter(p => p.r === r - 1).pop(), b = pos.find(p => p.r === r && p.c === 0);
      g += `<path class="arrow" marker-end="url(#ah)" d="M${a.x + BW / 2},${a.y + BH} V${a.y + BH + GY / 2} H${b.x + BW / 2} V${b.y - 3}"/>`;
    }
  });
  return `<svg viewBox="0 0 ${W} ${H}" style="max-width:${W}px" role="img" aria-label="Steps of this version">${g}</svg>`;
}
function renderArch() {
$("#arch").innerHTML = VERSIONS.map(v => `<div class="card" style="background:var(--bg)">
  <div class="head"><span class="v">${v.v}</span><h3>${esc(v.title)}</h3><span class="mute">${fmtT(T(v.at), v.day)}</span></div>
  <p style="margin:6px 0 10px">${esc(v.why)}</p>
  <div class="flow wrap">${flow(v.flow)}</div>
  <div class="cols" style="margin-top:10px">
    <div><b>What changed</b><ul>${v.changed.map(x => `<li>${esc(x)}</li>`).join("")}</ul></div>
    <div><b>Result (measured)</b><ul>${v.result.map(x => `<li>${esc(x)}</li>`).join("")}</ul></div>
    <div><b>${v === VERSIONS[VERSIONS.length - 1] ? "Still open" : "Limit that led to the next version"}</b><p style="margin:0">${esc(v.limit)}</p></div>
  </div></div>`).join("");
}

// ---------------------------------------------------------------- durations table
function renderDur() {
$("#dur").innerHTML = DURATIONS.map(d => `<tr><td>${esc(d[0])}</td><td class="mute">${esc(d[1])}</td><td class="n"><b>${esc(d[2])}</b></td>
  <td class="mute">${esc(d[3])}</td><td class="mute">${esc(d[4])}</td></tr>`).join("");
}
// ---------------------------------------------------------------- bar charts (one series each: one colour, values labelled)
function bars(el, data, unit, digits) {
  const W = 520, rowH = 34, P = {l: 140, r: 120, t: 4}, H = P.t + data.length * rowH;
  const max = Math.max(...data.map(d => d[1]));
  const X = v => (W - P.l - P.r) * v / max;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(unit)}">${data.map((d, i) => {
    const y = P.t + i * rowH, w = Math.max(2, X(d[1]));
    return `<g class="hit" data-i="${i}"><rect x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>
      <text x="${P.l - 8}" y="${y + rowH / 2 + 4}" text-anchor="end" style="fill:var(--ink)">${esc(d[0])}</text>
      <rect x="${P.l}" y="${y + 8}" width="${w}" height="${rowH - 16}" rx="4" fill="var(--m)"/>
      <text class="lbl" x="${P.l + w + 6}" y="${y + rowH / 2 + 4}">${d[1].toFixed(digits)} ${unit}</text></g>`; }).join("")}</svg>`;
  el.querySelectorAll(".hit").forEach(g => { const d = data[+g.dataset.i];
    g.onmousemove = e => showTip(e, `<b>${esc(d[0])}</b>${d[1].toFixed(digits)} ${unit}`); g.onmouseleave = hideTip; });
}
function renderBars() {
bars($("#c-asr"), ASR, "h / h", 1);
bars($("#c-seg"), SEG, "× real time", 0);
$("#c-asr").insertAdjacentHTML("beforeend", `<p class="mute" style="font-size:12px;margin:6px 0 0">Kali: 170 pieces per hour × 7.2 s per piece
  (both measured 5 Nov, CPU shared with the other lanes). GPU runs include machine start-up. ≈ ${(ASR[1][1] / ASR[0][1]).toFixed(0)}× faster.</p>`);
}
// ---------------------------------------------------------------- line charts from the live snapshots
function lines(el, rows, series, yUnit) {
  const W = 560, H = 250, P = {l: 44, r: 84, t: 24, b: 26};
  const t = rows.map(r => Date.parse(r.at)), t0 = t[0], t1 = t[t.length - 1];
  const ymax = Math.max(1, ...series.flatMap(s => rows.map(r => r[s.key])));
  const nice = Math.pow(10, Math.floor(Math.log10(ymax))), top = Math.ceil(ymax / nice) * nice;
  const X = v => P.l + (W - P.l - P.r) * (v - t0) / Math.max(1, t1 - t0), Y = v => H - P.b - (H - P.t - P.b) * v / top;
  const ticks = [0, top / 2, top];
  let g = `<g class="grid">${ticks.map(v => `<line x1="${P.l}" x2="${W - P.r}" y1="${Y(v)}" y2="${Y(v)}"/>`).join("")}</g>` +
    ticks.map(v => `<text x="${P.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v}${yUnit}</text>`).join("") +
    `<text x="${P.l}" y="${H - 6}">${fmtT(t0)}</text><text x="${W - P.r}" y="${H - 6}" text-anchor="end">${fmtT(t1)}</text>`;
  g += `<g class="mk">${VERSIONS.filter(v => !v.day && T(v.at) > t0 && T(v.at) < t1).map((v, i) =>
    `<line x1="${X(T(v.at))}" x2="${X(T(v.at))}" y1="${P.t}" y2="${H - P.b}"/><text x="${X(T(v.at)) + 3}" y="${P.t - 14 + (i % 2) * 10}">${v.v}</text>`).join("")}</g>`;
  for (const s of series) {
    g += `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" ${s.dash ? 'stroke-dasharray="5 4"' : ""}
      points="${rows.map((r, i) => X(t[i]).toFixed(1) + "," + Y(r[s.key]).toFixed(1)).join(" ")}"/>`;
    const last = rows[rows.length - 1];
    g += `<text class="lbl" x="${W - P.r + 6}" y="${Y(last[s.key]) + 4 + (s.nudge || 0)}">${s.fmt(last[s.key])}</text>`;
  }
  g += `<line id="xh" stroke="var(--mute)" y1="${P.t}" y2="${H - P.b}" style="display:none"/>` +
    series.map((s, i) => `<circle class="dot${i}" r="4" fill="${s.color}" stroke="var(--card)" stroke-width="2" style="display:none"/>`).join("") +
    `<rect x="${P.l}" y="${P.t}" width="${W - P.l - P.r}" height="${H - P.t - P.b}" fill="transparent" class="hov"/>`;
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(series.map(s => s.name).join(", "))} over time">${g}</svg>`;
  const svg = el.querySelector("svg"), xh = svg.querySelector("#xh");
  svg.querySelector(".hov").onmousemove = e => {
    const b = svg.getBoundingClientRect(), vx = (e.clientX - b.left) * W / b.width;
    const tv = t0 + (vx - P.l) / (W - P.l - P.r) * (t1 - t0);
    let i = 0; for (let k = 0; k < t.length; k++) if (Math.abs(t[k] - tv) < Math.abs(t[i] - tv)) i = k;
    const x = X(t[i]); xh.setAttribute("x1", x); xh.setAttribute("x2", x); xh.style.display = "";
    series.forEach((s, j) => { const c = svg.querySelector(".dot" + j); c.setAttribute("cx", x); c.setAttribute("cy", Y(rows[i][s.key])); c.style.display = ""; });
    showTip(e, `<b>${fmtT(t[i])}</b>` + series.map(s => `${s.name}: ${s.fmt(rows[i][s.key])}`).join("<br>"));
  };
  svg.querySelector(".hov").onmouseleave = () => { hideTip(); xh.style.display = "none"; series.forEach((s, j) => svg.querySelector(".dot" + j).style.display = "none"); };
}
function renderCharts() {
api("api/history?points=400").then(rows => {
  if (rows.length < 2) { $("#c-spk").textContent = $("#c-hours").textContent = "no history yet"; return; }
  lines($("#c-spk"), rows, [
    {key: "f_done", name: "women", color: "var(--f)", fmt: v => `${v} women`, nudge: 8},
    {key: "m_done", name: "men", color: "var(--m)", fmt: v => `${v} men`, nudge: -6}], "");
  lines($("#c-hours"), rows, [
    {key: "accepted_h", name: "kept", color: "var(--ok)", fmt: v => `${v.toFixed(0)} h kept`},
    {key: "raw_h", name: "downloaded", color: "var(--mute)", dash: true, fmt: v => `${v.toFixed(0)} h down.`}], " h");
}).catch(e => { $("#c-spk").innerHTML = `<span class="bad">${esc(e.message)}</span>`; });
}

// ---------------------------------------------------------------- milestones: when each count of complete speakers was first reached
// (first snapshot with f_done / m_done >= n, measured from the snapshots table; UTC+7)
const MILESTONES = [[1, "2026-11-05T01:35", "2026-11-04T23:36"], [10, "2026-11-05T08:35", "2026-11-05T01:18"],
                    [25, "2026-11-05T18:03", "2026-11-05T13:35"], [40, "2026-11-06T05:43", "2026-11-05T22:20"],
                    [50, "2026-11-06T10:03", "2026-11-06T05:17"]];
function renderMilestones() {
  const start = T("2026-11-04T22:21"), hrs = at => ((T(at) - start) / 3600000).toFixed(1) + " h";
  $("#miles").innerHTML = MILESTONES.map(([n, f, m]) => `<tr><td><b>${n}</b> complete</td>
    <td>${fmtT(T(f))} <span class="mute">(${hrs(f)})</span></td><td>${fmtT(T(m))} <span class="mute">(${hrs(m)})</span></td></tr>`).join("");
}
