// Shared by every dashboard page. Load it in <head> without defer, so the light/dark choice applies before the
// page paints. Light by default (team leader, 2026-11-06); the switch flips it and remembers it on this device. It adds the header (live status, loop state, light/dark switch) and the menu, and gives the pages a few
// helpers: $, esc, pct, ago, api, kv, BASE.
// <body data-page="speakers"> marks the current page in the menu.
(function () {
  var KEY = "ksa_theme", root = document.documentElement;
  var s = null;
  try { s = localStorage.getItem(KEY); } catch (_) {}
  root.dataset.theme = (s === "dark") ? "dark" : "light";
})();

// The dashboard can live under any path (e.g. behind a proxy), so links are built from where this file was loaded.
const BASE = document.currentScript.src.replace(/static\/common\.js(\?.*)?$/, "");
const PAGES = [["", "Overview"], ["speakers", "Speakers"], ["channels", "Channels checked"],
               ["system", "Machine & backup"], ["logs", "Full logs"],
               ["evaluate", "Evaluate"],
               ["results", "Results"], ["history", "History"], ["architecture", "Architecture"], ["timing", "Speed & timing"]];

const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const pct = (a, b) => Math.max(0, Math.min(100, b ? 100 * a / b : 0));
const ago = t => { if (!t) return "never"; const s = Math.round((Date.now() - Date.parse(t)) / 1000);
  return s < 60 ? s + " s ago" : s < 3600 ? Math.round(s / 60) + " min ago" : Math.round(s / 3600) + " h ago"; };
const kv = (a, b) => `<div class="kv"><span>${a}</span><span>${b}</span></div>`;

async function api(p) {
  const r = await fetch(BASE + p, {credentials: "same-origin"});
  if (r.status === 401) { location.href = BASE; throw new Error("log in first"); }
  if (!r.ok) { let m = r.status; try { m = (await r.json()).detail || m; } catch (_) {} throw new Error(m); }
  return r.json();
}

function currentTheme() {
  const root = document.documentElement;
  return root.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}

function themeButton() {
  const b = document.createElement("button");
  b.type = "button"; b.className = "theme-btn";
  const label = () => { const dark = currentTheme() === "dark";
    b.textContent = dark ? "☀" : "☾";              // sun in dark mode, moon in light mode
    b.title = dark ? "Switch to light mode" : "Switch to dark mode"; b.setAttribute("aria-label", b.title); };
  b.onclick = () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("ksa_theme", next); } catch (_) {}
    label();
    document.dispatchEvent(new Event("themechange"));
  };
  label();
  return b;
}

let ME = {logged_in: true};
async function status() {
  try {
    const sys = await api("api/system");
    const ev = ME.logged_in ? await api("api/events?limit=1") : [];
    const L = $("#loop"), R = sys.running || [];
    L.className = "pill " + (sys.loop_running ? "on" : "off");
    L.textContent = sys.loop_running ? (R.length ? `loop running: ${R.length} step${R.length > 1 ? "s" : ""}` : "loop running: waiting")
                                     : "loop not running";
    L.title = (sys.running_cmds || []).join("\n");
    const e = ev[0], fresh = e && (Date.now() - Date.parse(e.at)) < 15 * 60 * 1000;
    $("#dot").className = "dot" + (fresh ? " on" : "");
    $("#activity").textContent = !ME.logged_in ? (sys.loop_running ? "the pipeline is running" : "the pipeline is stopped") :
      e ? `${e.step}: ${e.speaker_id ? e.speaker_id + " " : ""}${e.message} (${ago(e.at)})` : "nothing has run yet";
  } catch (err) {
    $("#activity").textContent = "cannot reach the server: " + err.message;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const page = document.body.dataset.page || "";
  const head = document.createElement("header");
  head.className = "top";
  head.innerHTML = `<a class="brand" href="${BASE}">${window.SITE_NAME || "Khmer scraping"}</a>
    <div class="live"><span class="dot" id="dot"></span><span id="activity" class="mute">loading…</span></div>
    <span class="pill" id="loop">…</span>`;
  head.appendChild(themeButton());
  const nav = document.createElement("nav");
  nav.className = "menu"; nav.setAttribute("aria-label", "Pages");
  const HIDE = window.SITE_MODE === "chosen" ? ["channels", "results", "history", "architecture", "timing"] : [];
  const draw = () => nav.innerHTML = PAGES.filter(([p]) => !HIDE.includes(p)).map(([p, label]) => {
    const locked = !ME.logged_in && !(ME.public_pages || []).includes(p);
    return `<a href="${BASE}${p}"${p === page ? ' class="on" aria-current="page"' : ""}${locked ? ' title="plays real voices: asks for the password once"' : ""}>${label}${locked ? " 🔒" : ""}</a>`;
  }).join("");
  draw();
  document.body.prepend(head, nav);
  fetch(BASE + "api/me", {credentials: "same-origin"}).then(r => r.json()).then(m => { ME = m; draw(); })
    .catch(() => {}).finally(() => { status(); setInterval(status, 10000); });
});
