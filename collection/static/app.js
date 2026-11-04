/* Recording site front-end: consent → profile → code → mic check → record loop.
   Audio: Web Audio API, raw PCM captured at the device sample rate (44.1/48 kHz) with echo cancellation,
   noise suppression and auto-gain OFF, encoded as 16-bit WAV in the browser. No MediaRecorder (lossy Opus). */
(() => {
  const $ = (id) => document.getElementById(id);
  let lang = localStorage.getItem("ksa_lang") || "km";
  let session = localStorage.getItem("ksa_session") || "";
  let code = localStorage.getItem("ksa_code") || "";
  let current = null;           // sentence from /api/next
  let stream, ctx, source, proc, chunks = [], recording = false, lastWav = null, meterRAF = 0;

  // ---------- i18n
  const T = () => I18N[lang];
  function applyLang() {
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-i18n]").forEach(el => { const v = T()[el.dataset.i18n]; if (typeof v === "string") el.textContent = v; });
    $("lang").textContent = lang === "km" ? "English" : "ខ្មែរ";
    localStorage.setItem("ksa_lang", lang);
  }
  $("lang").onclick = () => { lang = lang === "km" ? "en" : "km"; applyLang(); };

  // ---------- screens
  function show(id) { document.querySelectorAll(".screen").forEach(s => s.classList.add("hidden")); $(id).classList.remove("hidden"); window.scrollTo(0, 0); }
  document.querySelectorAll("[data-back]").forEach(b => b.onclick = () => show(b.dataset.back));
  $("btn-new").onclick = () => show("s-consent");
  $("btn-continue").onclick = () => show("s-login");
  $("btn-to-mic").onclick = () => show("s-mic");

  async function api(path, opts = {}) {
    const headers = Object.assign({}, opts.headers || {}, session ? { "X-Session": session } : {});
    const r = await fetch(path, Object.assign({}, opts, { headers }));
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  }
  const formObj = (f) => { const o = {}; new FormData(f).forEach((v, k) => o[k] = v); f.querySelectorAll("input[type=checkbox]").forEach(c => o[c.name] = c.checked); return o; };

  // ---------- consent + profile → register
  let consent = null;
  $("f-consent").onsubmit = (e) => { e.preventDefault(); consent = formObj(e.target); show("s-profile"); };
  $("f-profile").onsubmit = async (e) => {
    e.preventDefault();
    const p = formObj(e.target);
    const body = { consent, profile: { gender: p.gender, age_band: p.age_band, region: p.region, first_language: p.first_language, device: p.device },
                   contact: p.contact || "", user_agent: navigator.userAgent };
    try {
      const j = await api("/api/speakers", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      session = j.session; code = j.code; localStorage.setItem("ksa_session", session); localStorage.setItem("ksa_code", code);
      $("show-code").textContent = j.code; $("show-pin").textContent = j.pin; $("who").textContent = code;
      show("s-code");
    } catch (err) { alert(err.message); }
  };
  $("f-login").onsubmit = async (e) => {
    e.preventDefault();
    const p = formObj(e.target);
    try {
      const j = await api("/api/login", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code: p.code, pin: p.pin, user_agent: navigator.userAgent }) });
      session = j.session; code = j.code; localStorage.setItem("ksa_session", session); localStorage.setItem("ksa_code", code);
      $("who").textContent = code; $("login-err").textContent = ""; show("s-mic");
    } catch (err) { $("login-err").textContent = err.message; }
  };

  // ---------- microphone
  async function openMic() {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false }, video: false });
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    source = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser(); analyser.fftSize = 1024; source.connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    const tick = () => {
      analyser.getFloatTimeDomainData(buf);
      let s = 0; for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
      const db = 20 * Math.log10(Math.sqrt(s / buf.length) + 1e-9);        // -inf..0 dBFS
      const pct = Math.max(0, Math.min(100, (db + 60) * (100 / 60)));
      const lv = $("level"); lv.style.width = pct + "%";
      lv.style.background = db > -6 ? "var(--bad)" : db > -35 ? "var(--ok)" : "var(--warn)";
      meterRAF = requestAnimationFrame(tick);
    };
    tick();
  }
  $("btn-mic").onclick = async () => {
    try { await openMic(); $("mic-status").textContent = T().mic_live; $("btn-mic").classList.add("hidden"); $("btn-mic-ok").classList.remove("hidden"); }
    catch (e) { $("mic-status").textContent = T().mic_denied; }
  };
  $("btn-mic-ok").onclick = async () => { show("s-record"); await loadNext(); };

  // ---------- recording (ScriptProcessor: supported everywhere incl. iOS Safari; deprecated but fine here)
  function startRec() {
    chunks = []; recording = true;
    proc = ctx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (e) => { if (recording) chunks.push(new Float32Array(e.inputBuffer.getChannelData(0))); };
    source.connect(proc); proc.connect(ctx.destination);
    if (ctx.state === "suspended") ctx.resume();
  }
  function stopRec() {
    recording = false;
    try { source.disconnect(proc); proc.disconnect(); } catch (_) {}
    const n = chunks.reduce((a, c) => a + c.length, 0);
    const pcm = new Float32Array(n); let o = 0; for (const c of chunks) { pcm.set(c, o); o += c.length; }
    return encodeWav(pcm, ctx.sampleRate);
  }
  function encodeWav(x, sr) {
    const b = new ArrayBuffer(44 + x.length * 2), v = new DataView(b);
    const str = (p, s) => { for (let i = 0; i < s.length; i++) v.setUint8(p + i, s.charCodeAt(i)); };
    str(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true);
    v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, x.length * 2, true);
    for (let i = 0, p = 44; i < x.length; i++, p += 2) { const s = Math.max(-1, Math.min(1, x[i])); v.setInt16(p, s < 0 ? s * 0x8000 : s * 0x7fff, true); }
    return new Blob([b], { type: "audio/wav" });
  }

  $("btn-rec").onclick = () => { startRec(); $("btn-rec").classList.add("hidden"); $("btn-stop").classList.remove("hidden"); $("review").classList.add("hidden"); setFeedback(""); };
  $("btn-stop").onclick = () => {
    lastWav = stopRec(); $("btn-stop").classList.add("hidden"); $("btn-rec").classList.add("hidden");
    $("player").src = URL.createObjectURL(lastWav); $("review").classList.remove("hidden");
  };
  $("btn-again").onclick = () => { $("review").classList.add("hidden"); $("btn-rec").classList.remove("hidden"); };
  $("btn-send").onclick = async () => {
    if (!lastWav || !current) return;
    $("btn-send").disabled = true; setFeedback(T().sending, "");
    const fd = new FormData();
    fd.append("file", lastWav, "take.wav"); fd.append("sentence_id", current.sentence_id);
    fd.append("client_sr", String(ctx.sampleRate)); fd.append("user_agent", navigator.userAgent);
    try {
      const j = await api("/api/clips", { method: "POST", body: fd });
      renderProgress(j.progress);
      if (j.status === "accepted") setFeedback(T().accepted, "ok");
      else if (j.take >= j.max_takes) setFeedback(T().last_take, "bad");
      else setFeedback(T().retry_prefix + j.reasons.map(r => T().reasons[r] || r).join(" "), "bad");
      $("review").classList.add("hidden"); $("btn-rec").classList.remove("hidden");
      await loadNext();
    } catch (err) { setFeedback(T().net_err + " (" + err.message + ")", "bad"); $("btn-rec").classList.remove("hidden"); }
    finally { $("btn-send").disabled = false; }
  };
  $("btn-skip").onclick = async () => { await loadNext(true); };
  $("btn-pause").onclick = () => { localStorage.removeItem("ksa_session"); localStorage.removeItem("ksa_code"); location.reload(); };

  let skipped = new Set();
  async function loadNext(skip = false) {
    if (skip && current) skipped.add(current.sentence_id);
    let j;
    try { j = await api("/api/next"); } catch (err) { setFeedback(T().net_err + " (" + err.message + ")", "bad"); return; }
    renderProgress(j.progress);
    // skipping is client-side only (the server would hand back the same sentence); try a few times
    let tries = 0;
    while (j.sentence && skipped.has(j.sentence.sentence_id) && tries++ < 5) j = await api("/api/next");
    current = j.sentence;
    if (!current) {   // goal reached, or every loaded sentence already read (the team must add more)
      const goal = j.progress.percent >= 100;
      $("done-p").dataset.i18n = goal ? "done_p" : "done_empty_p";
      $("done-p").textContent = T()[$("done-p").dataset.i18n];
      show("s-done"); return;
    }
    $("sentence").textContent = current.text; $("sent-id").textContent = current.sentence_id;
    $("sent-block").textContent = current.block === "fixed" ? T().block_fixed : T().block_pool;
    $("sent-take").textContent = T().take(current.take, 3);
  }
  function renderProgress(p) {
    if (!p) return;
    $("bar").style.width = p.percent + "%";
    $("prog-text").textContent = T().prog((p.accepted_seconds / 60).toFixed(1), Math.round(p.target_seconds / 60), p.auto_ok);
  }
  function setFeedback(msg, cls) { const f = $("feedback"); f.textContent = msg; f.className = "feedback " + (cls || ""); }

  // ---------- boot
  applyLang();
  if (session && code) {
    api("/api/progress").then(() => { $("who").textContent = code; show("s-mic"); })
      .catch(() => { localStorage.removeItem("ksa_session"); localStorage.removeItem("ksa_code"); session = code = ""; show("s-start"); });
  } else show("s-start");
})();
