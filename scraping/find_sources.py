"""Step 0 (automatic): find Khmer YouTube channels where one person talks a lot, and add them to sources.csv.

    python -m scraping.find_sources all                       # search -> size -> probe -> add (quota SCRAPE_WOMEN / SCRAPE_MEN)
    python -m scraping.find_sources search --per-query 40     # YouTube searches from queries.txt -> candidate channels
    python -m scraping.find_sources size                      # list each candidate's videos: enough long Khmer videos?
    python -m scraping.find_sources probe --limit 20          # listen to 3 short samples per channel (models)
    python -m scraping.find_sources add --women 50 --men 50   # accepted channels -> new rows in sources.csv
    python -m scraping.find_sources report                    # counts and reasons

A channel is accepted when, in 3 samples of 3 min taken from its newest, middle and oldest long videos:
  * the speech is Khmer (VoxLingua107 language ID on the main voice, >= 60 % of the pieces);
  * in every sample one voice holds >= 50 % of the speech, and it is the SAME voice in every sample
    (ECAPA cosine >= 0.6), i.e. one host, not a ministry or news desk with changing presenters. For women the same
    voice in 2 of 3 samples is enough (2026-11-05: 0 women in the first 31 channels; link.py still keeps only that
    voice and a channel that gives < 1 h is dropped, so the looser rule costs time, not label quality);
  * its median F0 is clearly male (< 165 Hz) or clearly female (> 190 Hz). The project's calibration on iAny + DDD
    put the boundary at 177 Hz (shared/sets/SLR42_GENDER.md); voices in between are skipped as unclear, and voices
    above 300 Hz are skipped because they may be children;
  * it does not sound like a speaker we already have (cosine < 0.75);
  * it is not an AI voice: the channel name does not say AI / TTS (skipped without listening), and the voice is not
    close to a known Khmer TTS voice (synthetic.py, cosine < SCRAPE_AI_VOICE_SIM; 15 of the first 92 channels were).
Search and size are light (lab server OK); probe needs models (Mac or Modal). Probe audio is deleted after use.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402
from scraping.discover import COLUMNS, YTDLP, now, read_sources, video_row, ytdlp_json  # noqa: E402

QUERIES = REPO / "scraping" / "queries.txt"
PROBE_DIR = config.DATA_DIR / "probe"
MIN_CHANNEL_HOURS = 2.5 * config.TARGET_HOURS   # listed long videos needed before probing (not all of it is the host)
MIN_KHMER_TITLES = 0.5
LIST_MAX = 300                                   # videos read per channel listing
SAMPLE_S = 180
MIN_KM = 0.6
MIN_MAIN_SHARE = 0.5
SAME_VOICE = 0.6
F0_MALE_MAX, F0_FEMALE_MIN, F0_CHILD = 165.0, 190.0, 300.0
_KHMER = re.compile(r"[ក-៿]")
_LETTER = re.compile(r"[^\W\d_]")


def khmer_share(titles: list[str]) -> float:
    """Share of titles written mostly in Khmer script."""
    def is_km(t):
        letters = _LETTER.findall(t or "")
        return bool(letters) and len(_KHMER.findall(t)) / len(letters) >= 0.3
    return sum(map(is_km, titles)) / len(titles) if titles else 0.0


def queries(tag: str | None = None) -> list[str]:
    """Search topics from queries.txt. A line 'f: topic' is aimed at women speakers; tag='f' returns only those."""
    out = []
    for line in QUERIES.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        t, q = (line[:1], line[2:].strip()) if line[1:2] == ":" and line[:1] in "fm" else (None, line)
        if tag is None or t == tag:
            out.append(q)
    return out


def pending_women_topics(con) -> int:
    """Channels found by 'f:' topics that are still waiting to be sized or listened to."""
    fq = list(queries("f"))
    if not fq:
        return 0
    return con.execute(f"SELECT COUNT(*) FROM candidates WHERE status IN ('new','sized') AND found_by IN "
                       f"({','.join('?' * len(fq))})", fq).fetchone()[0]


def women_behind(con) -> bool:
    """True while women are more than SCRAPE_MAX_GENDER_GAP behind men, or zero while men exist."""
    g = dict(con.execute("SELECT gender, COUNT(*) FROM speakers WHERE COALESCE(verified, 1)=1 GROUP BY gender").fetchall())
    f, m = g.get("f", 0), g.get("m", 0)
    return f < config.WOMEN and (m - f >= config.MAX_GENDER_GAP or (f == 0 and m > 0))


# ------------------------------------------------------------------ search / size (no models)

def search(con, per_query: int, tag: str | None = None) -> None:
    for q in queries(tag):
        try:
            entries = ytdlp_json(f"ytsearch{per_query}:{q}").get("entries") or []
        except Exception as e:  # noqa: BLE001
            db.say(con, "find", f"search '{q}': FAILED {e}")
            continue
        new = 0
        for e in entries:
            cid = e and e.get("channel_id")
            if not cid:
                continue
            if con.execute("UPDATE candidates SET hits=hits+1 WHERE channel_id=?", (cid,)).rowcount:
                continue
            con.execute("INSERT INTO candidates (channel_id, channel, channel_url, found_by) VALUES (?,?,?,?)",
                        (cid, e.get("channel"), e.get("channel_url") or f"https://www.youtube.com/channel/{cid}", q))
            new += 1
        db.say(con, "find", f"search '{q}': {len(entries)} results, {new} new channels")


def eligible(entries: list[dict]) -> list[dict]:
    rows = [video_row(e) for e in entries]
    return [v for v in rows if v["duration_s"] and config.MIN_VIDEO_S <= v["duration_s"] <= config.MAX_VIDEO_S]


def size(con, limit: int) -> None:
    todo = con.execute("SELECT * FROM candidates WHERE status='new' ORDER BY hits DESC").fetchall()
    if women_behind(con):                         # channels found by women-aimed topics are sized first
        fq = set(queries("f"))
        todo = sorted(todo, key=lambda c: c["found_by"] not in fq)
    for c in todo[: limit or None]:
        try:
            p = subprocess.run([*YTDLP, "--flat-playlist", "-J", "--no-warnings", "--playlist-end", str(LIST_MAX),
                                c["channel_url"].rstrip("/") + "/videos"], capture_output=True, text=True, timeout=600)
            if p.returncode != 0:
                raise RuntimeError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "yt-dlp failed")
            entries = [e for e in json.loads(p.stdout).get("entries") or [] if e]
        except Exception as e:  # noqa: BLE001
            con.execute("UPDATE candidates SET status='error', reason=?, checked_at=? WHERE channel_id=?",
                        (str(e)[:300], now(), c["channel_id"]))
            continue
        vids = eligible(entries)
        km = khmer_share([e.get("title") for e in entries])
        hours = sum(v["duration_s"] for v in vids) / 3600
        status, reason = "sized", None
        if km < MIN_KHMER_TITLES:
            status, reason = "rejected", f"titles not Khmer ({km:.0%})"
        elif hours < MIN_CHANNEL_HOURS or len(vids) < 3:
            status, reason = "too_small", f"{hours:.1f} h in {len(vids)} long videos"
        con.execute("""UPDATE candidates SET khmer_titles=?, eligible_videos=?, eligible_hours=?, probed_videos=?, status=?,
                       reason=?, checked_at=? WHERE channel_id=?""",
                    (km, len(vids), hours, json.dumps([v["url"] for v in vids]), status, reason, now(), c["channel_id"]))
        db.say(con, "find", f"channel {c['channel']}: {status} ({hours:.1f} h in {len(vids)} long videos, "
                            f"Khmer titles {km:.0%}{'; ' + reason if reason else ''})")


# ------------------------------------------------------------------ probe (models)

@lru_cache(maxsize=None)
def _lid():
    from speechbrain.inference.classifiers import EncoderClassifier
    return EncoderClassifier.from_hparams(source="speechbrain/lang-id-voxlingua107-ecapa",
                                          savedir=str(Path.home() / ".cache/speechbrain_voxlingua"),
                                          run_opts={"device": "cpu"})


def is_khmer(pieces: list[np.ndarray]) -> list[bool]:
    import torch
    out = []
    with torch.no_grad():
        for x in pieces:
            out.append(_lid().classify_batch(torch.from_numpy(x).unsqueeze(0))[3][0].startswith("km"))
    return out


def median_f0(pieces: list[np.ndarray]) -> float:
    import pyworld
    from shared.io import SR
    f0 = []
    for x in pieces:
        x = x.astype(np.float64)
        f, t = pyworld.dio(x, SR, f0_floor=50.0, f0_ceil=600.0, frame_period=10.0)
        f = pyworld.stonemask(x, f, t, SR)
        f0.append(f[f > 0])
    v = np.concatenate(f0) if f0 else np.zeros(0)
    return float(np.median(v)) if v.size else 0.0


def sample_videos(urls: list[str]) -> list[str]:
    """Newest, middle and oldest long video: spread over time, so a host who changed is caught."""
    if len(urls) <= 3:
        return urls
    return [urls[0], urls[len(urls) // 2], urls[-1]]


def fetch_sample(url: str, dst: Path) -> Path | None:
    """3 min from minute 2 of the video. Downloading the whole low-bitrate audio and cutting it is much faster than
    yt-dlp's --download-sections (6 s vs ~1 min per video, 2026-11-04)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run([*YTDLP, "-f", "worstaudio[abr>=40]/bestaudio/best", "--no-playlist", "--no-warnings",
                        "-o", f"{dst}.%(ext)s", "--print", "after_move:filepath", "--no-simulate", url],
                       capture_output=True, text=True, timeout=900)
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    if p.returncode != 0 or not lines:
        return None
    full, wav = Path(lines[-1]), dst.with_suffix(".wav")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", "120", "-t", str(SAMPLE_S), "-i", str(full),
                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True, timeout=600)
    full.unlink()
    return wav


def judge(videos: list[dict], known: list[tuple[str, np.ndarray]]) -> dict:
    """videos: per sample {'share', 'centroid', 'km': [bool], 'f0'}. Returns the decision and its numbers."""
    from scraping.link import auto_centroid
    usable = [v for v in videos if v["centroid"] is not None]
    if len(usable) < 2:
        return {"status": "rejected", "reason": "fewer than 2 samples with speech"}
    km = [k for v in usable for k in v["km"]]
    km_share = sum(km) / len(km) if km else 0.0
    shares = [v["share"] for v in usable]
    centroid, consistent = auto_centroid([v["centroid"] for v in usable if v["share"] >= MIN_MAIN_SHARE])
    f0 = float(np.median([v["f0"] for v in usable if v["f0"] > 0])) if any(v["f0"] > 0 for v in usable) else 0.0
    out = {"khmer_lid": km_share, "main_share": float(np.median(shares)), "consistent": consistent, "f0_median": f0,
           "centroid": centroid}
    if km_share < MIN_KM:
        return {**out, "status": "rejected", "reason": f"speech not Khmer ({km_share:.0%})"}
    female = f0 > F0_FEMALE_MIN
    need = 2 if female else max(2, len(usable))                 # men: every sample; women: 2 of 3 (see top)
    if centroid is None or consistent < need:                   # rotating presenters fail here
        return {**out, "status": "rejected", "reason": "no single main voice across videos"}
    if f0 > F0_CHILD:
        return {**out, "status": "rejected", "reason": f"very high voice ({f0:.0f} Hz): may be a child"}
    if F0_MALE_MAX <= f0 <= F0_FEMALE_MIN:
        return {**out, "status": "rejected", "reason": f"gender unclear from F0 ({f0:.0f} Hz)"}
    for name, c in known:
        if float(centroid @ c) >= config.DUP_THRESHOLD:
            return {**out, "status": "rejected", "reason": f"same voice as {name} (cosine {float(centroid @ c):.2f})"}
    return {**out, "status": "accepted", "reason": None, "gender": "f" if f0 > F0_FEMALE_MIN else "m"}


def known_voices(con) -> list[tuple[str, np.ndarray]]:
    rows = con.execute("SELECT speaker_id AS name, centroid FROM speakers WHERE centroid IS NOT NULL UNION ALL "
                       "SELECT channel AS name, centroid FROM candidates WHERE centroid IS NOT NULL "
                       "AND status IN ('accepted','added')").fetchall()
    return [(r["name"], np.frombuffer(r["centroid"], np.float32)) for r in rows]


def probe(con, limit: int) -> None:
    from scraping.link import main_voice, unit
    from scraping.segment import embed, speech_regions
    from shared.io import load_audio
    todo = con.execute("SELECT * FROM candidates WHERE status='sized' ORDER BY eligible_hours DESC").fetchall()
    if women_behind(con):                         # channels found by women-aimed topics are listened to first
        fq = set(queries("f"))
        todo = sorted(todo, key=lambda c: c["found_by"] not in fq)
    from scraping import synthetic
    for c in todo[: limit or None]:
        if synthetic.ai_name(c["channel"]):           # "... AI", "TTS": not a person, no need to listen
            con.execute("UPDATE candidates SET status='rejected', reason=?, checked_at=? WHERE channel_id=?",
                        ("AI voice: channel name says AI/TTS", now(), c["channel_id"]))
            db.say(con, "find", f"skipped channel {c['channel']}: name says AI/TTS")
            continue
        work = PROBE_DIR / c["channel_id"]
        samples = []
        try:
            for i, url in enumerate(sample_videos(json.loads(c["probed_videos"]))):
                wav_path = fetch_sample(url, work / f"s{i}")
                if wav_path is None:
                    continue
                wav = load_audio(wav_path, normalize=False)
                pieces = [wav[s:e] for s, e in speech_regions(wav)]
                if len(pieces) < 3:
                    samples.append({"centroid": None})
                    continue
                emb = embed(pieces)
                labels, main, share = main_voice(emb, np.array([len(x) / 16000 for x in pieces]))
                mine = [x for x, lab in zip(pieces, labels) if lab == main][:12]
                samples.append({"share": share, "centroid": unit(emb[labels == main].mean(axis=0)),
                                "km": is_khmer(mine[:6]), "f0": median_f0(mine)})
            d = judge(samples, known_voices(con))
            ai = synthetic.is_ai(d.get("centroid")) if d["status"] == "accepted" else None
            if ai:
                d = {**d, "status": "rejected", "reason": ai, "gender": None}
        except Exception as e:  # noqa: BLE001
            d = {"status": "error", "reason": str(e)[:300]}
        finally:
            shutil.rmtree(work, ignore_errors=True)
        cen = d.get("centroid")
        con.execute("""UPDATE candidates SET status=?, reason=?, khmer_lid=?, main_share=?, consistent=?, f0_median=?,
                       gender=?, centroid=?, checked_at=? WHERE channel_id=?""",
                    (d["status"], d.get("reason"), d.get("khmer_lid"), d.get("main_share"), d.get("consistent"),
                     d.get("f0_median"), d.get("gender"), cen.astype(np.float32).tobytes() if cen is not None else None,
                     now(), c["channel_id"]))
        extra = f"{d['gender']}, {d['f0_median']:.0f} Hz" if d["status"] == "accepted" else d.get("reason")
        db.say(con, "find", f"listened to channel {c['channel']}: {d['status']} ({extra})")


# ------------------------------------------------------------------ add to sources.csv

def next_ids(existing: set[str], n: int) -> list[str]:
    nums = [int(s[1:]) for s in existing if re.fullmatch(r"S\d+", s)]
    start = max(nums, default=0) + 1
    return [f"S{i:04d}" for i in range(start, start + n)]


def add(con, women: int, men: int) -> None:
    path = config.SOURCES_CSV
    rows = []
    if path.exists():
        with path.open(encoding="utf-8-sig") as f:
            rows, errors = read_sources(csv.DictReader(f))
        if errors:
            sys.exit("fix sources.csv first: " + "; ".join(errors))
    dropped = {r[0] for r in con.execute("SELECT speaker_id FROM speakers WHERE verified=0")}
    have = Counter()
    for spk, g in {(r["speaker_id"], r["gender"]) for r in rows}:
        have[g] += spk not in dropped      # a rejected speaker's place is filled again
    need = {"f": max(women - have["f"], 0), "m": max(men - have["m"], 0)}
    # gender gap: no gender may run more than MAX_GENDER_GAP ahead while the other is still needed; accepted channels
    # of the leading gender wait (status stays 'accepted') and are added once the other catches up
    for g, o in (("m", "f"), ("f", "m")):
        if need[o] > 0:
            need[g] = min(need[g], max(have[o] + config.MAX_GENDER_GAP - have[g], 0))
    taken = {r["url"].rstrip("/") for r in rows}
    ids = iter(next_ids({r["speaker_id"] for r in rows}, 10_000))
    new = []
    for c in con.execute("SELECT * FROM candidates WHERE status='accepted' ORDER BY eligible_hours DESC").fetchall():
        url = c["channel_url"].rstrip("/") + "/videos"
        if need[c["gender"]] <= 0 or url in taken:
            continue
        sid = next(ids)
        new.append({"source_id": f"{sid}-a", "speaker_id": sid, "gender": c["gender"], "url": url, "cc_only": "0",
                    "max_videos": "", "enroll_url": "", "enroll_start_s": "", "enroll_end_s": "",
                    "notes": f"auto {now()[:10]}: search '{c['found_by']}'; F0 {c['f0_median']:.0f} Hz; Khmer "
                             f"{c['khmer_lid']:.0%}; main voice {c['main_share']:.0%}; {c['eligible_hours']:.0f} h listed"})
        need[c["gender"]] -= 1
        con.execute("UPDATE candidates SET status='added', speaker_id=? WHERE channel_id=?", (sid, c["channel_id"]))
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        if write_header:
            w.writeheader()
        w.writerows(new)
    g = Counter(r["gender"] for r in new)
    db.say(con, "find", f"added {len(new)} speakers to sources.csv (f {g['f']}, m {g['m']}); "
                      f"still needed: f {need['f']}, m {need['m']}")


def report(con) -> None:
    for status, n in con.execute("SELECT status, COUNT(*) FROM candidates GROUP BY status ORDER BY 2 DESC"):
        print(f"{status:10s} {n}")
    print("accepted/added by gender:", dict(con.execute(
        "SELECT gender, COUNT(*) FROM candidates WHERE status IN ('accepted','added') GROUP BY gender").fetchall()))
    print("top rejection reasons:")
    reasons = Counter(re.sub(r"\(.*\)|\d+", "", r[0]).strip() for r in con.execute(
        "SELECT reason FROM candidates WHERE status IN ('rejected','too_small','error') AND reason IS NOT NULL"))
    for r, n in reasons.most_common(8):
        print(f"  {n:4d}  {r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all", "search", "size", "probe", "add", "report"])
    ap.add_argument("--per-query", type=int, default=40, help="search results read per query")
    ap.add_argument("--limit", type=int, default=0, help="at most this many channels in size/probe")
    ap.add_argument("--women", type=int, default=config.WOMEN)
    ap.add_argument("--men", type=int, default=config.MEN)
    ap.add_argument("--tag", choices=["f", "m"], help="search only the topics tagged 'f:' or 'm:' in queries.txt")
    a = ap.parse_args()
    with db.connect() as con:
        if a.step in ("all", "search"):
            search(con, a.per_query, a.tag)
        if a.step in ("all", "size"):
            size(con, a.limit)
        if a.step in ("all", "probe"):
            config.use_cpus()
            probe(con, a.limit)
        if a.step in ("all", "add"):
            add(con, a.women, a.men)
        if a.step in ("all", "report"):
            report(con)


if __name__ == "__main__":
    main()
