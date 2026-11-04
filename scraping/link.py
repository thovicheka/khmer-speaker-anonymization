"""Step 4: decide, for every segment, whether it is the speaker's voice. Cheap (numpy only on stored embeddings).

    python -m scraping.link                     # every speaker; safe to re-run after changing thresholds
    python -m scraping.link --speaker S0001

How a speaker's voice print is found:
  * 'enroll': a teammate put one video + start/end seconds where only this person talks in sources.csv
    -> the mean embedding of the segments inside that span. Use it for channels with several hosts.
  * 'auto'  : in each video, segments are clustered by voice; the biggest cluster (by speech time) is that video's
    main voice if it holds >= 40 % of the speech. The main voice that agrees best with the other videos' main voices
    is taken (a medoid), averaged with the ones close to it. Fine for one-host channels.
Then segments with cosine >= threshold are 'accepted', the voice print is re-estimated from them once, and segments
are assigned again. Finally voice prints of different speakers are compared: a very close pair may be one person
under two IDs, which would leak between train and test.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scraping import config, db  # noqa: E402


def unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-9)


def main_voice(emb: np.ndarray, durs: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Cluster one video's segments. Returns (labels, main label, main cluster's share of the speech time)."""
    if len(emb) == 0:
        return np.zeros(0, int), -1, 0.0
    if len(emb) == 1:
        return np.zeros(1, int), 0, 1.0
    from sklearn.cluster import AgglomerativeClustering
    labels = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                     distance_threshold=config.CLUSTER_DIST).fit_predict(emb)
    time = np.bincount(labels, weights=durs)
    main = int(time.argmax())
    return labels, main, float(time[main] / time.sum())


def auto_centroid(video_centroids: list[np.ndarray]) -> tuple[np.ndarray | None, int]:
    """Medoid of the per-video main voices, averaged with those within cosine 0.5 of it."""
    if not video_centroids:
        return None, 0
    c = np.stack(video_centroids)
    sims = c @ c.T
    medoid = c[int(sims.mean(axis=1).argmax())]
    close = c[c @ medoid >= 0.5]
    return unit(close.mean(axis=0)), len(close)


def enroll_centroid(emb: np.ndarray, starts: np.ndarray, ends: np.ndarray, span: tuple[float, float]) -> np.ndarray | None:
    inside = (starts >= span[0] - 0.5) & (ends <= span[1] + 0.5)
    return unit(emb[inside].mean(axis=0)) if inside.any() else None


def assign(sims: np.ndarray, distorted: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(distorted, "distorted", np.where(sims >= threshold, "accepted", "other_voice"))


def link_speaker(con, spk) -> dict:
    vids = con.execute("""SELECT v.*, s.enroll_url, s.enroll_start_s, s.enroll_end_s FROM videos v
                          JOIN sources s ON s.source_id=v.source_id
                          WHERE v.speaker_id=? AND v.status='segmented' ORDER BY v.position""", (spk["speaker_id"],)).fetchall()
    data, video_centroids, enrolled = [], [], None
    for v in vids:
        segs = con.execute("SELECT clip_id, idx, start_s, end_s, dur_s, status FROM segments WHERE video_key=? ORDER BY idx",
                           (v["video_key"],)).fetchall()
        emb = np.load(config.EMB_DIR / f"{db.safe_key(v['video_key'])}.npy")
        durs = np.array([s["dur_s"] for s in segs])
        labels, main, share = main_voice(emb, durs)
        con.executemany("UPDATE segments SET cluster=? WHERE clip_id=?",
                        [(int(lab), s["clip_id"]) for lab, s in zip(labels, segs)])
        con.execute("UPDATE videos SET main_share=? WHERE video_key=?", (share, v["video_key"]))
        if share >= config.DOMINANT_MIN_SHARE:
            video_centroids.append(unit(emb[labels == main].mean(axis=0)))
        if v["position"] == -1 and v["enroll_start_s"] is not None and enrolled is None:
            enrolled = enroll_centroid(emb, np.array([s["start_s"] for s in segs]), np.array([s["end_s"] for s in segs]),
                                       (v["enroll_start_s"], v["enroll_end_s"]))
        data.append((segs, emb))
    if enrolled is not None:
        centroid, method, voted = enrolled, "enroll", 0
    else:
        centroid, voted = auto_centroid(video_centroids)
        method = "auto"
    if centroid is None:
        return {"speaker_id": spk["speaker_id"], "videos": len(vids), "hours": 0.0, "method": None}
    threshold = spk["sim_threshold"] or config.SIM_THRESHOLD
    all_emb = np.concatenate([e for _, e in data]) if data else np.zeros((0, 192))
    distorted = np.array([s["status"] == "distorted" for segs, _ in data for s in segs], dtype=bool)
    status = assign(all_emb @ centroid, distorted, threshold)
    if (status == "accepted").any():      # one refinement pass from the accepted segments themselves
        centroid = unit(all_emb[status == "accepted"].mean(axis=0))
    sims = all_emb @ centroid
    status = assign(sims, distorted, threshold)
    ids = [s["clip_id"] for segs, _ in data for s in segs]
    con.executemany("UPDATE segments SET sim=?, status=? WHERE clip_id=?",
                    [(float(x), str(st), cid) for x, st, cid in zip(sims, status, ids)])
    con.execute("UPDATE speakers SET centroid=?, method=?, n_videos_voted=? WHERE speaker_id=?",
                (centroid.astype(np.float32).tobytes(), method, voted, spk["speaker_id"]))
    return {"speaker_id": spk["speaker_id"], "videos": len(vids), "method": method,
            "hours": db.accepted_hours(con, spk["speaker_id"])}


def duplicate_pairs(con) -> list[tuple[str, str, float]]:
    rows = con.execute("SELECT speaker_id, centroid FROM speakers WHERE centroid IS NOT NULL AND COALESCE(verified, 1)=1"
                       ).fetchall()
    if len(rows) < 2:
        return []
    c = np.stack([np.frombuffer(r["centroid"], np.float32) for r in rows])
    sims = c @ c.T
    i, j = np.where(np.triu(sims, 1) >= config.DUP_THRESHOLD)
    return [(rows[a]["speaker_id"], rows[b]["speaker_id"], float(sims[a, b])) for a, b in zip(i, j)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", action="append")
    a = ap.parse_args()
    with db.connect() as con:
        spks = con.execute("SELECT * FROM speakers ORDER BY speaker_id").fetchall()
        for spk in spks:
            if a.speaker and spk["speaker_id"] not in a.speaker:
                continue
            r = link_speaker(con, spk)
            if r["method"] is None:
                db.say(con, "link", f"no voice print yet ({r['videos']} segmented videos; "
                                    "no video has one clear main voice: add an enrolment clip in sources.csv)", r["speaker_id"])
                continue
            db.say(con, "link", f"{r['hours']:.2f} / {config.TARGET_HOURS} h accepted from {r['videos']} videos "
                                f"[{r['method']}]", r["speaker_id"])
        for x, y, s in duplicate_pairs(con):
            db.say(con, "link", f"WARNING: {x} and {y} sound like the same person (cosine {s:.2f}): listen before using both")


if __name__ == "__main__":
    main()
