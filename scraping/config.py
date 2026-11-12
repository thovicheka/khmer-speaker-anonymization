"""Settings for the scraping pipeline. Everything comes from environment variables (or `.env`, lab rule 4).

SCRAPE_DATA_DIR        where raw audio, embeddings, clips and the DB live      (default <repo>/data/scraped_v1)
SCRAPE_SOURCES         the team's source list (CSV, see sources.example.csv)    (default <DATA_DIR>/sources.csv)
SCRAPE_TARGET_HOURS    accepted audio wanted per speaker                        (default 2.0)
SCRAPE_MIN_HOURS       a speaker below this is left out of the export           (default 1.0)
SCRAPE_RAW_FACTOR      download at most TARGET_HOURS x this of raw audio per speaker before `link` measures the yield
                       (default 3.0: vlogs with music and guests keep roughly a third to two thirds)
SCRAPE_RAW_MAX_HOURS   hard cap on raw audio downloaded per speaker (default 3.0, team leader 2026-11-05): when it is
                       reached the speaker gets no more videos; what was downloaded is processed, and the speaker
                       counts as done with >= SCRAPE_MIN_HOURS kept, or is dropped and replaced with less
SCRAPE_KEPT_MAX_HOURS  at most this much kept speech per speaker goes into the dataset (default 2.5, team leader
                       2026-11-05); pieces are taken in turn from every video (db.spread) and only those are transcribed
SCRAPE_SIM_THRESHOLD   ECAPA cosine to the speaker's voice print needed to keep a segment (default 0.70, team leader 2026-11-06; was 0.55)
SCRAPE_AI_VOICE_SIM    cosine to a known TTS voice at which a channel counts as an AI voice (default 0.80, synthetic.py)
SCRAPE_SLEEP           seconds yt-dlp waits between downloads, to be polite to the site (default 5)
SCRAPE_WOMEN, SCRAPE_MEN  speakers wanted per gender (default 50 / 50; the team leader's first goal, 2026-11-04)
SCRAPE_DASHBOARD_TOKEN    password for the progress website (dashboard.py); generated into DATA_DIR if unset
SCRAPE_WORKERS         videos processed at the same time by segment.py (default 0 = automatic from free cores and RAM)
SCRAPE_KEEP_CPUS       cores always left free for the recording site and the system (default 3)
SCRAPE_KEEP_RAM_GB     RAM always left free; no new video starts below it (default 3)
SCRAPE_MAX_GENDER_GAP  a gender may be at most this many speakers ahead while the other is still needed (default 10)
SCRAPE_TORCH_THREADS   threads for one big model (probe, ASR); default all cores minus SCRAPE_KEEP_CPUS
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = REPO / ".env") -> None:
    """Read KEY=value lines from the repo's .env (lab rule 4) without overriding real environment variables.
    Comments must be on their own lines (values may contain '#')."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip("'\"")
        if k and v and k not in os.environ:
            os.environ[k] = v


_load_dotenv()


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


DATA_DIR = _env_path("SCRAPE_DATA_DIR", REPO / "data" / "scraped_v1")
SOURCES_CSV = _env_path("SCRAPE_SOURCES", DATA_DIR / "sources.csv")   # next to the data: auto mode edits it
RAW_DIR = DATA_DIR / "raw"          # <platform>/<id>.wav + <id>.info.json (yt-dlp's metadata = the provenance)
EMB_DIR = DATA_DIR / "emb"          # <video_key>.npy, one ECAPA row per segment
CLIPS_DIR = DATA_DIR / "clips"      # written by export_manifest: <speaker_id>/<clip_id>.wav
REVIEW_DIR = DATA_DIR / "review"    # listening pages for teammates
DB_PATH = DATA_DIR / "scraped.sqlite"
DATASET = DATA_DIR.name              # R2 folder name: datasets/<DATASET>/ (scraped_v1, chosen_v1, ...)
SITE_NAME = os.environ.get("SCRAPE_SITE_NAME", "")   # dashboard name; empty = the default "Khmer scraping"
SITE_MODE = os.environ.get("SCRAPE_SITE_MODE", "")   # "chosen": a team-picked list (no search, no 50/50 history pages)

TARGET_HOURS = float(os.environ.get("SCRAPE_TARGET_HOURS", "2.0"))
MIN_HOURS = float(os.environ.get("SCRAPE_MIN_HOURS", "1.0"))
RAW_FACTOR = float(os.environ.get("SCRAPE_RAW_FACTOR", "3.0"))
RAW_MAX_HOURS = float(os.environ.get("SCRAPE_RAW_MAX_HOURS", "3.0"))   # hard cap per speaker (team leader, 2026-11-05)
KEPT_MAX_HOURS = float(os.environ.get("SCRAPE_KEPT_MAX_HOURS", "2.5"))  # speech used per speaker (team leader, 2026-11-05)
SIM_THRESHOLD = float(os.environ.get("SCRAPE_SIM_THRESHOLD", "0.70"))   # team leader, 2026-11-06 (was 0.55)
SLEEP_S = int(os.environ.get("SCRAPE_SLEEP", "5"))
WOMEN = int(os.environ.get("SCRAPE_WOMEN", "50"))
MAX_GENDER_GAP = int(os.environ.get("SCRAPE_MAX_GENDER_GAP", "10"))
MEN = int(os.environ.get("SCRAPE_MEN", "50"))

# videos outside this length are skipped at discovery (Shorts are too short to cluster; 3 h+ streams are mostly chat)
MIN_VIDEO_S = 120
MAX_VIDEO_S = int(float(os.environ.get("SCRAPE_MAX_VIDEO_H", "3")) * 3600)   # chosen_v1 allows long live streams
# segments: Silero VAD regions cut to this range (a typical corpus utterance)
SEG_MIN_S = 2.0
SEG_MAX_S = 15.0
# per-video clustering (cosine distance, average linkage); the biggest cluster by speech time is the video's main voice
CLUSTER_DIST = 0.6
DOMINANT_MIN_SHARE = 0.4    # main voice must hold >= 40 % of the speech, else the video is a group talk and gets no vote
CLIP_RATIO_MAX = 0.01       # share of samples at full scale above which a segment counts as distorted
AI_VOICE_SIM = float(os.environ.get("SCRAPE_AI_VOICE_SIM", "0.80"))   # synthetic.py: cosine to a TTS voice
DUP_THRESHOLD = 0.75        # two speakers whose voice prints are this close may be the same person


# ---- how much of the machine the pipeline may use (the Kali box is shared with the recording site) ----
WORKERS = int(os.environ.get("SCRAPE_WORKERS", "0"))
KEEP_CPUS = int(os.environ.get("SCRAPE_KEEP_CPUS", "3"))
KEEP_RAM_GB = float(os.environ.get("SCRAPE_KEEP_RAM_GB", "3"))
WORKER_RAM_GB = 1.5        # measured ~1 GB per segment worker on a 95-min video; 3-h videos need more [estimate]


def mem_available_gb() -> float:
    """MemAvailable from /proc/meminfo (Linux); a large number elsewhere so nothing blocks on the Mac."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 1e9


def worker_count() -> int:
    """SCRAPE_WORKERS if set, else as many as the free cores and free RAM allow, keeping the reserve."""
    if WORKERS > 0:
        return WORKERS
    by_cpu = (os.cpu_count() or 1) - KEEP_CPUS
    by_ram = int((mem_available_gb() - KEEP_RAM_GB) // WORKER_RAM_GB)
    return max(1, min(by_cpu, by_ram, 8))


def use_cpus() -> int:
    """Cap torch's threads for one big model (ASR, language ID) at all cores minus SCRAPE_KEEP_CPUS."""
    n = int(os.environ.get("SCRAPE_TORCH_THREADS", "0")) or max(1, (os.cpu_count() or 1) - KEEP_CPUS)
    try:
        import torch
        torch.set_num_threads(n)
    except ImportError:
        pass
    return n


def die_with_parent() -> None:
    """Linux: ask the kernel to stop this process when its parent dies, so killing auto.py (or segment.py) never
    leaves orphan steps or workers running. Used as subprocess preexec_fn and as the segment worker initializer."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)    # 1 = PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass                                                                 # not Linux (the Mac): nothing to do
