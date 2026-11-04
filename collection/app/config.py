"""Settings for the recording site. Everything comes from environment variables (or `.env`, lab rule 4).

COLLECTION_DATA_DIR   where audio + the metadata DB live        (default <repo>/data/own_v1)
COLLECTION_PRIVATE_DIR where the encrypted contact details live  (default <repo>/data/own_v1_private)
COLLECTION_SECRET     Fernet key for contact details; generated into PRIVATE_DIR/fernet.key if unset
ADMIN_TOKEN           required for /admin/*; generated into PRIVATE_DIR/admin_token if unset
TARGET_MINUTES        accepted audio wanted per speaker (default 100 = the middle of 1.5-2 h)
QC_CER_MAX            Qwen CER (%) above which a take is flagged for re-reading (default 30)
MAX_TAKES             takes allowed per sentence per speaker (default 3)
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path = REPO / ".env") -> None:
    """Read KEY=value lines from the repo's .env (lab rule 4) without overriding real environment variables."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip("'\"")
            if k and v and k not in os.environ:
                os.environ[k] = v


_load_dotenv()


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


DATA_DIR = _env_path("COLLECTION_DATA_DIR", REPO / "data" / "own_v1")
PRIVATE_DIR = _env_path("COLLECTION_PRIVATE_DIR", REPO / "data" / "own_v1_private")
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "collection.sqlite"
PRIVATE_DB_PATH = PRIVATE_DIR / "private.sqlite"

TARGET_MINUTES = float(os.environ.get("TARGET_MINUTES", "100"))
QC_CER_MAX = float(os.environ.get("QC_CER_MAX", "30"))
MAX_TAKES = int(os.environ.get("MAX_TAKES", "3"))
MAX_UPLOAD_BYTES = 40 * 1024 * 1024  # 40 MB ≈ 3.5 min of 48 kHz 16-bit mono


def _secret_file(name: str, env: str, make) -> str:
    v = os.environ.get(env)
    if v:
        return v
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    f = PRIVATE_DIR / name
    if not f.exists():
        f.write_text(make())
        f.chmod(0o600)
    return f.read_text().strip()


def fernet_key() -> str:
    from cryptography.fernet import Fernet
    return _secret_file("fernet.key", "COLLECTION_SECRET", lambda: Fernet.generate_key().decode())


def admin_token() -> str:
    return _secret_file("admin_token", "ADMIN_TOKEN", lambda: secrets.token_urlsafe(24))
