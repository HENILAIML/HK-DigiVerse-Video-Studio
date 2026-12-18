"""Configuration and pre-torch CUDA visibility setup for HK-DigiVerse-Video-Studio.

IMPORTANT: This module MUST NOT import torch. It configures CUDA_VISIBLE_DEVICES
and HF_HOME from VIDEO_* environment variables before any PyTorch import occurs.
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import shutil
import subprocess
from dataclasses import dataclass

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load only this project's local .env file; never read parent or image-app .env files.
_LOCAL_ENV_PATH = BASE_DIR / ".env"
if _LOCAL_ENV_PATH.is_file():
    load_dotenv(_LOCAL_ENV_PATH, override=False)

DEFAULT_MODEL_ID = "Lightricks/LTX-Video-0.9.5"
DEFAULT_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"
REQUIRED_CACHE_DISK_GB = 28.0
MIN_OUTPUT_DISK_GB = 1.0


def _resolve_dir(raw_value: str | None, default_rel: str) -> Path:
    """Resolve a configured directory path relative to BASE_DIR when not absolute."""
    text = (raw_value or "").strip()
    path = Path(text) if text else (BASE_DIR / default_rel)
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_hf_home(raw_value: str | None = None) -> Path:
    """Return the Hugging Face cache directory without modifying or deleting its contents."""
    explicit = (raw_value if raw_value is not None else os.environ.get("VIDEO_HF_HOME", "")).strip()
    if explicit:
        hf_home = Path(explicit).expanduser()
        if not hf_home.is_absolute():
            hf_home = (BASE_DIR / hf_home).resolve()
    elif os.environ.get("HF_HOME", "").strip():
        hf_home = Path(os.environ["HF_HOME"]).expanduser()
    else:
        hf_home = Path.home() / ".cache" / "huggingface"
    return hf_home


def detect_preferred_gpu_id() -> str:
    """Pick a free GPU using nvidia-smi without importing torch.

    If GPU 0 is busy (e.g., hosting the image app) and GPU 1 exists with lower memory usage,
    select GPU 1; otherwise choose the GPU with the lowest used VRAM, or "0" on single-GPU systems.
    """
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return "0"
    try:
        proc = subprocess.run(
            [nvsmi, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return "0"
        gpus: list[tuple[int, int]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                used_mb = int(float(parts[1])) if parts[1].replace(".", "", 1).isdigit() else 0
                gpus.append((int(parts[0]), used_mb))
        if not gpus:
            return "0"
        if len(gpus) > 1:
            gpu0_used = next((u for idx, u in gpus if idx == 0), 0)
            if gpu0_used > 512:
                others = [pair for pair in gpus if pair[0] != 0]
                best_other = min(others, key=lambda x: x[1])
                return str(best_other[0])
        best = min(gpus, key=lambda x: x[1])
        return str(best[0])
    except Exception:
        return "0"


def configure_cuda_visibility(video_gpu_id: str | None = None) -> str:
    """Set CUDA_VISIBLE_DEVICES from VIDEO_GPU_ID before torch is imported."""
    raw = (video_gpu_id if video_gpu_id is not None else os.environ.get("VIDEO_GPU_ID", "auto")).strip()
    if not raw or raw.lower() == "auto":
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
            return os.environ["CUDA_VISIBLE_DEVICES"].strip()
        chosen = detect_preferred_gpu_id()
    else:
        chosen = raw
    os.environ["CUDA_VISIBLE_DEVICES"] = chosen
    return chosen


def _parse_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class VideoConfig:
    """Immutable snapshot of VIDEO_* application settings."""

    host: str
    port: int
    gpu_id: str
    cuda_visible_devices: str
    hf_home: Path
    model_id: str
    output_dir: Path
    upload_dir: Path
    log_dir: Path
    offline_mode: str
    idle_unload_minutes: float
    access_key: str
    dtype_pref: str
    vae_dtype_pref: str
    max_upload_mb: int


def load_config(*, configure_env: bool = True) -> VideoConfig:
    """Read VIDEO_* environment variables into a VideoConfig instance."""
    gpu_id_raw = os.environ.get("VIDEO_GPU_ID", "auto").strip() or "auto"
    cuda_vis = configure_cuda_visibility(gpu_id_raw) if configure_env else os.environ.get("CUDA_VISIBLE_DEVICES", "")

    hf_home = resolve_hf_home()
    if configure_env:
        os.environ.setdefault("HF_HOME", str(hf_home))

    offline = os.environ.get("VIDEO_OFFLINE", "auto").strip().lower() or "auto"
    if configure_env and offline in ("1", "true", "yes", "on"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return VideoConfig(
        host=os.environ.get("VIDEO_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=_parse_int("VIDEO_PORT", 5001),
        gpu_id=gpu_id_raw,
        cuda_visible_devices=cuda_vis,
        hf_home=hf_home,
        model_id=os.environ.get("VIDEO_MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID,
        output_dir=_resolve_dir(os.environ.get("VIDEO_OUTPUT_DIR"), "outputs"),
        upload_dir=_resolve_dir(os.environ.get("VIDEO_UPLOAD_DIR"), "uploads"),
        log_dir=_resolve_dir(os.environ.get("VIDEO_LOG_DIR"), "logs"),
        offline_mode=offline,
        idle_unload_minutes=max(0.0, _parse_float("VIDEO_IDLE_UNLOAD_MINUTES", 15.0)),
        access_key=os.environ.get("VIDEO_ACCESS_KEY", "").strip(),
        dtype_pref=os.environ.get("VIDEO_DTYPE", "auto").strip().lower() or "auto",
        vae_dtype_pref=os.environ.get("VIDEO_VAE_DTYPE", "auto").strip().lower() or "auto",
        max_upload_mb=max(1, _parse_int("VIDEO_MAX_UPLOAD_MB", 16)),
    )


def setup_logging(log_dir: Path) -> logging.Logger:
    """Configure a dedicated rotating log file for HK-DigiVerse-Video-Studio."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("hk_video_studio")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    log_file = (log_dir / "video_studio.log").resolve()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # Avoid duplicating handlers if called repeatedly in tests.
    existing_files = {
        getattr(h, "baseFilename", None)
        for h in logger.handlers
        if isinstance(h, RotatingFileHandler)
    }
    if str(log_file) not in existing_files:
        for h in list(logger.handlers):
            logger.removeHandler(h)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    return logger


CONFIG = load_config(configure_env=True)
LOGGER = setup_logging(CONFIG.log_dir)
