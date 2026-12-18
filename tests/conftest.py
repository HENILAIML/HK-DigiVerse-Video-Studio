"""Pytest fixtures for HK-DigiVerse-Video-Studio."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture()
def isolated_config(tmp_path: Path, monkeypatch):
    """Create an isolated VideoConfig pointing exclusively at tmp_path."""
    out_dir = tmp_path / "outputs"
    up_dir = tmp_path / "uploads"
    log_dir = tmp_path / "logs"
    hf_dir = tmp_path / "hf_cache"
    hf_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("VIDEO_HOST", "127.0.0.1")
    monkeypatch.setenv("VIDEO_PORT", "5055")
    monkeypatch.setenv("VIDEO_GPU_ID", "1")
    monkeypatch.setenv("VIDEO_HF_HOME", str(hf_dir))
    monkeypatch.setenv("VIDEO_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("VIDEO_UPLOAD_DIR", str(up_dir))
    monkeypatch.setenv("VIDEO_LOG_DIR", str(log_dir))
    monkeypatch.setenv("VIDEO_OFFLINE", "1")
    monkeypatch.setenv("VIDEO_ACCESS_KEY", "")

    import config

    return config.load_config(configure_env=False)


def pytest_runtest_setup(item):
    if "gpu" in item.keywords:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("NOT RUN: CUDA GPU not available on this host.")
