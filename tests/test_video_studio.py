"""Comprehensive test suite for HK-DigiVerse-Video-Studio."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import pytest

import app as app_module
import config
from job_manager import VideoJobManager
from memory_plan import MemorySnapshot, run_job_preflight, validate_ltx_dimensions
from model_loader import VideoModelManager, check_model_cache
import video_io


def _make_png_bytes(width: int = 64, height: int = 64, color=(40, 120, 200)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_frames(count: int = 9, width: int = 128, height: int = 128) -> list[Image.Image]:
    frames = []
    for i in range(count):
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :, 0] = (20 + i * 22) % 255
        arr[:, :, 1] = 90
        arr[10 + i * 4 : 40 + i * 4, 20:60, 2] = 220
        frames.append(Image.fromarray(arr, mode="RGB"))
    return frames


def test_01_flask_starts_lazy_no_gpu(isolated_config):
    """1. Flask app starts cleanly with no model loaded and no GPU required."""
    flask_app = app_module.create_app(cfg=isolated_config, start_idle_monitor=False)
    client = flask_app.test_client()

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b"HK-DigiVerse Video Studio" in home_resp.data

    st_resp = client.get("/api/status")
    assert st_resp.status_code == 200
    data = st_resp.get_json()
    assert data["loaded"] is False
    assert data["status"] == "unloaded"


def test_02_separate_video_config_and_dirs(tmp_path: Path, monkeypatch):
    """2. Config uses VIDEO_* prefixes, port 5001 default, and separate folders."""
    for k in (
        "VIDEO_PORT",
        "VIDEO_HOST",
        "VIDEO_GPU_ID",
        "VIDEO_OUTPUT_DIR",
        "VIDEO_UPLOAD_DIR",
        "VIDEO_LOG_DIR",
        "VIDEO_HF_HOME",
        "VIDEO_ACCESS_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("VIDEO_OUTPUT_DIR", str(tmp_path / "v_out"))
    monkeypatch.setenv("VIDEO_UPLOAD_DIR", str(tmp_path / "v_up"))
    monkeypatch.setenv("VIDEO_LOG_DIR", str(tmp_path / "v_log"))
    monkeypatch.setenv("VIDEO_GPU_ID", "1")

    cfg = config.load_config(configure_env=False)
    assert cfg.port == 5001
    assert cfg.host == "127.0.0.1"
    assert cfg.gpu_id == "1"
    assert cfg.model_id == "Lightricks/LTX-Video-0.9.5"
    assert cfg.output_dir.is_dir()
    assert cfg.upload_dir.is_dir()
    assert cfg.log_dir.is_dir()
    assert "company_imagegen" not in str(cfg.output_dir).lower()


def test_03_no_flux_or_image_project_imports():
    """3. Grep check: zero FLUX or image-project imports/references in video project code."""
    project_root = Path(__file__).resolve().parent.parent
    forbidden_tokens = ("flux", "company_imagegen", "image-ai-agent", "image_service", "fastapi")
    py_files = [
        p
        for p in project_root.rglob("*.py")
        if "tests" not in p.parts and "__pycache__" not in p.parts
    ]
    assert py_files
    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8").lower()
        for token in forbidden_tokens:
            assert token not in text, f"Forbidden token '{token}' found in {py_file}"


def test_04_model_cache_detection(tmp_path: Path):
    """4. Cache detector distinguishes uncached, incomplete, and complete HF snapshots."""
    hf_home = tmp_path / "hf"
    model_id = "Lightricks/LTX-Video-0.9.5"

    missing = check_model_cache(model_id, hf_home)
    assert missing["cached"] is False

    snap = hf_home / "hub" / "models--Lightricks--LTX-Video-0.9.5" / "snapshots" / "rev123"
    snap.mkdir(parents=True)
    (snap / "model_index.json").write_text("{}", encoding="utf-8")
    for comp in ("transformer", "vae", "text_encoder", "tokenizer", "scheduler"):
        (snap / comp).mkdir()
    # Missing weight files inside transformer/vae/text_encoder -> still incomplete
    partial = check_model_cache(model_id, hf_home)
    assert partial["cached"] is False
    assert any("weights" in item for item in partial["missing_components"])

    for comp in ("transformer", "vae", "text_encoder"):
        (snap / comp / "model.safetensors").write_bytes(b"stub-weights")
    complete = check_model_cache(model_id, hf_home)
    assert complete["cached"] is True
    assert complete["offline_ready"] is True
    assert complete["snapshot_path"] == str(snap)


def test_06_preflight_refuses_oversized_and_invalid_rules(isolated_config):
    """6. Preflight enforces LTX geometry rules and refuses too-big VRAM/RAM/disk jobs."""
    with pytest.raises(ValueError, match="divisible by 32"):
        validate_ltx_dimensions(700, 480, 49, 24, 30, 3.0)

    with pytest.raises(ValueError, match="8n \\+ 1"):
        validate_ltx_dimensions(704, 480, 50, 24, 30, 3.0)

    tight_gpu = MemorySnapshot(
        cuda_available=True,
        gpu_name="Tesla T4",
        vram_total_gb=14.5,
        vram_free_gb=5.0,
        vram_allocated_gb=0.0,
        ram_total_gb=30.0,
        ram_avail_gb=16.0,
        disk_free_gb=20.0,
        cache_disk_free_gb=20.0,
    )
    with pytest.raises(ValueError, match="exceeding available VRAM"):
        run_job_preflight(
            width=1024,
            height=576,
            num_frames=161,
            fps=24,
            steps=30,
            guidance_scale=3.0,
            snapshot=tight_gpu,
            model_loaded=False,
        )

    low_disk = MemorySnapshot(
        cuda_available=True,
        gpu_name="Tesla T4",
        vram_total_gb=14.5,
        vram_free_gb=14.0,
        vram_allocated_gb=0.0,
        ram_total_gb=30.0,
        ram_avail_gb=16.0,
        disk_free_gb=0.1,
        cache_disk_free_gb=0.1,
    )
    with pytest.raises(ValueError, match="Insufficient disk space"):
        run_job_preflight(
            width=512,
            height=320,
            num_frames=25,
            fps=24,
            steps=20,
            guidance_scale=3.0,
            snapshot=low_disk,
            model_loaded=True,
        )


def test_07_oom_handling_mocked(isolated_config, monkeypatch):
    """7. OOM handling (mocked): catches CUDA OOM, frees memory, keeps Flask app alive."""

    class FakeOOMManager(VideoModelManager):
        def is_loaded(self) -> bool:
            return True

        def get_status(self):
            st = super().get_status()
            st["loaded"] = True
            st["status"] = "loaded"
            return st

        def run_t2v_inference(self, **kwargs):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(
        "job_manager.get_memory_snapshot",
        lambda *args, **kwargs: MemorySnapshot(True, "Mock T4", 14.5, 13.5, 1.0, 32.0, 20.0, 40.0, 40.0),
    )

    mm = FakeOOMManager(cfg_getter=lambda: isolated_config)
    jm = VideoJobManager(model_manager=mm, cfg_getter=lambda: isolated_config)
    flask_app = app_module.create_app(
        cfg=isolated_config, model_manager=mm, job_manager=jm, start_idle_monitor=False
    )
    client = flask_app.test_client()

    resp = client.post(
        "/api/generate/text",
        json={"prompt": "A boat on water", "width": 512, "height": 320, "num_frames": 25, "steps": 10},
    )
    assert resp.status_code == 202
    job_id = resp.get_json()["job_id"]

    final = None
    for _ in range(30):
        poll = client.get(f"/api/jobs/{job_id}").get_json()
        if poll["status"] in ("completed", "failed", "cancelled"):
            final = poll
            break
        time.sleep(0.05)

    assert final is not None
    assert final["status"] == "failed"
    assert "out of memory" in final["error"].lower()
    # App remains responsive after OOM
    assert client.get("/api/status").status_code == 200


def test_10_output_saving_and_video_verification_mocked(isolated_config):
    """10. Output saving + video verification checks (mocked frames / metadata checks)."""
    frames = _make_synthetic_frames(count=9, width=128, height=128)
    quality = video_io.check_frames_quality(frames)
    assert quality["ok"] is True
    assert quality["all_identical"] is False

    black_frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(9)]
    black_q = video_io.check_frames_quality(black_frames)
    assert black_q["ok"] is False
    assert black_q["reason"] == "all_black"

    identical_frame = np.asarray(_make_synthetic_frames(count=1, width=64, height=64)[0])
    ident_q = video_io.check_frames_quality([identical_frame.copy() for _ in range(9)])
    assert ident_q["ok"] is True
    assert ident_q["all_identical"] is True

    mp4_path = isolated_config.output_dir / "vid_test.mp4"
    json_path = isolated_config.output_dir / "vid_test.json"
    video_io.save_video_metadata(
        json_path,
        {
            "filename": "vid_test.mp4",
            "mode": "text",
            "prompt": "test prompt",
            "width": 128,
            "height": 128,
            "num_frames": 9,
            "fps": 24,
            "seed": 123,
        },
    )
    assert json_path.is_file()

    # Run full H.264 encode + verify_video_file when an H.264 encoder is available
    try:
        video_io.save_h264_mp4(frames, mp4_path, fps=24)
    except RuntimeError as exc:
        if "ffmpeg" in str(exc).lower() or "h.264" in str(exc).lower():
            recent_without_mp4 = video_io.list_recent_videos(isolated_config.output_dir)
            assert recent_without_mp4 == []
            return
        raise

    verified = video_io.verify_video_file(mp4_path, 128, 128, 9, 24)
    assert verified["frames"] == 9
    assert verified["width"] == 128
    recent = video_io.list_recent_videos(isolated_config.output_dir)
    assert len(recent) == 1
    assert recent[0]["filename"] == "vid_test.mp4"


def test_11_upload_validation_and_output_path_traversal(isolated_config):
    """11. Upload validation (png/jpg/webp, Pillow check, size limit) & output path traversal block."""
    flask_app = app_module.create_app(cfg=isolated_config, start_idle_monitor=False)
    client = flask_app.test_client()

    # Bad extension
    bad_ext = client.post(
        "/api/generate/image",
        data={"prompt": "animate", "image": (BytesIO(b"not-an-image"), "evil.txt")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400
    assert "Unsupported image format" in bad_ext.get_json()["error"]

    # Fake PNG bytes (fails Pillow check)
    bad_pil = client.post(
        "/api/generate/image",
        data={"prompt": "animate", "image": (BytesIO(b"not-a-real-png"), "fake.png")},
        content_type="multipart/form-data",
    )
    assert bad_pil.status_code == 400
    assert "Corrupted or unreadable" in bad_pil.get_json()["error"]

    # Oversized upload (> max_upload_mb)
    small_cfg = config.VideoConfig(**{**isolated_config.__dict__, "max_upload_mb": 1})
    small_app = app_module.create_app(cfg=small_cfg, start_idle_monitor=False)
    small_client = small_app.test_client()
    big_bytes = _make_png_bytes() + (b"\x00" * (1024 * 1024 + 32))
    too_big = small_client.post(
        "/api/generate/image",
        data={"prompt": "animate", "image": (BytesIO(big_bytes), "big.png")},
        content_type="multipart/form-data",
    )
    assert too_big.status_code == 400
    assert "maximum upload limit" in too_big.get_json()["error"]

    # Path traversal blocked on /outputs/
    trav = client.get("/outputs/..%2Fconfig.py")
    assert trav.status_code == 400


def test_12_status_job_endpoints_mocked_and_access_key(tmp_path: Path, monkeypatch):
    """12. Status, job lifecycle (mocked inference), and optional VIDEO_ACCESS_KEY auth."""
    monkeypatch.setenv("VIDEO_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("VIDEO_UPLOAD_DIR", str(tmp_path / "up"))
    monkeypatch.setenv("VIDEO_LOG_DIR", str(tmp_path / "log"))
    monkeypatch.setenv("VIDEO_HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("VIDEO_ACCESS_KEY", "secret-video-key")
    cfg = config.load_config(configure_env=False)

    class FakeSuccessManager(VideoModelManager):
        def is_loaded(self) -> bool:
            return True

        def get_status(self):
            st = super().get_status()
            st["loaded"] = True
            st["status"] = "loaded"
            return st

        def run_t2v_inference(self, **kwargs):
            cb = kwargs.get("step_callback")
            if cb:
                class _DummyPipe:
                    _interrupt = False
                cb(_DummyPipe(), 0, 0, {})
            return _make_synthetic_frames(count=9, width=128, height=128)

    monkeypatch.setattr(
        "job_manager.get_memory_snapshot",
        lambda *args, **kwargs: MemorySnapshot(True, "Mock T4", 14.5, 13.5, 1.0, 32.0, 20.0, 40.0, 40.0),
    )
    monkeypatch.setattr(
        "job_manager.save_h264_mp4",
        lambda frames, out_path, fps: out_path.write_bytes(b"fake-h264-bytes-for-mock-test") or "mock-encoder",
    )

    mm = FakeSuccessManager(cfg_getter=lambda: cfg)
    jm = VideoJobManager(model_manager=mm, cfg_getter=lambda: cfg)
    flask_app = app_module.create_app(cfg=cfg, model_manager=mm, job_manager=jm, start_idle_monitor=False)
    client = flask_app.test_client()

    # Unauthorized without VIDEO_ACCESS_KEY
    assert client.get("/api/status").status_code == 401
    # Authorized with header
    headers = {"X-Access-Key": "secret-video-key"}
    assert client.get("/api/status", headers=headers).status_code == 200

    gen = client.post(
        "/api/generate/text",
        headers=headers,
        json={"prompt": "A sunrise over calm mountains", "width": 512, "height": 320, "num_frames": 25, "steps": 1},
    )
    assert gen.status_code == 202
    job_id = gen.get_json()["job_id"]

    final = None
    for _ in range(30):
        poll = client.get(f"/api/jobs/{job_id}", headers=headers).get_json()
        if poll["status"] in ("completed", "failed", "cancelled"):
            final = poll
            break
        time.sleep(0.05)

    assert final is not None
    assert final["status"] == "completed"
    assert final["step"] == 1
    video_url = final["result"]["video_url"]
    assert client.get(video_url).status_code == 401
    assert client.get(video_url, headers=headers).status_code == 200


def test_13b_unload_clears_state_mocked(isolated_config):
    """13 (mocked complement). Unload clears pipelines and resets state to unloaded."""
    mm = VideoModelManager(cfg_getter=lambda: isolated_config)
    mm._t2v_pipe = object()
    mm._i2v_pipe = object()
    mm._status = "loaded"
    assert mm.is_loaded() is True

    status = mm.unload_model()
    assert status["loaded"] is False
    assert status["status"] == "unloaded"
    assert "unload_memory_delta" in status


@pytest.mark.gpu
def test_05_real_model_loading_gpu(isolated_config, monkeypatch):
    """5. Real GPU model load from HF cache (skipped when no CUDA GPU is present)."""
    import torch

    monkeypatch.setenv("VIDEO_OFFLINE", "auto")
    cfg = config.load_config(configure_env=False)
    mm = VideoModelManager(cfg_getter=lambda: cfg)
    try:
        st = mm.load_model(run_calibration=True)
        assert st["loaded"] is True
        t2v, i2v = mm.get_pipelines()
        assert t2v.transformer is i2v.transformer
        assert t2v.vae is i2v.vae
        assert torch.cuda.memory_allocated(0) >= 0
    finally:
        mm.unload_model()


@pytest.mark.gpu
def test_08_real_text_to_video_gpu(tmp_path: Path):
    """8. Real GPU Text-to-Video generation + H.264 verification."""
    cfg = config.load_config(configure_env=False)
    mm = VideoModelManager(cfg_getter=lambda: cfg)
    jm = VideoJobManager(model_manager=mm, cfg_getter=lambda: cfg)
    try:
        mm.load_model(run_calibration=True)
        job = jm.submit_job(
            mode="text",
            prompt="A golden retriever running on a sunny beach, cinematic natural light",
            negative_prompt=config.DEFAULT_NEGATIVE_PROMPT,
            width=512,
            height=320,
            num_frames=25,
            fps=24,
            steps=20,
            guidance_scale=3.0,
            seed=42,
        )
        while True:
            st = jm.get_job(job["job_id"])
            if st["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(1.0)
        assert st["status"] == "completed", st.get("error")
        mp4 = cfg.output_dir / st["result"]["filename"]
        verified = video_io.verify_video_file(mp4, 512, 320, 25, 24)
        assert verified["frames"] == 25
    finally:
        mm.unload_model()


@pytest.mark.gpu
def test_09_real_image_to_video_gpu(tmp_path: Path):
    """9. Real GPU Image-to-Video generation + H.264 verification."""
    cfg = config.load_config(configure_env=False)
    mm = VideoModelManager(cfg_getter=lambda: cfg)
    jm = VideoJobManager(model_manager=mm, cfg_getter=lambda: cfg)
    try:
        mm.load_model(run_calibration=True)
        img = Image.new("RGB", (512, 320), color=(30, 110, 190))
        job = jm.submit_job(
            mode="image",
            prompt="Gentle camera pan across calm ocean waves at sunset",
            negative_prompt=config.DEFAULT_NEGATIVE_PROMPT,
            width=512,
            height=320,
            num_frames=25,
            fps=24,
            steps=20,
            guidance_scale=3.0,
            seed=7,
            image_obj=img,
        )
        while True:
            st = jm.get_job(job["job_id"])
            if st["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(1.0)
        assert st["status"] == "completed", st.get("error")
        mp4 = cfg.output_dir / st["result"]["filename"]
        verified = video_io.verify_video_file(mp4, 512, 320, 25, 24)
        assert verified["frames"] == 25
    finally:
        mm.unload_model()


@pytest.mark.gpu
def test_13_real_unload_frees_gpu_memory():
    """13. Real GPU unload releases VRAM back down."""
    cfg = config.load_config(configure_env=False)
    mm = VideoModelManager(cfg_getter=lambda: cfg)
    mm.load_model(run_calibration=True)
    status = mm.unload_model()
    delta = status["unload_memory_delta"]
    assert status["loaded"] is False
    assert delta["allocated_after_gb"] <= delta["allocated_before_gb"]
