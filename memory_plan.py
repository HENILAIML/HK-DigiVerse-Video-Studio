"""LTX-Video parameter validation, VRAM/RAM/disk memory plan, and job preflight checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Any

import psutil


@dataclass(frozen=True)
class MemorySnapshot:
    """Measured system memory and storage availability."""

    cuda_available: bool
    gpu_name: str
    vram_total_gb: float
    vram_free_gb: float
    vram_allocated_gb: float
    ram_total_gb: float
    ram_avail_gb: float
    disk_free_gb: float
    cache_disk_free_gb: float


def get_memory_snapshot(output_dir: Path, hf_home: Path) -> MemorySnapshot:
    """Measure live GPU VRAM, system RAM, and free disk space."""
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024**3), 2)
    ram_avail_gb = round(vm.available / (1024**3), 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    disk_free_gb = round(shutil.disk_usage(output_dir).free / (1024**3), 2)

    cache_probe = hf_home if hf_home.exists() else hf_home.parent
    while not cache_probe.exists() and cache_probe != cache_probe.parent:
        cache_probe = cache_probe.parent
    cache_disk_free_gb = round(shutil.disk_usage(cache_probe).free / (1024**3), 2)

    cuda_available = False
    gpu_name = "CPU"
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    vram_allocated_gb = 0.0

    try:
        import torch

        if torch.cuda.is_available():
            cuda_available = True
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            vram_total_gb = round(total_b / (1024**3), 2)
            vram_free_gb = round(free_b / (1024**3), 2)
            vram_allocated_gb = round(torch.cuda.memory_allocated(0) / (1024**3), 3)
    except Exception:
        pass

    return MemorySnapshot(
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        vram_allocated_gb=vram_allocated_gb,
        ram_total_gb=ram_total_gb,
        ram_avail_gb=ram_avail_gb,
        disk_free_gb=disk_free_gb,
        cache_disk_free_gb=cache_disk_free_gb,
    )


def validate_ltx_dimensions(
    width: int,
    height: int,
    num_frames: int,
    fps: int,
    steps: int,
    guidance_scale: float,
) -> None:
    """Enforce LTX-Video model card geometry and parameter constraints."""
    if width < 128 or height < 128:
        raise ValueError("Width and height must be at least 128 pixels.")
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"Width ({width}) and height ({height}) must be divisible by 32.")
    if num_frames < 9 or (num_frames - 1) % 8 != 0:
        raise ValueError(
            f"num_frames ({num_frames}) must follow 8n + 1 (at least 9, e.g. 9, 17, 25, 49, 97, 121)."
        )
    if num_frames > 257:
        raise ValueError("num_frames must be <= 257 for LTX-Video 2B.")
    if fps < 1 or fps > 60:
        raise ValueError("fps must be between 1 and 60.")
    if steps < 1 or steps > 100:
        raise ValueError("steps must be between 1 and 100.")
    if guidance_scale < 0.0 or guidance_scale > 20.0:
        raise ValueError("guidance_scale must be between 0.0 and 20.0.")


def estimate_job_memory_gb(
    width: int,
    height: int,
    num_frames: int,
    guidance_scale: float,
    calibration_peak_gb: float | None = None,
) -> dict[str, float]:
    """Estimate peak GPU VRAM, host RAM, and output disk needed for a job.

    With T5-first offload + CPU offload + VAE tiling, T5 (~9.5 GB fp16),
    transformer (~4.0 GB fp16), and VAE (~2.5 GB fp16) do not all reside on GPU together.
    Activation memory scales roughly linearly with latent token count (W/32 * H/32 * ((F-1)/8 + 1)).
    """
    latent_tokens = (width // 32) * (height // 32) * ((num_frames - 1) // 8 + 1)
    cfg_mult = 2.0 if guidance_scale > 1.0 else 1.0

    # Baseline 256x256x9 tokens = 8*8*2 = 128 tokens; 704x480x121 = 22*15*16 = 5280 tokens
    working_vram_gb = 0.65 + (latent_tokens / 1200.0) * 0.9 * cfg_mult
    dit_step_vram_gb = 4.0 + working_vram_gb
    t5_step_vram_gb = 9.5  # T5-XXL encoded first then moved off GPU
    vae_decode_vram_gb = 2.6 + (latent_tokens / 2400.0) * 1.4  # tiled VAE decode

    est_vram_gb = max(dit_step_vram_gb, vae_decode_vram_gb)
    if calibration_peak_gb and calibration_peak_gb > 0:
        # Blend measured calibration floor with token-scaled activation headroom
        est_vram_gb = max(est_vram_gb, calibration_peak_gb + (latent_tokens / 1600.0) * 0.85 * cfg_mult)

    est_ram_gb = 10.5 if not calibration_peak_gb else 8.0
    est_disk_gb = max(0.05, (width * height * num_frames) / (1920 * 1080 * 240) * 0.15)

    return {
        "latent_tokens": float(latent_tokens),
        "est_vram_gb": round(est_vram_gb, 2),
        "est_t5_vram_gb": round(t5_step_vram_gb, 2),
        "est_ram_gb": round(est_ram_gb, 2),
        "est_disk_gb": round(est_disk_gb, 3),
    }


def compute_safe_ui_limits(
    vram_total_gb: float,
    calibration_peak_gb: float | None = None,
) -> dict[str, int]:
    """Derive safe UI slider maximums from GPU VRAM and measured calibration peak."""
    if vram_total_gb <= 0:
        return {"max_width": 704, "max_height": 480, "max_frames": 97}
    if vram_total_gb <= 16.0:
        if calibration_peak_gb and calibration_peak_gb > 11.5:
            return {"max_width": 640, "max_height": 384, "max_frames": 65}
        return {"max_width": 768, "max_height": 512, "max_frames": 121}
    return {"max_width": 1024, "max_height": 576, "max_frames": 161}


def run_job_preflight(
    *,
    width: int,
    height: int,
    num_frames: int,
    fps: int,
    steps: int,
    guidance_scale: float,
    snapshot: MemorySnapshot,
    model_loaded: bool,
    calibration_peak_gb: float | None = None,
    min_disk_gb: float = 0.5,
) -> dict[str, Any]:
    """Validate LTX settings and check free VRAM, RAM, and disk before starting a job."""
    validate_ltx_dimensions(width, height, num_frames, fps, steps, guidance_scale)
    estimates = estimate_job_memory_gb(
        width=width,
        height=height,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        calibration_peak_gb=calibration_peak_gb,
    )

    if snapshot.disk_free_gb < max(min_disk_gb, estimates["est_disk_gb"]):
        raise ValueError(
            f"Insufficient disk space ({snapshot.disk_free_gb:.2f} GB free). "
            f"Free at least {max(min_disk_gb, estimates['est_disk_gb']):.2f} GB before generating."
        )

    if not snapshot.cuda_available:
        raise ValueError(
            "No CUDA GPU is available on this machine. Real LTX-Video 2B generation requires a CUDA GPU."
        )

    # Available headroom: free VRAM + already-loaded resident allocator headroom
    effective_vram_gb = snapshot.vram_free_gb + (snapshot.vram_allocated_gb if model_loaded else 0.0)
    if estimates["est_vram_gb"] > effective_vram_gb:
        raise ValueError(
            f"Requested settings ({width}x{height}, {num_frames} frames) estimate ~{estimates['est_vram_gb']:.1f} GB VRAM, "
            f"exceeding available VRAM (~{effective_vram_gb:.1f} GB). "
            "Try smaller dimensions (e.g. 512x320) or fewer frames (e.g. 49 or 25)."
        )

    if not model_loaded and snapshot.ram_avail_gb < 4.0:
        raise ValueError(
            f"Low system RAM ({snapshot.ram_avail_gb:.2f} GB available). "
            "Loading LTX-Video 2B with CPU offload requires at least 4 GB free RAM."
        )

    return estimates
