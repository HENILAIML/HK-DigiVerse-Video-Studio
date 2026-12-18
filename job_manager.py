"""Single-job background worker, step progress tracking, OOM handling, and output persistence."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
from pathlib import Path
import random
import threading
import time
from typing import Any
import uuid

import config
from memory_plan import get_memory_snapshot, run_job_preflight
from video_io import check_frames_quality, save_h264_mp4, save_video_metadata


class JobCancelledError(RuntimeError):
    """Raised when a running job is cancelled cleanly at a step boundary."""


@dataclass
class VideoJob:
    job_id: str
    mode: str  # "text" or "image"
    params: dict[str, Any]
    status: str = "queued"  # queued | running | completed | failed | cancelled
    step: int = 0
    total_steps: int = 0
    progress_pct: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    peak_vram_mb: float | None = None
    error: str = ""
    result: dict[str, Any] | None = None
    cancel_requested: bool = False

    def to_dict(self) -> dict[str, Any]:
        now = time.time()
        elapsed = 0.0
        if self.started_at is not None:
            end_ts = self.finished_at if self.finished_at is not None else now
            elapsed = round(max(0.0, end_ts - self.started_at), 2)
        return {
            "job_id": self.job_id,
            "mode": self.mode,
            "status": self.status,
            "step": self.step,
            "total_steps": self.total_steps,
            "progress_pct": round(self.progress_pct, 1),
            "elapsed_seconds": elapsed,
            "peak_vram_mb": self.peak_vram_mb,
            "error": self.error,
            "result": self.result,
            "params": {
                k: v
                for k, v in self.params.items()
                if k not in ("image_obj",)
            },
        }


def _is_cuda_oom(exc: BaseException) -> bool:
    name = exc.__class__.__name__.lower()
    msg = str(exc).lower()
    return "outofmemory" in name or "out of memory" in msg or "cuda error: out of memory" in msg


def _reclaim_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


class VideoJobManager:
    """Runs one video generation job at a time in a background thread."""

    def __init__(self, model_manager, cfg_getter=lambda: config.CONFIG, logger=config.LOGGER):
        self._model_manager = model_manager
        self._cfg_getter = cfg_getter
        self._logger = logger
        self._jobs: dict[str, VideoJob] = {}
        self._jobs_lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._model_manager.attach_active_job_check(self.has_active_job)

    def has_active_job(self) -> bool:
        with self._jobs_lock:
            return any(j.status in ("queued", "running") for j in self._jobs.values())

    def get_active_job_summary(self) -> dict[str, Any] | None:
        with self._jobs_lock:
            for job in self._jobs.values():
                if job.status in ("queued", "running"):
                    return job.to_dict()
        return None

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in ("queued", "running"):
                job.cancel_requested = True
            return job.to_dict()

    def submit_job(
        self,
        *,
        mode: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_frames: int,
        fps: int,
        steps: int,
        guidance_scale: float,
        seed: int | None,
        image_obj=None,
        upload_path: Path | None = None,
    ) -> dict[str, Any]:
        """Run preflight checks, reject if busy or invalid, and launch background job thread."""
        cfg = self._cfg_getter()
        prompt_clean = (prompt or "").strip()
        if not prompt_clean:
            raise ValueError("Prompt cannot be empty.")
        if mode not in ("text", "image"):
            raise ValueError(f"Unsupported generation mode: {mode}")
        if mode == "image" and image_obj is None:
            raise ValueError("An uploaded reference image is required for image-to-video.")

        if self.has_active_job() or self._gpu_lock.locked():
            raise RuntimeError("Another video generation job is already in progress. Please wait for it to finish.")

        snap = get_memory_snapshot(cfg.output_dir, cfg.hf_home)
        status_info = self._model_manager.get_status()
        run_job_preflight(
            width=width,
            height=height,
            num_frames=num_frames,
            fps=fps,
            steps=steps,
            guidance_scale=guidance_scale,
            snapshot=snap,
            model_loaded=status_info["loaded"],
            calibration_peak_gb=status_info.get("peak_calibration_gb"),
        )

        resolved_seed = int(seed) if seed is not None and int(seed) >= 0 else random.randint(0, 2**31 - 1)
        job_id = uuid.uuid4().hex[:12]
        params = {
            "prompt": prompt_clean,
            "negative_prompt": (negative_prompt or "").strip(),
            "width": int(width),
            "height": int(height),
            "num_frames": int(num_frames),
            "fps": int(fps),
            "steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "seed": resolved_seed,
            "upload_filename": upload_path.name if upload_path else None,
            "image_obj": image_obj,
        }
        job = VideoJob(job_id=job_id, mode=mode, params=params, total_steps=int(steps))
        with self._jobs_lock:
            self._jobs[job_id] = job

        worker = threading.Thread(
            target=self._run_job_worker,
            args=(job,),
            name=f"video-job-{job_id}",
            daemon=True,
        )
        worker.start()
        return job.to_dict()

    def _run_job_worker(self, job: VideoJob) -> None:
        cfg = self._cfg_getter()
        acquired = self._gpu_lock.acquire(blocking=False)
        if not acquired:
            with self._jobs_lock:
                job.error = "GPU worker lock busy; try again once the active job finishes."
                job.finished_at = time.time()
                job.status = "failed"
            return

        before_snap = get_memory_snapshot(cfg.output_dir, cfg.hf_home)
        with self._jobs_lock:
            job.started_at = time.time()
            job.status = "running"
        self._logger.info(
            "Starting job %s (%s) | %dx%d frames=%d fps=%d steps=%d guidance=%.2f seed=%d | VRAM free before=%.2f GB",
            job.job_id,
            job.mode,
            job.params["width"],
            job.params["height"],
            job.params["num_frames"],
            job.params["fps"],
            job.params["steps"],
            job.params["guidance_scale"],
            job.params["seed"],
            before_snap.vram_free_gb,
        )

        try:
            if not self._model_manager.is_loaded():
                self._model_manager.load_model(run_calibration=True)

            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(0)
            except Exception:
                torch = None  # type: ignore

            def _on_step_end(pipe, step_idx, timestep, callback_kwargs):
                completed = int(step_idx) + 1
                with self._jobs_lock:
                    job.step = completed
                    job.progress_pct = min(99.0, (completed / max(1, job.total_steps)) * 100.0)
                    cancelled = job.cancel_requested
                if cancelled:
                    pipe._interrupt = True
                    raise JobCancelledError("Job cancelled by user.")
                return callback_kwargs

            if job.mode == "text":
                frames = self._model_manager.run_t2v_inference(
                    prompt=job.params["prompt"],
                    negative_prompt=job.params["negative_prompt"],
                    width=job.params["width"],
                    height=job.params["height"],
                    num_frames=job.params["num_frames"],
                    steps=job.params["steps"],
                    guidance_scale=job.params["guidance_scale"],
                    fps=job.params["fps"],
                    seed=job.params["seed"],
                    step_callback=_on_step_end,
                )
            else:
                frames = self._model_manager.run_i2v_inference(
                    image=job.params["image_obj"],
                    prompt=job.params["prompt"],
                    negative_prompt=job.params["negative_prompt"],
                    width=job.params["width"],
                    height=job.params["height"],
                    num_frames=job.params["num_frames"],
                    steps=job.params["steps"],
                    guidance_scale=job.params["guidance_scale"],
                    fps=job.params["fps"],
                    seed=job.params["seed"],
                    step_callback=_on_step_end,
                )

            quality = check_frames_quality(frames)
            if not quality["ok"]:
                raise RuntimeError(f"Video quality check failed: {quality['detail']}")

            peak_mb = None
            try:
                import torch as _t

                if _t.cuda.is_available():
                    peak_mb = round(_t.cuda.max_memory_allocated(0) / (1024**2), 2)
            except Exception:
                pass
            job.peak_vram_mb = peak_mb

            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            stem = f"vid_{stamp}_{uuid.uuid4().hex[:8]}"
            mp4_path = (cfg.output_dir / f"{stem}.mp4").resolve()
            json_path = (cfg.output_dir / f"{stem}.json").resolve()

            encoder_backend = save_h264_mp4(frames, mp4_path, fps=job.params["fps"])
            elapsed_s = round(time.time() - job.started_at, 2)
            status_after = self._model_manager.get_status()

            metadata = {
                "filename": mp4_path.name,
                "mode": job.mode,
                "prompt": job.params["prompt"],
                "negative_prompt": job.params["negative_prompt"],
                "width": job.params["width"],
                "height": job.params["height"],
                "num_frames": job.params["num_frames"],
                "fps": job.params["fps"],
                "duration_seconds": round(job.params["num_frames"] / max(1, job.params["fps"]), 2),
                "steps": job.params["steps"],
                "guidance_scale": job.params["guidance_scale"],
                "seed": job.params["seed"],
                "model_id": cfg.model_id,
                "dtype": status_after.get("dtype", ""),
                "vae_dtype": status_after.get("vae_dtype", ""),
                "encoder": encoder_backend,
                "elapsed_seconds": elapsed_s,
                "peak_vram_mb": peak_mb,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "upload_filename": job.params.get("upload_filename"),
            }
            save_video_metadata(json_path, metadata)

            with self._jobs_lock:
                job.finished_at = time.time()
                job.step = job.total_steps
                job.progress_pct = 100.0
                job.result = {
                    **metadata,
                    "size_bytes": mp4_path.stat().st_size,
                    "video_url": f"/outputs/{mp4_path.name}",
                    "metadata_url": f"/outputs/{json_path.name}",
                }
                job.status = "completed"

            after_snap = get_memory_snapshot(cfg.output_dir, cfg.hf_home)
            self._logger.info(
                "Completed job %s in %.2fs | peak_vram_mb=%s | VRAM free after=%.2f GB | file=%s",
                job.job_id,
                elapsed_s,
                peak_mb,
                after_snap.vram_free_gb,
                mp4_path.name,
            )

        except JobCancelledError:
            with self._jobs_lock:
                job.error = "Job cancelled by user."
                job.finished_at = time.time()
                job.status = "cancelled"
            self._logger.info("Job %s cancelled at step %d/%d.", job.job_id, job.step, job.total_steps)

        except Exception as exc:
            if _is_cuda_oom(exc):
                _reclaim_gpu_memory()
                err_msg = (
                    "CUDA out of memory during video generation. GPU memory has been freed. "
                    "Try a smaller resolution (e.g. 512x320) or fewer frames (e.g. 49 or 25)."
                )
                self._logger.error("Job %s hit CUDA OOM: %s", job.job_id, exc)
            else:
                err_msg = str(exc)
                self._logger.exception("Job %s failed: %s", job.job_id, exc)
            with self._jobs_lock:
                job.error = err_msg
                job.finished_at = time.time()
                job.status = "failed"

        finally:
            job.params.pop("image_obj", None)
            _reclaim_gpu_memory()
            after_snap = get_memory_snapshot(cfg.output_dir, cfg.hf_home)
            self._logger.info(
                "Job %s cleanup complete | VRAM free=%.2f GB | allocated=%.3f GB",
                job.job_id,
                after_snap.vram_free_gb,
                after_snap.vram_allocated_gb,
            )
            self._gpu_lock.release()
