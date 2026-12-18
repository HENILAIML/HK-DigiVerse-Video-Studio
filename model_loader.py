"""Model cache inspection, lazy loading, T5-first offload, VAE tiling/slicing, and safe unloading."""
from __future__ import annotations

import gc
from pathlib import Path
import shutil
import threading
import time
from typing import Any

import config
from memory_plan import MemorySnapshot, compute_safe_ui_limits, get_memory_snapshot
from video_io import check_frames_quality

REQUIRED_MODEL_COMPONENTS = ("transformer", "vae", "text_encoder", "tokenizer", "scheduler")
ALLOWED_DOWNLOAD_PATTERNS = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "text_encoder/*",
    "transformer/*",
    "vae/*",
    "*.license*",
    "LICENSE*",
    "README.md",
]


def _has_weight_files(component_dir: Path) -> bool:
    if not component_dir.is_dir():
        return False
    for pat in ("*.safetensors", "*.bin", "*.pt"):
        for candidate in component_dir.glob(pat):
            try:
                if candidate.is_file() and candidate.stat().st_size > 0:
                    return True
            except OSError:
                continue
    return False


def _validate_snapshot_dir(snapshot_dir: Path) -> tuple[bool, list[str]]:
    if not (snapshot_dir / "model_index.json").is_file():
        return False, ["model_index.json"]
    missing: list[str] = []
    for comp in REQUIRED_MODEL_COMPONENTS:
        comp_dir = snapshot_dir / comp
        if not comp_dir.is_dir():
            missing.append(comp)
            continue
        if comp in ("transformer", "vae", "text_encoder") and not _has_weight_files(comp_dir):
            missing.append(f"{comp}(weights)")
    return len(missing) == 0, missing


def check_model_cache(model_id: str, hf_home: Path) -> dict[str, Any]:
    """Detect whether the 2B LTX-Video model is already cached locally (never modifies cache)."""
    model_path = Path(model_id)
    if model_path.is_dir():
        ok, missing = _validate_snapshot_dir(model_path)
        return {
            "cached": ok,
            "source": "local_dir",
            "snapshot_path": str(model_path) if ok else None,
            "missing_components": missing,
            "offline_ready": ok,
        }

    repo_folder = f"models--{model_id.replace('/', '--')}"
    snapshots_root = hf_home / "hub" / repo_folder / "snapshots"
    if not snapshots_root.is_dir():
        return {
            "cached": False,
            "source": "hf_hub",
            "snapshot_path": None,
            "missing_components": list(REQUIRED_MODEL_COMPONENTS),
            "offline_ready": False,
        }

    best_missing: list[str] = list(REQUIRED_MODEL_COMPONENTS)
    snapshots = sorted(
        (p for p in snapshots_root.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for snap in snapshots:
        ok, missing = _validate_snapshot_dir(snap)
        if ok:
            return {
                "cached": True,
                "source": "hf_cache",
                "snapshot_path": str(snap),
                "missing_components": [],
                "offline_ready": True,
            }
        best_missing = missing

    return {
        "cached": False,
        "source": "hf_cache",
        "snapshot_path": None,
        "missing_components": best_missing,
        "offline_ready": False,
    }


def _select_dtypes(torch_mod, dtype_pref: str, vae_dtype_pref: str):
    """Select safe dtypes for Tesla T4 (fp16) or Ampere+ (bf16), avoiding native bf16 failure on T4."""
    if not torch_mod.cuda.is_available():
        return torch_mod.float32, torch_mod.float32

    major, _minor = torch_mod.cuda.get_device_capability(0)
    if dtype_pref == "float16":
        main_dtype = torch_mod.float16
    elif dtype_pref == "bfloat16":
        main_dtype = torch_mod.bfloat16
    elif dtype_pref == "float32":
        main_dtype = torch_mod.float32
    else:
        # T4 is Turing (SM 7.5, major=7): lacks native bf16 Tensor Cores -> start with float16
        main_dtype = torch_mod.float16 if major < 8 else torch_mod.bfloat16

    if vae_dtype_pref == "float32":
        vae_dtype = torch_mod.float32
    elif vae_dtype_pref == "float16":
        vae_dtype = torch_mod.float16
    elif vae_dtype_pref == "bfloat16":
        vae_dtype = torch_mod.bfloat16
    else:
        vae_dtype = main_dtype

    return main_dtype, vae_dtype


def _wrap_vae_for_dtype_safety(vae) -> None:
    """Wrap AutoencoderKLLTXVideo.encode/decode so inputs match vae.dtype.

    Diffusers 0.43.0 LTXImageToVideoPipeline casts latents to prompt_embeds.dtype
    before vae.decode without casting to vae.dtype; this wrapper prevents dtype mismatches
    when VAE runs in float32 fallback alongside a float16 transformer.
    """
    if getattr(vae, "_hk_dtype_wrapped", False):
        return

    orig_decode = vae.decode
    orig_encode = vae.encode

    def safe_decode(z, temb=None, return_dict=True):
        target_dtype = next(vae.parameters()).dtype
        if hasattr(z, "dtype") and z.dtype != target_dtype:
            z = z.to(dtype=target_dtype)
        if temb is not None and hasattr(temb, "dtype") and temb.dtype != target_dtype:
            temb = temb.to(dtype=target_dtype)
        return orig_decode(z, temb, return_dict=return_dict)

    def safe_encode(x, return_dict=True):
        target_dtype = next(vae.parameters()).dtype
        if hasattr(x, "dtype") and x.dtype != target_dtype:
            x = x.to(dtype=target_dtype)
        return orig_encode(x, return_dict=return_dict)

    vae.decode = safe_decode
    vae.encode = safe_encode
    vae._hk_dtype_wrapped = True


def _enable_vae_memory_savers(vae) -> None:
    """Enable spatial tiling, slicing, and framewise decoding when supported."""
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if hasattr(vae, "use_framewise_decoding"):
        vae.use_framewise_decoding = True


def _clear_cuda_cache(torch_mod) -> None:
    gc.collect()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        if hasattr(torch_mod.cuda, "ipc_collect"):
            torch_mod.cuda.ipc_collect()


class VideoModelManager:
    """Manages lazy loading, shared T2V/I2V pipelines, calibration, idle auto-unload, and unloading."""

    def __init__(self, cfg_getter=lambda: config.CONFIG, logger=config.LOGGER):
        self._cfg_getter = cfg_getter
        self._logger = logger
        self._lock = threading.RLock()
        self._t2v_pipe = None
        self._i2v_pipe = None
        self._status = "unloaded"
        self._dtype_label = ""
        self._vae_dtype_label = ""
        self._last_error = ""
        self._load_time_s: float | None = None
        self._peak_calibration_gb: float | None = None
        self._last_used_ts: float = time.time()
        self._active_job_fn = lambda: False
        self._stop_idle_event = threading.Event()
        self._idle_thread: threading.Thread | None = None

    def attach_active_job_check(self, fn) -> None:
        self._active_job_fn = fn

    def start_idle_monitor(self) -> None:
        """Start optional background timer that unloads the model after idle timeout."""
        if self._idle_thread is not None and self._idle_thread.is_alive():
            return

        def _loop():
            while not self._stop_idle_event.wait(30.0):
                cfg = self._cfg_getter()
                timeout_min = cfg.idle_unload_minutes
                if timeout_min <= 0:
                    continue
                with self._lock:
                    if self._t2v_pipe is None or self._active_job_fn():
                        continue
                    idle_s = time.time() - self._last_used_ts
                    if idle_s >= timeout_min * 60.0:
                        self._logger.info(
                            "Auto-unloading LTX-Video after %.1f idle minutes.", idle_s / 60.0
                        )
                        self.unload_model()

        self._idle_thread = threading.Thread(target=_loop, name="idle-unload-monitor", daemon=True)
        self._idle_thread.start()

    def touch(self) -> None:
        self._last_used_ts = time.time()

    def is_loaded(self) -> bool:
        with self._lock:
            return self._t2v_pipe is not None and self._i2v_pipe is not None

    def get_pipelines(self):
        with self._lock:
            return self._t2v_pipe, self._i2v_pipe

    def get_status(self) -> dict[str, Any]:
        cfg = self._cfg_getter()
        cache_info = check_model_cache(cfg.model_id, cfg.hf_home)
        snap: MemorySnapshot = get_memory_snapshot(cfg.output_dir, cfg.hf_home)
        with self._lock:
            loaded = self._t2v_pipe is not None and self._i2v_pipe is not None
            limits = compute_safe_ui_limits(snap.vram_total_gb, self._peak_calibration_gb)
            return {
                "status": self._status,
                "loaded": loaded,
                "model_id": cfg.model_id,
                "gpu_id_setting": cfg.gpu_id,
                "cuda_visible_devices": cfg.cuda_visible_devices,
                "hf_home": str(cfg.hf_home),
                "offline_mode": cfg.offline_mode,
                "cache": cache_info,
                "dtype": self._dtype_label,
                "vae_dtype": self._vae_dtype_label,
                "load_time_seconds": self._load_time_s,
                "peak_calibration_gb": self._peak_calibration_gb,
                "limits": limits,
                "last_error": self._last_error,
                "idle_unload_minutes": cfg.idle_unload_minutes,
                "memory": {
                    "cuda_available": snap.cuda_available,
                    "gpu_name": snap.gpu_name,
                    "vram_total_gb": snap.vram_total_gb,
                    "vram_free_gb": snap.vram_free_gb,
                    "vram_allocated_gb": snap.vram_allocated_gb,
                    "ram_total_gb": snap.ram_total_gb,
                    "ram_avail_gb": snap.ram_avail_gb,
                    "disk_free_gb": snap.disk_free_gb,
                    "cache_disk_free_gb": snap.cache_disk_free_gb,
                },
            }

    def load_model(self, *, run_calibration: bool = True) -> dict[str, Any]:
        """Lazily load LTX-Video 2B once and build shared T2V and I2V pipelines."""
        cfg = self._cfg_getter()
        with self._lock:
            if self._t2v_pipe is not None and self._i2v_pipe is not None:
                self.touch()
                return self.get_status()

            self._status = "loading"
            self._last_error = ""
            start_ts = time.perf_counter()

            try:
                import torch
                from diffusers import LTXImageToVideoPipeline, LTXPipeline
                from huggingface_hub import snapshot_download

                snap = get_memory_snapshot(cfg.output_dir, cfg.hf_home)
                if not snap.cuda_available:
                    raise RuntimeError(
                        "Cannot load LTX-Video 2B: no CUDA GPU detected. "
                        "Run on a CUDA GPU machine (e.g. Kaggle Tesla T4)."
                    )

                cache_info = check_model_cache(cfg.model_id, cfg.hf_home)
                use_local_only = cache_info["cached"] or cfg.offline_mode in ("1", "true", "yes", "on")

                if not cache_info["cached"] and cfg.offline_mode in ("1", "true", "yes", "on"):
                    raise RuntimeError(
                        f"Model '{cfg.model_id}' is not cached in '{cfg.hf_home}' and VIDEO_OFFLINE is enabled."
                    )

                model_source = cache_info["snapshot_path"] or cfg.model_id
                if not cache_info["cached"] and not Path(cfg.model_id).is_dir():
                    if snap.cache_disk_free_gb < config.REQUIRED_CACHE_DISK_GB:
                        raise RuntimeError(
                            f"Insufficient disk space for HF cache ({snap.cache_disk_free_gb:.2f} GB free; "
                            f"at least {config.REQUIRED_CACHE_DISK_GB:.0f} GB required for LTX-Video 2B)."
                        )
                    self._logger.info("Downloading 2B LTX-Video components only for %s ...", cfg.model_id)
                    model_source = snapshot_download(
                        repo_id=cfg.model_id,
                        cache_dir=str(cfg.hf_home / "hub"),
                        allow_patterns=ALLOWED_DOWNLOAD_PATTERNS,
                    )
                    use_local_only = True

                main_dtype, vae_dtype = _select_dtypes(torch, cfg.dtype_pref, cfg.vae_dtype_pref)
                self._logger.info(
                    "Loading LTX-Video 2B from %s (local_files_only=%s, dtype=%s, vae_dtype=%s)",
                    model_source,
                    use_local_only,
                    main_dtype,
                    vae_dtype,
                )

                t2v_pipe = LTXPipeline.from_pretrained(
                    model_source,
                    torch_dtype=main_dtype,
                    local_files_only=use_local_only,
                )
                if vae_dtype != main_dtype:
                    t2v_pipe.vae.to(dtype=vae_dtype)

                _wrap_vae_for_dtype_safety(t2v_pipe.vae)
                _enable_vae_memory_savers(t2v_pipe.vae)
                t2v_pipe.enable_model_cpu_offload(gpu_id=0)

                i2v_pipe = LTXImageToVideoPipeline.from_pipe(t2v_pipe)
                # Verify single shared copy of weights
                assert t2v_pipe.transformer is i2v_pipe.transformer
                assert t2v_pipe.vae is i2v_pipe.vae
                assert t2v_pipe.text_encoder is i2v_pipe.text_encoder

                self._t2v_pipe = t2v_pipe
                self._i2v_pipe = i2v_pipe
                self._dtype_label = str(main_dtype).replace("torch.", "")
                self._vae_dtype_label = str(vae_dtype).replace("torch.", "")

                if run_calibration:
                    self._run_calibration_and_fp16_check(torch)

                self._load_time_s = round(time.perf_counter() - start_ts, 2)
                self._status = "loaded"
                self.touch()
                self._logger.info(
                    "Model loaded in %.2fs (dtype=%s, vae=%s, peak_calib=%.2f GB)",
                    self._load_time_s,
                    self._dtype_label,
                    self._vae_dtype_label,
                    self._peak_calibration_gb or 0.0,
                )
                return self.get_status()

            except Exception as exc:
                self._last_error = str(exc)
                self._status = "error"
                self.unload_model()
                self._status = "error"
                self._last_error = str(exc)
                self._logger.exception("Failed to load LTX-Video 2B: %s", exc)
                raise

    def _run_calibration_and_fp16_check(self, torch_mod) -> None:
        """Run a tiny 256x256, 9-frame, 2-step render to measure peak VRAM and verify no black/NaN frames."""
        pipe = self._t2v_pipe
        if pipe is None:
            return

        torch_mod.cuda.reset_peak_memory_stats(0)
        frames = self.run_t2v_inference(
            prompt="a calm ocean wave under soft sunlight",
            negative_prompt="",
            width=256,
            height=256,
            num_frames=9,
            steps=2,
            guidance_scale=1.0,
            fps=24,
            seed=42,
        )
        quality = check_frames_quality(frames)
        if not quality["ok"] and self._dtype_label == "float16":
            self._logger.warning(
                "fp16 calibration produced %s (%s). Falling back to float32 VAE.",
                quality["reason"],
                quality["detail"],
            )
            pipe.vae.to(dtype=torch_mod.float32)
            self._vae_dtype_label = "float32"
            _clear_cuda_cache(torch_mod)
            torch_mod.cuda.reset_peak_memory_stats(0)
            frames = self.run_t2v_inference(
                prompt="a calm ocean wave under soft sunlight",
                negative_prompt="",
                width=256,
                height=256,
                num_frames=9,
                steps=2,
                guidance_scale=1.0,
                fps=24,
                seed=42,
            )
            quality = check_frames_quality(frames)

            if not quality["ok"]:
                self._logger.warning(
                    "float32 VAE fallback still produced %s. Falling back to bfloat16.",
                    quality["reason"],
                )
                pipe.to(dtype=torch_mod.bfloat16)
                self._dtype_label = "bfloat16"
                self._vae_dtype_label = "bfloat16"
                _clear_cuda_cache(torch_mod)
                torch_mod.cuda.reset_peak_memory_stats(0)
                frames = self.run_t2v_inference(
                    prompt="a calm ocean wave under soft sunlight",
                    negative_prompt="",
                    width=256,
                    height=256,
                    num_frames=9,
                    steps=2,
                    guidance_scale=1.0,
                    fps=24,
                    seed=42,
                )
                quality = check_frames_quality(frames)

        peak_gb = round(torch_mod.cuda.max_memory_allocated(0) / (1024**3), 2)
        self._peak_calibration_gb = peak_gb
        if not quality["ok"]:
            raise RuntimeError(f"Calibration failed across dtype fallbacks: {quality['detail']}")

    def _encode_prompt_first_and_offload(
        self,
        pipe,
        *,
        prompt: str,
        negative_prompt: str,
        guidance_scale: float,
    ) -> tuple[Any, Any, Any, Any]:
        """Encode prompts with T5-XXL first, then offload text_encoder off GPU before DiT runs."""
        import torch

        do_cfg = guidance_scale > 1.0
        exec_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        dtype = getattr(pipe.transformer, "dtype", torch.float32)

        prompt_embeds, prompt_mask, neg_embeds, neg_mask = pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt if do_cfg else None,
            do_classifier_free_guidance=do_cfg,
            device=exec_device,
            dtype=dtype,
        )

        # Explicitly offload T5-XXL off GPU and reclaim VRAM before denoising.
        if hasattr(pipe, "maybe_free_model_hooks"):
            pipe.maybe_free_model_hooks()
        if getattr(pipe, "text_encoder", None) is not None and hasattr(pipe.text_encoder, "to"):
            try:
                if not hasattr(pipe.text_encoder, "_hf_hook"):
                    pipe.text_encoder.to("cpu")
            except Exception:
                pass
        _clear_cuda_cache(torch)
        return prompt_embeds, prompt_mask, neg_embeds, neg_mask

    def run_t2v_inference(
        self,
        *,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_frames: int,
        steps: int,
        guidance_scale: float,
        fps: int,
        seed: int,
        step_callback=None,
    ):
        """Execute real LTXPipeline text-to-video generation using pre-offloaded T5 embeddings."""
        import torch

        t2v_pipe, _ = self.get_pipelines()
        if t2v_pipe is None:
            raise RuntimeError("Model is not loaded.")

        if torch.cuda.is_available() and not getattr(t2v_pipe, "_all_hooks", None):
            t2v_pipe.enable_model_cpu_offload(gpu_id=0)

        p_embeds, p_mask, n_embeds, n_mask = self._encode_prompt_first_and_offload(
            t2v_pipe,
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
        )
        gen_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))

        result = t2v_pipe(
            prompt=None,
            prompt_embeds=p_embeds,
            prompt_attention_mask=p_mask,
            negative_prompt_embeds=n_embeds,
            negative_prompt_attention_mask=n_mask,
            width=width,
            height=height,
            num_frames=num_frames,
            frame_rate=fps,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            callback_on_step_end=step_callback,
            output_type="pil",
        )
        self.touch()
        _clear_cuda_cache(torch)
        return result.frames[0]

    def run_i2v_inference(
        self,
        *,
        image,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_frames: int,
        steps: int,
        guidance_scale: float,
        fps: int,
        seed: int,
        step_callback=None,
    ):
        """Execute real LTXImageToVideoPipeline image-to-video generation using shared weights."""
        import torch

        _, i2v_pipe = self.get_pipelines()
        if i2v_pipe is None:
            raise RuntimeError("Model is not loaded.")

        if torch.cuda.is_available() and not getattr(i2v_pipe, "_all_hooks", None):
            i2v_pipe.enable_model_cpu_offload(gpu_id=0)

        p_embeds, p_mask, n_embeds, n_mask = self._encode_prompt_first_and_offload(
            i2v_pipe,
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
        )
        gen_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        generator = torch.Generator(device=gen_device).manual_seed(int(seed))

        result = i2v_pipe(
            image=image,
            prompt=None,
            prompt_embeds=p_embeds,
            prompt_attention_mask=p_mask,
            negative_prompt_embeds=n_embeds,
            negative_prompt_attention_mask=n_mask,
            width=width,
            height=height,
            num_frames=num_frames,
            frame_rate=fps,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            callback_on_step_end=step_callback,
            output_type="pil",
        )
        self.touch()
        _clear_cuda_cache(torch)
        return result.frames[0]

    def unload_model(self) -> dict[str, Any]:
        """Delete pipelines, run gc.collect + torch.cuda.empty_cache(), and report memory drop."""
        cfg = self._cfg_getter()
        before = get_memory_snapshot(cfg.output_dir, cfg.hf_home)

        with self._lock:
            if self._t2v_pipe is not None and hasattr(self._t2v_pipe, "remove_all_hooks"):
                try:
                    self._t2v_pipe.remove_all_hooks()
                except Exception:
                    pass
            if self._i2v_pipe is not None and hasattr(self._i2v_pipe, "remove_all_hooks"):
                try:
                    self._i2v_pipe.remove_all_hooks()
                except Exception:
                    pass

            self._i2v_pipe = None
            self._t2v_pipe = None
            self._status = "unloaded"
            self._dtype_label = ""
            self._vae_dtype_label = ""
            self._load_time_s = None

            gc.collect()
            try:
                import torch

                _clear_cuda_cache(torch)
            except Exception:
                pass

        after = get_memory_snapshot(cfg.output_dir, cfg.hf_home)
        self._logger.info(
            "Model unloaded. VRAM allocated: %.3f GB -> %.3f GB | VRAM free: %.2f GB -> %.2f GB",
            before.vram_allocated_gb,
            after.vram_allocated_gb,
            before.vram_free_gb,
            after.vram_free_gb,
        )
        status = self.get_status()
        status["unload_memory_delta"] = {
            "allocated_before_gb": before.vram_allocated_gb,
            "allocated_after_gb": after.vram_allocated_gb,
            "free_before_gb": before.vram_free_gb,
            "free_after_gb": after.vram_free_gb,
        }
        return status
