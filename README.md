# HK-DigiVerse-Video-Studio

Standalone Flask + PyTorch + Hugging Face Diffusers web application for real **LTX-Video 2B** (`Lightricks/LTX-Video-0.9.5`) text-to-video and image-to-video generation.

## Features
- Separate `VIDEO_*` configuration (`VIDEO_PORT=5001` default, `VIDEO_GPU_ID` applied to `CUDA_VISIBLE_DEVICES` before `torch` is imported).
- Lazy model loading (nothing loads at Flask startup), single copy of weights shared across `LTXPipeline` and `LTXImageToVideoPipeline` via `from_pipe`, plus manual and idle auto-unload.
- T5-XXL prompt encoding offloaded off GPU before denoising, `enable_model_cpu_offload`, VAE tiling/slicing, and `float16` calibration with `float32` VAE / `bfloat16` fallback on Tesla T4.
- Preflight validation for LTX rules (`width`/`height` divisible by 32, `num_frames = 8n + 1`), free VRAM, RAM, and disk space.
- Background single-job queue with per-step progress polling (`/api/jobs/<id>`), safe step-boundary cancellation, CUDA OOM recovery, and H.264 `.mp4` + `.json` output saving.
- Security: Pillow upload verification (`png`/`jpg`/`webp`), safe random filenames, path-traversal protection on `/outputs/<file>`, default `127.0.0.1` binding, optional `VIDEO_ACCESS_KEY`, and rotating logs.

## Quick Start (Kaggle / CUDA GPU)

```bash
cd /kaggle/working/HK-DigiVerse-Video-Studio
pip install -r requirements.txt
cp .env.example .env
python app.py
```
