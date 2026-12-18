"""HK-DigiVerse-Video-Studio Flask application (single-process, lazy model loading, LTX-Video 2B)."""
from __future__ import annotations

import os

import config  # Must be imported before any PyTorch/Diffusers modules.

from flask import Flask, jsonify, render_template, request, send_from_directory

from job_manager import VideoJobManager
from model_loader import VideoModelManager
from security import require_access_key, resolve_output_file, validate_and_save_upload
from video_io import list_recent_videos


def _parse_int_arg(raw_val, default: int, name: str) -> int:
    if raw_val is None or raw_val == "":
        return default
    try:
        return int(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for '{name}': {raw_val}") from exc


def _parse_float_arg(raw_val, default: float, name: str) -> float:
    if raw_val is None or raw_val == "":
        return default
    try:
        return float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid number for '{name}': {raw_val}") from exc


def create_app(
    cfg: config.VideoConfig | None = None,
    model_manager: VideoModelManager | None = None,
    job_manager: VideoJobManager | None = None,
    *,
    start_idle_monitor: bool = True,
) -> Flask:
    """Create and configure the Flask app without loading any ML model at startup."""
    active_cfg = cfg or config.CONFIG
    active_logger = config.setup_logging(active_cfg.log_dir)
    cfg_getter = lambda: active_cfg

    mm = model_manager or VideoModelManager(cfg_getter=cfg_getter, logger=active_logger)
    jm = job_manager or VideoJobManager(model_manager=mm, cfg_getter=cfg_getter, logger=active_logger)
    if start_idle_monitor and not os.environ.get("PYTEST_CURRENT_TEST"):
        mm.start_idle_monitor()

    flask_app = Flask(__name__, template_folder="templates", static_folder="static")
    flask_app.config["MAX_CONTENT_LENGTH"] = (active_cfg.max_upload_mb + 2) * 1024 * 1024
    flask_app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    flask_app.extensions["video_config"] = active_cfg
    flask_app.extensions["model_manager"] = mm
    flask_app.extensions["job_manager"] = jm

    protected = require_access_key(cfg_getter)

    @flask_app.after_request
    def _no_cache_ui(response):
        if response.mimetype in ("text/html", "application/javascript", "text/javascript", "text/css"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @flask_app.get("/")
    def index():
        return render_template(
            "index.html",
            auth_required=bool(active_cfg.access_key),
            default_negative_prompt=config.DEFAULT_NEGATIVE_PROMPT,
            model_id=active_cfg.model_id,
        )

    @flask_app.get("/api/status")
    @protected
    def api_status():
        status_payload = mm.get_status()
        status_payload["active_job"] = jm.get_active_job_summary()
        status_payload["recent_videos"] = list_recent_videos(active_cfg.output_dir, limit=20)
        status_payload["auth_required"] = bool(active_cfg.access_key)
        return jsonify(status_payload)

    @flask_app.post("/api/model/load")
    @protected
    def api_model_load():
        if jm.has_active_job():
            return jsonify({"error": "Cannot load/reload while a generation job is active."}), 409
        payload = request.get_json(silent=True) or {}
        run_calibration = bool(payload.get("run_calibration", True))
        try:
            status_payload = mm.load_model(run_calibration=run_calibration)
            return jsonify({"ok": True, "status": status_payload})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 500

    @flask_app.post("/api/model/unload")
    @protected
    def api_model_unload():
        if jm.has_active_job():
            return jsonify({"error": "Cannot unload model while a generation job is running."}), 409
        status_payload = mm.unload_model()
        return jsonify({"ok": True, "status": status_payload})

    @flask_app.post("/api/generate/text")
    @protected
    def api_generate_text():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "JSON request body is required."}), 400
        try:
            job = jm.submit_job(
                mode="text",
                prompt=str(data.get("prompt") or ""),
                negative_prompt=str(data.get("negative_prompt") or config.DEFAULT_NEGATIVE_PROMPT),
                width=_parse_int_arg(data.get("width"), 704, "width"),
                height=_parse_int_arg(data.get("height"), 480, "height"),
                num_frames=_parse_int_arg(data.get("num_frames"), 49, "num_frames"),
                fps=_parse_int_arg(data.get("fps"), 24, "fps"),
                steps=_parse_int_arg(data.get("steps"), 30, "steps"),
                guidance_scale=_parse_float_arg(data.get("guidance_scale"), 3.0, "guidance_scale"),
                seed=_parse_int_arg(data.get("seed"), -1, "seed"),
            )
            return jsonify(job), 202
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409

    @flask_app.post("/api/generate/image")
    @protected
    def api_generate_image():
        file_storage = request.files.get("image")
        form = request.form
        try:
            upload_path, image_obj = validate_and_save_upload(
                file_storage,
                active_cfg.upload_dir,
                max_upload_mb=active_cfg.max_upload_mb,
            )
            job = jm.submit_job(
                mode="image",
                prompt=str(form.get("prompt") or ""),
                negative_prompt=str(form.get("negative_prompt") or config.DEFAULT_NEGATIVE_PROMPT),
                width=_parse_int_arg(form.get("width"), 704, "width"),
                height=_parse_int_arg(form.get("height"), 480, "height"),
                num_frames=_parse_int_arg(form.get("num_frames"), 49, "num_frames"),
                fps=_parse_int_arg(form.get("fps"), 24, "fps"),
                steps=_parse_int_arg(form.get("steps"), 30, "steps"),
                guidance_scale=_parse_float_arg(form.get("guidance_scale"), 3.0, "guidance_scale"),
                seed=_parse_int_arg(form.get("seed"), -1, "seed"),
                image_obj=image_obj,
                upload_path=upload_path,
            )
            return jsonify(job), 202
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 409

    @flask_app.get("/api/jobs/<job_id>")
    @protected
    def api_job_status(job_id: str):
        job = jm.get_job(job_id)
        if job is None:
            return jsonify({"error": f"Job '{job_id}' not found."}), 404
        return jsonify(job)

    @flask_app.post("/api/jobs/<job_id>/cancel")
    @protected
    def api_job_cancel(job_id: str):
        job = jm.cancel_job(job_id)
        if job is None:
            return jsonify({"error": f"Job '{job_id}' not found."}), 404
        return jsonify(job)

    @flask_app.get("/outputs/<path:filename>")
    @protected
    def serve_output(filename: str):
        try:
            target = resolve_output_file(active_cfg.output_dir, filename)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        if not target.is_file():
            return jsonify({"error": "Output file not found."}), 404
        return send_from_directory(active_cfg.output_dir.resolve(), target.name)

    return flask_app


app = create_app()


if __name__ == "__main__":
    cfg = config.CONFIG
    config.LOGGER.info(
        "Starting HK-DigiVerse-Video-Studio on http://%s:%d (CUDA_VISIBLE_DEVICES=%s, model=%s)",
        cfg.host,
        cfg.port,
        cfg.cuda_visible_devices,
        cfg.model_id,
    )
    app.run(
        host=cfg.host,
        port=cfg.port,
        threaded=True,
        debug=False,
        use_reloader=False,
    )
