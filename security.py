"""Security helpers: optional VIDEO_ACCESS_KEY enforcement, upload validation, and safe file serving."""
from __future__ import annotations

from functools import wraps
import hmac
from io import BytesIO
from pathlib import Path
import re
import uuid

from flask import jsonify, request
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG", "WEBP"}
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")


def extract_access_key_from_request() -> str:
    """Read an access key from X-Access-Key header, Bearer token, or query param."""
    header_key = (request.headers.get("X-Access-Key") or "").strip()
    if header_key:
        return header_key
    auth_header = (request.headers.get("Authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return (request.args.get("key") or "").strip()


def is_authorized(expected_key: str) -> bool:
    """Constant-time check for optional VIDEO_ACCESS_KEY."""
    if not expected_key:
        return True
    provided = extract_access_key_from_request()
    if not provided:
        return False
    return hmac.compare_digest(provided, expected_key)


def require_access_key(config_getter):
    """Decorator enforcing VIDEO_ACCESS_KEY when configured."""

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            cfg = config_getter()
            if not is_authorized(cfg.access_key):
                return jsonify({"error": "Unauthorized: valid VIDEO_ACCESS_KEY required."}), 401
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def validate_safe_output_filename(filename: str) -> str:
    """Reject path traversal or unsafe characters in output file requests."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid output filename.")
    if not SAFE_FILENAME_RE.match(filename):
        raise ValueError("Invalid output filename.")
    if not (filename.endswith(".mp4") or filename.endswith(".json")):
        raise ValueError("Only .mp4 and .json files may be served from outputs.")
    return filename


def resolve_output_file(output_dir: Path, filename: str) -> Path:
    """Resolve a validated filename strictly inside output_dir."""
    safe_name = validate_safe_output_filename(filename)
    base = output_dir.resolve()
    target = (base / safe_name).resolve()
    if target.parent != base:
        raise ValueError("Path traversal is not permitted.")
    return target


def validate_and_save_upload(
    file_storage,
    upload_dir: Path,
    max_upload_mb: int = 16,
) -> tuple[Path, Image.Image]:
    """Validate an uploaded image (extension, size, Pillow integrity) and save with a random safe name."""
    if file_storage is None or not getattr(file_storage, "filename", ""):
        raise ValueError("No image file provided.")

    raw_name = Path(file_storage.filename).name
    ext = Path(raw_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("Unsupported image format. Allowed types: png, jpg, webp.")

    max_bytes = max(1, max_upload_mb) * 1024 * 1024
    raw_bytes = file_storage.read(max_bytes + 1)
    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Image exceeds maximum upload limit of {max_upload_mb} MB.")

    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise ValueError("Invalid image content. Allowed formats: PNG, JPEG, WEBP.")
            probe.verify()
        with Image.open(BytesIO(raw_bytes)) as reopened:
            image = ImageOps.exif_transpose(reopened).convert("RGB")
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Corrupted or unreadable image file: {exc}") from exc

    upload_dir.mkdir(parents=True, exist_ok=True)
    save_ext = ".jpg" if fmt == "JPEG" else f".{fmt.lower()}"
    safe_filename = f"upload_{uuid.uuid4().hex[:16]}{save_ext}"
    saved_path = (upload_dir.resolve() / safe_filename).resolve()
    image.save(saved_path)
    return saved_path, image
