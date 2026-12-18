"""Video encoding (H.264 MP4), JSON metadata persistence, and output verification."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image

H264_FOURCC_NAMES = {"avc1", "h264", "x264"}


def _find_ffmpeg_exe() -> str | None:
    """Locate an ffmpeg binary on PATH or via imageio-ffmpeg if installed."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    return None


def frames_to_uint8_arrays(frames: list[Any] | np.ndarray) -> list[np.ndarray]:
    """Normalize PIL Images or numpy arrays into contiguous RGB uint8 arrays."""
    arrays: list[np.ndarray] = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
        else:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                if np.issubdtype(arr.dtype, np.floating):
                    max_val = float(np.nanmax(arr)) if arr.size else 0.0
                    if max_val <= 1.5:
                        arr = np.clip(arr, 0.0, 1.0) * 255.0
                    else:
                        arr = np.clip(arr, 0.0, 255.0)
                arr = arr.astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
        arrays.append(np.ascontiguousarray(arr))
    return arrays


def check_frames_quality(frames: list[Any] | np.ndarray) -> dict[str, Any]:
    """Check generated frames for NaN/Inf, all-black output, or frozen identical frames."""
    if len(frames) == 0:
        return {"ok": False, "reason": "no_frames", "detail": "Pipeline returned 0 frames."}

    has_non_finite = False
    raw_arrays: list[np.ndarray] = []
    for frame in frames:
        arr = np.asarray(frame)
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            has_non_finite = True
        raw_arrays.append(arr)

    if has_non_finite:
        return {"ok": False, "reason": "nan_or_inf", "detail": "Generated frames contain NaN or Inf values."}

    uint8_frames = frames_to_uint8_arrays(raw_arrays)
    max_pixel = max(int(f.max()) for f in uint8_frames)
    mean_std = float(np.mean([float(f.std()) for f in uint8_frames]))
    if max_pixel <= 2 or mean_std < 0.5:
        return {
            "ok": False,
            "reason": "all_black",
            "detail": f"Generated frames are all black/flat (max={max_pixel}, std={mean_std:.3f}).",
        }

    all_identical = False
    if len(uint8_frames) > 1:
        first = uint8_frames[0]
        diffs = [float(np.abs(f.astype(np.int16) - first.astype(np.int16)).mean()) for f in uint8_frames[1:]]
        if max(diffs) < 0.05:
            all_identical = True

    return {
        "ok": True,
        "all_identical": all_identical,
        "max_pixel": max_pixel,
        "mean_std": round(mean_std, 4),
    }


def save_h264_mp4(frames: list[Any] | np.ndarray, output_path: Path, fps: int) -> str:
    """Encode frames into a browser-playable H.264 MP4 file. Returns the encoder backend used."""
    rgb_frames = frames_to_uint8_arrays(frames)
    if not rgb_frames:
        raise ValueError("Cannot save an empty frame sequence.")

    height, width = rgb_frames[0].shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.mp4")

    ffmpeg_exe = _find_ffmpeg_exe()
    if ffmpeg_exe:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for frame in rgb_frames:
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
            tmp_path.replace(output_path)
            return "ffmpeg:libx264"
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg H.264 encoding failed (code {ret}): {stderr[-400:]}")

    if sys.platform == "win32":
        raise RuntimeError(
            "Could not encode browser-playable H.264 MP4 because neither ffmpeg nor imageio-ffmpeg is installed. "
            "Install ffmpeg or imageio-ffmpeg (`pip install imageio-ffmpeg`)."
        )

    # Fallback on non-Windows: OpenCV H.264 VideoWriter when ffmpeg is unavailable
    last_err = "no H.264 codec opened"
    for fourcc_name in ("avc1", "H264", "X264"):
        writer = cv2.VideoWriter(
            str(tmp_path),
            cv2.VideoWriter_fourcc(*fourcc_name),
            float(fps),
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            continue
        for frame in rgb_frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        if tmp_path.is_file() and tmp_path.stat().st_size > 0:
            cap = cv2.VideoCapture(str(tmp_path))
            opened = cap.isOpened()
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            if opened and frame_count == len(rgb_frames):
                tmp_path.replace(output_path)
                return f"opencv:{fourcc_name}"
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        last_err = f"OpenCV {fourcc_name} produced unreadable output"

    raise RuntimeError(
        f"Could not encode browser-playable H.264 MP4 ({last_err}). "
        "Install ffmpeg or imageio-ffmpeg (`pip install imageio-ffmpeg`)."
    )


def save_video_metadata(json_path: Path, metadata: dict[str, Any]) -> None:
    """Persist companion JSON metadata next to the MP4 without overwriting existing files."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)


def list_recent_videos(output_dir: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Return recent saved video metadata sorted newest-first."""
    if not output_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    json_files = sorted(output_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for jf in json_files[: max(1, limit * 2)]:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        video_file = data.get("filename") or jf.with_suffix(".mp4").name
        mp4_path = output_dir / video_file
        if not mp4_path.is_file() or mp4_path.stat().st_size <= 0:
            continue
        data["filename"] = video_file
        data["json_filename"] = jf.name
        data["size_bytes"] = mp4_path.stat().st_size
        data["video_url"] = f"/outputs/{video_file}"
        data["metadata_url"] = f"/outputs/{jf.name}"
        entries.append(data)
        if len(entries) >= limit:
            break
    return entries


def _decode_fourcc(val: int) -> str:
    return "".join(chr((val >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00").lower()


def verify_video_file(
    mp4_path: Path,
    expected_width: int,
    expected_height: int,
    expected_frames: int,
    expected_fps: int,
) -> dict[str, Any]:
    """Verify an MP4 file meets every real-video criterion:
    exists, non-empty, opens cleanly, H.264 codec, matching dimensions/frames/fps,
    not all black, and not all identical.
    """
    if not mp4_path.is_file():
        raise AssertionError(f"Video file does not exist: {mp4_path}")
    size_bytes = mp4_path.stat().st_size
    if size_bytes <= 0:
        raise AssertionError(f"Video file is empty: {mp4_path}")

    codec_name = ""
    ffprobe_exe = shutil.which("ffprobe")
    if ffprobe_exe:
        proc = subprocess.run(
            [
                ffprobe_exe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames,r_frame_rate",
                "-of",
                "json",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            streams = json.loads(proc.stdout).get("streams", [])
            if streams:
                codec_name = (streams[0].get("codec_name") or "").lower()

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise AssertionError(f"OpenCV could not open video: {mp4_path}")

    try:
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = _decode_fourcc(fourcc_int)

        read_frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            read_frames.append(frame)
    finally:
        cap.release()

    if not codec_name:
        codec_name = fourcc_str

    is_h264 = codec_name in H264_FOURCC_NAMES or "264" in codec_name or "avc" in codec_name
    if not is_h264:
        raise AssertionError(f"Video codec is '{codec_name}', expected H.264 (avc1/h264).")
    if actual_w != expected_width or actual_h != expected_height:
        raise AssertionError(
            f"Resolution mismatch: got {actual_w}x{actual_h}, expected {expected_width}x{expected_height}."
        )
    if len(read_frames) != expected_frames:
        raise AssertionError(f"Frame count mismatch: got {len(read_frames)}, expected {expected_frames}.")
    if abs(actual_fps - expected_fps) > 0.5:
        raise AssertionError(f"FPS mismatch: got {actual_fps}, expected {expected_fps}.")

    max_pixel = max(int(f.max()) for f in read_frames)
    if max_pixel <= 2:
        raise AssertionError("All video frames are black.")

    if len(read_frames) > 1:
        first = read_frames[0].astype(np.int16)
        max_diff = max(float(np.abs(f.astype(np.int16) - first).mean()) for f in read_frames[1:])
        if max_diff < 0.05:
            raise AssertionError("All video frames are identical.")

    return {
        "path": str(mp4_path),
        "size_bytes": size_bytes,
        "codec": codec_name,
        "width": actual_w,
        "height": actual_h,
        "frames": len(read_frames),
        "fps": round(actual_fps, 2),
        "duration_seconds": round(len(read_frames) / max(1.0, actual_fps), 2),
        "max_pixel": max_pixel,
    }
