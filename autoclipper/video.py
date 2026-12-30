from __future__ import annotations

import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse


class VideoError(RuntimeError):
    pass


def require_tool(name: str) -> str:
    project_binary = Path(__file__).resolve().parent / "bin" / name
    if project_binary.is_file() and project_binary.stat().st_mode & 0o111:
        try:
            result = subprocess.run(
                [str(project_binary), "-version"],
                check=False,
                capture_output=True,
                timeout=2.0,
            )
            if result.returncode == 0:
                return str(project_binary)
        except (OSError, subprocess.TimeoutExpired):
            pass

    if name == "ffmpeg":
        try:
            import imageio_ffmpeg

            bundled = imageio_ffmpeg.get_ffmpeg_exe()
            if Path(bundled).is_file():
                try:
                    result = subprocess.run(
                        [bundled, "-version"],
                        check=False,
                        capture_output=True,
                        timeout=2.0,
                    )
                    if result.returncode == 0:
                        return bundled
                except (OSError, subprocess.TimeoutExpired):
                    pass
        except (ImportError, OSError):
            pass

    tool = shutil.which(name)
    if tool:
        return tool
    common_locations = (
        Path("/usr/bin") / name,
        Path("/usr/local/bin") / name,
        Path("/bin") / name,
    )
    for location in common_locations:
        if location.is_file() and location.stat().st_mode & 0o111:
            return str(location)
    raise VideoError(
        f"Required tool not found: {name}. "
        "The project-local FFmpeg binary could not be executed."
    )


def run(command: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoError(
            f"{command[0]} timed out after {int(timeout or 0)} seconds"
        ) from exc
    except OSError as exc:
        raise VideoError(f"Could not run {command[0]}: {exc}") from exc
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        raise VideoError(f"{command[0]} failed: {details}")
    return result


def _python_has_module(python: str, module: str) -> bool:
    try:
        result = subprocess.run(
            [python, "-c", f"import {module}"],
            check=False,
            capture_output=True,
            timeout=3.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _yt_dlp_command() -> list[str]:
    project_executable = (
        Path(__file__).resolve().parent / "bin" / "yt-dlp"
    )
    if (
        project_executable.is_file()
        and project_executable.stat().st_mode & 0o111
    ):
        return [str(project_executable)]

    candidate_python = [
        "/usr/bin/python3",
        "/usr/bin/python3.14",
        sys.executable,
    ]
    seen: set[str] = set()
    for python in candidate_python:
        if python in seen or not Path(python).is_file():
            continue
        if ".venv" in Path(python).parts:
            continue
        seen.add(python)
        if _python_has_module(python, "yt_dlp") and _python_has_module(
            python,
            "curl_cffi",
        ):
            return [python, "-m", "yt_dlp"]

    for python in candidate_python:
        if (
            python in seen
            and ".venv" not in Path(python).parts
            and _python_has_module(python, "yt_dlp")
        ):
            return [python, "-m", "yt_dlp"]

    executable_candidates = (
        Path("/var/data/python/bin/yt-dlp"),
        Path("/usr/local/bin/yt-dlp"),
        Path("/usr/bin/yt-dlp"),
    )
    for executable in executable_candidates:
        if executable.is_file() and executable.stat().st_mode & 0o111:
            return [str(executable)]

    executable = shutil.which("yt-dlp")
    if executable and ".venv" not in Path(executable).parts:
        return [executable]
    raise VideoError("Required tool not found: yt-dlp")


def _download_percentage(line: str) -> float | None:
    match = re.search(r"\[download\]\s+(\d+(?:\.\d+)?)%", line)
    if not match:
        return None
    return min(100.0, float(match.group(1)))


def run_with_progress(
    command: list[str],
    progress_callback: Callable[[str, float], None],
    *,
    timeout: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise VideoError(f"Could not run {command[0]}: {exc}") from exc

    output_lines: list[str] = []
    started = time.monotonic()
    assert process.stdout is not None
    output_queue: queue.Queue[str | None] = queue.Queue()

    def read_output() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            output_queue.put(line)
        output_queue.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    try:
        while True:
            try:
                line = output_queue.get(timeout=1.0)
            except queue.Empty:
                if time.monotonic() - started > timeout:
                    process.kill()
                    process.wait()
                    raise VideoError(
                        f"{command[0]} timed out after {int(timeout)} seconds"
                    )
                continue
            if line is None:
                break
            output_lines.append(line)
            percentage = _download_percentage(line)
            if percentage is not None:
                progress_callback(
                    f"Downloading video... {percentage:.0f}%",
                    0.02 + 0.06 * percentage / 100.0,
                )
            elif "[Merger]" in line:
                progress_callback("Merging video and audio...", 0.075)
            elif "[ExtractAudio]" in line:
                progress_callback("Preparing downloaded audio...", 0.075)
            if time.monotonic() - started > timeout:
                process.kill()
                process.wait()
                raise VideoError(
                    f"{command[0]} timed out after {int(timeout)} seconds"
                )
    except OSError as exc:
        process.kill()
        process.wait()
        raise VideoError(f"Could not read {command[0]} output: {exc}") from exc
    finally:
        process.stdout.close()

    reader.join(timeout=1.0)
    return_code = process.wait()
    output = "".join(output_lines)
    if return_code != 0:
        details = output.strip()
        raise VideoError(f"{command[0]} failed: {details}")
    return subprocess.CompletedProcess(command, return_code, stdout=output, stderr="")


def _download_command(
    yt_dlp: list[str],
    source: str,
    output_template: str,
    *,
    fallback: bool,
    cookie_file: str | None = None,
    cookie_browser: str | None = None,
) -> list[str]:
    command = [
        *yt_dlp,
        "--no-warnings",
        "--no-part",
        "--newline",
        "--progress",
        "--restrict-filenames",
        "--socket-timeout",
        "30",
        "--retries",
        "2",
        "--fragment-retries",
        "2",
        "--max-filesize",
        "500M",
        "--impersonate",
        "chrome",
        "--referer",
        source,
        "--user-agent",
        (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "--format",
        "bv*[height<=1080]+ba/b",
        "--merge-output-format",
        "mp4",
        "--print",
        "after_move:filepath",
        "--output",
        output_template,
        source,
    ]
    cookie_args: list[str] = []
    if cookie_file:
        cookie_args = ["--cookies", cookie_file]
    elif cookie_browser:
        cookie_args = ["--cookies-from-browser", cookie_browser]
    if cookie_args:
        command[1:1] = cookie_args
    if fallback:
        command[-1:] = [
            "--extractor-args",
            "youtube:player_client=android",
            source,
        ]
    return command


def find_browser_cookie_spec() -> str | None:
    home = Path.home()
    browser_profiles = (
        (
            "firefox",
            home / ".config" / "mozilla" / "firefox",
            home / ".mozilla" / "firefox",
        ),
        (
            "brave",
            home / ".config" / "BraveSoftware" / "Brave-Browser",
            home / ".var" / "app" / "com.brave.Browser" / "config"
            / "BraveSoftware" / "Brave-Browser",
        ),
        (
            "chrome",
            home / ".config" / "google-chrome",
            home / ".var" / "app" / "com.google.Chrome" / "config"
            / "google-chrome",
        ),
        (
            "chromium",
            home / ".config" / "chromium",
            home / ".var" / "app" / "org.chromium.Chromium" / "config"
            / "chromium",
        ),
    )
    for browser, *roots in browser_profiles:
        for root in roots:
            if not root.is_dir():
                continue
            profiles = sorted(root.rglob("cookies.sqlite"))
            if browser == "firefox" and profiles:
                return f"firefox:{profiles[0].parent}"
            cookie_db = sorted(root.rglob("Cookies"))
            if cookie_db:
                return f"{browser}:{cookie_db[0].parent}"
    return None


def resolve_source(
    source: str,
    download_dir: Path,
    progress_callback: Callable[[str, float], None] | None = None,
    cookie_file: str | None = None,
    cookie_browser: str | None = None,
) -> Path:
    source = source.strip()
    local_source = Path(source).expanduser()
    if local_source.is_file():
        return local_source.resolve()

    parsed_source = urlparse(source)
    if (
        not parsed_source.scheme
        and "." in parsed_source.path
        and "/" in parsed_source.path
        and not parsed_source.path.startswith("/")
        and "." in parsed_source.path.split("/", 1)[0]
    ):
        source = f"https://{source}"
    parsed = urlparse(source)
    if parsed.scheme not in {"http", "https"}:
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise VideoError(f"Input file not found: {path}")
        return path

    yt_dlp = _yt_dlp_command()
    download_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(download_dir / "download.%(ext)s")
    if cookie_browser == "auto":
        cookie_browser = find_browser_cookie_spec()
    command = _download_command(
        yt_dlp,
        source,
        output_template,
        fallback=False,
        cookie_file=cookie_file,
        cookie_browser=cookie_browser,
    )
    if progress_callback:
        progress_callback("Downloading video...", 0.02)
        try:
            result = run_with_progress(command, progress_callback)
        except VideoError as exc:
            error_text = str(exc)
            bot_check = (
                "Sign in to confirm" in error_text
                or "bot" in error_text.lower()
            )
            if (
                "403" not in error_text
                and "Forbidden" not in error_text
                and not bot_check
            ):
                downloaded = _find_downloaded_video(download_dir)
                if downloaded is not None:
                    return downloaded
                raise
            if progress_callback:
                progress_callback("Retrying with browser-compatible access...", 0.02)
            fallback_command = _download_command(
                yt_dlp,
                source,
                output_template,
                fallback=True,
                cookie_file=cookie_file,
                cookie_browser=cookie_browser,
            )
            try:
                result = run_with_progress(fallback_command, progress_callback)
            except VideoError:
                downloaded = _find_downloaded_video(download_dir)
                if downloaded is not None:
                    return downloaded
                raise
    else:
        try:
            result = run(command)
        except VideoError as exc:
            error_text = str(exc)
            bot_check = (
                "Sign in to confirm" in error_text
                or "bot" in error_text.lower()
            )
            if (
                "403" not in error_text
                and "Forbidden" not in error_text
                and not bot_check
            ):
                downloaded = _find_downloaded_video(download_dir)
                if downloaded is not None:
                    return downloaded
                raise
            fallback_command = _download_command(
                yt_dlp,
                source,
                output_template,
                fallback=True,
                cookie_file=cookie_file,
                cookie_browser=cookie_browser,
            )
            try:
                result = run(fallback_command)
            except VideoError:
                downloaded = _find_downloaded_video(download_dir)
                if downloaded is not None:
                    return downloaded
                raise
    output = result.stdout.strip().splitlines()
    for line in reversed(output):
        candidate = Path(line).expanduser()
        if candidate.is_file():
            try:
                probe_video(candidate)
                return candidate.resolve()
            except VideoError:
                continue

    downloaded = _find_downloaded_video(download_dir)
    if downloaded is not None:
        return downloaded
    raise VideoError(
        "yt-dlp did not create a downloadable video stream"
    )


def _find_downloaded_video(download_dir: Path) -> Path | None:
    downloaded_files = sorted(
        download_dir.glob("download.*"),
        key=lambda candidate: candidate.stat().st_mtime,
        reverse=True,
    )
    preferred = download_dir / "download.mp4"
    if preferred.is_file():
        downloaded_files.insert(0, preferred)
    for candidate in downloaded_files:
        try:
            probe_video(candidate)
            return candidate.resolve()
        except VideoError:
            continue
    return None


def _parse_time(value: str) -> float:
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def probe_video(
    path: Path,
    *,
    decode_full: bool = False,
) -> tuple[float, bool]:
    ffmpeg = require_tool("ffmpeg")
    result = run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "info",
            "-i",
            str(path),
            "-t",
            "0.001",
            "-f",
            "null",
            "-",
        ]
    )
    duration_match = re.search(
        r"Duration:\s+(\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)",
        result.stderr,
    )
    if duration_match is None:
        raise VideoError(f"Could not determine duration for {path}")
    hours, minutes, seconds = duration_match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    has_audio = bool(re.search(r"Stream #\S+.*\bAudio:", result.stderr))
    has_video = bool(re.search(r"Stream #\S+.*\bVideo:", result.stderr))
    if duration <= 0:
        raise VideoError(f"Could not determine duration for {path}")
    if not has_video:
        raise VideoError(f"No video stream found in {path}")

    if decode_full:
        decode_result = run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "info",
                "-err_detect",
                "ignore_err",
                "-fflags",
                "+discardcorrupt",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ]
        )
        decode_output = decode_result.stdout + "\n" + decode_result.stderr
        decoded_times = re.findall(
            r"time=(\d{2}:\d{2}:\d{2}(?:\.\d+)?)",
            decode_output,
        )
        if decoded_times:
            decoded_duration = _parse_time(decoded_times[-1])
            if decoded_duration > 0:
                duration = min(duration, decoded_duration)
    return duration, has_audio


def chunk_video(source: Path, output: Path, start: float, duration: float) -> None:
    ffmpeg = require_tool("ffmpeg")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(
        f"{output.stem}.tmp{output.suffix}"
    )
    attempts = (
        (
            "-ss",
            f"{start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{duration:.3f}",
        ),
        (
            "-i",
            str(source),
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
        ),
    )

    last_error: VideoError | None = None
    for seek_arguments in attempts:
        temporary_output.unlink(missing_ok=True)
        command = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            *seek_arguments,
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(temporary_output),
        ]
        try:
            run(command)
            probe_video(temporary_output)
            temporary_output.replace(output)
            return
        except VideoError as exc:
            last_error = exc

    temporary_output.unlink(missing_ok=True)
    raise VideoError(
        f"Could not create a valid chunk at {start:.3f}s: {last_error}"
    )


def extract_clip(source: Path, output: Path, start: float, duration: float) -> None:
    ffmpeg = require_tool("ffmpeg")
    output.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )


def _parse_audio(stderr: str) -> dict[int, float]:
    values: dict[int, list[float]] = {}
    current_time: float | None = None
    for line in stderr.splitlines():
        frame_match = re.search(r"pts_time:(-?\d+(?:\.\d+)?)", line)
        if frame_match:
            current_time = float(frame_match.group(1))
            continue
        rms_match = re.search(
            r"lavfi\.astats\.Overall\.RMS_level=(-?\d+(?:\.\d+)?|-inf)",
            line,
        )
        if rms_match and current_time is not None:
            rms = rms_match.group(1)
            if rms != "-inf":
                values.setdefault(int(current_time), []).append(float(rms))
    return {
        second: sum(items) / len(items)
        for second, items in values.items()
    }


def _parse_motion(stderr: str) -> dict[int, float]:
    values: dict[int, float] = {}
    current_time: float | None = None
    for line in stderr.splitlines():
        frame_match = re.search(r"pts_time:(-?\d+(?:\.\d+)?)", line)
        if frame_match:
            current_time = float(frame_match.group(1))
            continue
        motion_match = re.search(r"lavfi\.signalstats\.YDIF=(-?\d+(?:\.\d+)?)", line)
        if motion_match and current_time is not None:
            values[int(current_time)] = float(motion_match.group(1))
    return values


def _parse_scene(stderr: str) -> dict[int, float]:
    values: dict[int, float] = {}
    current_time: float | None = None
    for line in stderr.splitlines():
        frame_match = re.search(r"pts_time:(-?\d+(?:\.\d+)?)", line)
        if frame_match:
            current_time = float(frame_match.group(1))
            continue
        scene_match = re.search(r"lavfi\.scene_score=(-?\d+(?:\.\d+)?)", line)
        if scene_match and current_time is not None:
            values[int(current_time)] = float(scene_match.group(1))
    return values


def extract_features(path: Path, duration: float, has_audio: bool) -> list[list[float]]:
    ffmpeg = require_tool("ffmpeg")
    seconds = max(1, int(duration + 0.999))
    audio_values: dict[int, float] = {}

    if has_audio:
        audio_result = run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "info",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-af",
                (
                    "astats=metadata=1:reset=1,"
                    "ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-"
                ),
                "-f",
                "null",
                "-",
            ]
        )
        audio_values = _parse_audio(
            audio_result.stdout + "\n" + audio_result.stderr
        )

    motion_result = run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "info",
            "-i",
            str(path),
            "-vf",
            (
                "fps=1,scale=160:-1,tblend=all_mode=difference,"
                "signalstats,metadata=print:file=-"
            ),
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    motion_values = _parse_motion(
        motion_result.stdout + "\n" + motion_result.stderr
    )

    scene_result = run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "info",
            "-i",
            str(path),
            "-vf",
            "fps=1,select='gt(scene,0.05)',metadata=print:file=-",
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    scene_values = _parse_scene(
        scene_result.stdout + "\n" + scene_result.stderr
    )

    features: list[list[float]] = []
    for second in range(seconds):
        features.append(
            [
                audio_values.get(second, -60.0),
                motion_values.get(second, 0.0),
                scene_values.get(second, 0.0),
            ]
        )
    return features
