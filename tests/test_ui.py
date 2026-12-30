import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from autoclipper.ui import _progress_markup
from autoclipper.video import (
    VideoError,
    _download_command,
    _download_percentage,
    _yt_dlp_command,
    find_browser_cookie_spec,
    require_tool,
    run_with_progress,
)


class ProgressMarkupTest(unittest.TestCase):
    def test_progress_markup_has_percentage_and_steps(self):
        markup = _progress_markup("Analyzing...", 0.42, 1)
        self.assertIn("42%", markup)
        self.assertIn("Analyzing...", markup)
        self.assertIn("process-fill", markup)
        self.assertIn("process-step active", markup)

    def test_streamlit_upload_limit_is_500_mb(self):
        config = (
            Path(__file__).resolve().parents[1]
            / ".streamlit"
            / "config.toml"
        ).read_text(encoding="utf-8")
        self.assertIn("maxUploadSize = 500", config)

    def test_ffprobe_fallback_finds_system_tool(self):
        with patch("autoclipper.video.shutil.which", return_value=None):
            self.assertEqual(require_tool("ffprobe"), "/usr/bin/ffprobe")

    def test_ffmpeg_bundled_fallback_is_executable(self):
        ffmpeg = require_tool("ffmpeg")
        self.assertTrue(Path(ffmpeg).is_file())
        self.assertTrue(Path(ffmpeg).stat().st_mode & 0o111)

    def test_project_ffmpeg_binary_is_available(self):
        project_binary = (
            Path(__file__).resolve().parents[1]
            / "autoclipper"
            / "bin"
            / "ffmpeg"
        )
        self.assertTrue(project_binary.is_file())
        self.assertTrue(project_binary.stat().st_mode & 0o111)
        self.assertEqual(
            subprocess.run(
                [str(project_binary), "-version"],
                check=False,
                capture_output=True,
            ).returncode,
            0,
        )

    def test_download_percentage_parser(self):
        self.assertEqual(
            _download_percentage("[download] 42.5% of 10.00MiB"),
            42.5,
        )
        self.assertIsNone(_download_percentage("[info] Downloading"))

    def test_download_command_uses_browser_impersonation(self):
        command = _download_command(
            ["yt-dlp"],
            "https://example.com/video",
            "/tmp/download.mp4",
            fallback=False,
        )
        self.assertIn("--impersonate", command)
        self.assertIn("chrome", command)
        self.assertIn("--referer", command)

    def test_download_command_uses_cookie_file(self):
        command = _download_command(
            ["yt-dlp"],
            "https://example.com/video",
            "/tmp/download.mp4",
            fallback=False,
            cookie_file="/tmp/cookies.txt",
        )
        cookie_index = command.index("--cookies")
        self.assertEqual(command[cookie_index + 1], "/tmp/cookies.txt")

    def test_browser_cookie_detection(self):
        self.assertIsInstance(find_browser_cookie_spec(), (str, type(None)))

    def test_resolve_source_normalizes_domain_url(self):
        from autoclipper.video import resolve_source

        with patch(
            "autoclipper.video._yt_dlp_command",
            return_value=["yt-dlp"],
        ), patch(
            "autoclipper.video.run",
            return_value=subprocess.CompletedProcess(
                ["yt-dlp"],
                0,
                stdout="/tmp/download.mp4\n",
                stderr="",
            ),
        ), patch(
            "autoclipper.video.probe_video",
            return_value=(3.0, True),
        ), patch(
            "autoclipper.video.Path.is_file",
            return_value=True,
        ):
            resolve_source(
                "youtube.com/watch?v=4_FdQ9wBk1U&t=554s",
                Path("/tmp"),
            )

    def test_resolve_source_keeps_absolute_local_path(self):
        import tempfile

        from autoclipper.video import resolve_source

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.mp4"
            source.write_bytes(b"video")
            self.assertEqual(
                resolve_source(str(source), Path(temp)),
                source.resolve(),
            )

    def test_resolve_source_finds_download_file_without_print_path(self):
        import tempfile

        from autoclipper.video import resolve_source

        with tempfile.TemporaryDirectory() as temp:
            download_dir = Path(temp)
            (download_dir / "download.mp4").write_bytes(b"data")
            source = "https://example.com/video"
            command = [
                "/usr/bin/python3",
                "-c",
                (
                    "from pathlib import Path; "
                    "Path('download.mp4').write_bytes(b'data')"
                ),
            ]
            with patch(
                "autoclipper.video._yt_dlp_command",
                return_value=command,
            ), patch(
                "autoclipper.video.run",
                return_value=subprocess.CompletedProcess(
                    command,
                    0,
                    stdout="[download] 100%\n",
                    stderr="",
                ),
            ), patch(
                "autoclipper.video.probe_video",
                return_value=(3.0, True),
            ):
                path = resolve_source(source, download_dir)
            self.assertEqual(path, download_dir / "download.mp4")

    def test_ytdlp_command_uses_current_python_module(self):
        command = _yt_dlp_command()
        self.assertTrue(command)
        self.assertTrue(command[0].endswith("yt-dlp"))

    def test_project_ytdlp_executable_is_available(self):
        project_executable = (
            Path(__file__).resolve().parents[1]
            / "autoclipper"
            / "bin"
            / "yt-dlp"
        )
        self.assertTrue(project_executable.is_file())
        self.assertTrue(project_executable.stat().st_mode & 0o111)
        result = subprocess.run(
            [str(project_executable), "--version"],
            check=False,
            capture_output=True,
            text=True,
            env={
                "PATH": "/usr/bin:/bin",
                "PYTHONHOME": "/home/vaibhavsharma/coding/autoclipper/.venv",
                "PYTHONPATH": "/home/vaibhavsharma/coding/autoclipper/.venv/lib/python3.12/site-packages",
                "VIRTUAL_ENV": "/home/vaibhavsharma/coding/autoclipper/.venv",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("2026", result.stdout)

    def test_vendored_ytdlp_runtime_is_available(self):
        vendor = (
            Path(__file__).resolve().parents[1]
            / "autoclipper"
            / "vendor"
        )
        self.assertTrue((vendor / "yt_dlp" / "__init__.py").is_file())
        self.assertTrue((vendor / "curl_cffi" / "__init__.py").is_file())

    def test_progress_command_times_out(self):
        with self.assertRaises(VideoError):
            run_with_progress(
                [sys.executable, "-c", "import time; time.sleep(2)"],
                lambda message, fraction: None,
                timeout=0.2,
            )

    def test_progress_command_reports_output(self):
        messages = []
        run_with_progress(
            [
                sys.executable,
                "-c",
                "print('[download] 42.5% of 10.00MiB')",
            ],
            lambda message, fraction: messages.append((message, fraction)),
            timeout=2.0,
        )
        self.assertTrue(any("42%" in message for message, _ in messages))


if __name__ == "__main__":
    unittest.main()
