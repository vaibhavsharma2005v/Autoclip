import subprocess
import tempfile
import unittest
from pathlib import Path

from autoclipper.video import (
    _parse_motion,
    chunk_video,
    extract_features,
    probe_video,
)


class VideoTest(unittest.TestCase):
    def test_motion_parser_reads_metadata_stdout(self):
        output = (
            "frame:0    pts:1       pts_time:1\n"
            "lavfi.signalstats.YDIF=12.5\n"
        )
        self.assertEqual(_parse_motion(output), {1: 12.5})

    def test_probe_and_extract_features(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=320x180:rate=25:duration=3",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=3",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(path),
                ],
                check=True,
            )
            duration, has_audio = probe_video(path)
            self.assertGreater(duration, 2.0)
            self.assertTrue(has_audio)
            features = extract_features(path, duration, has_audio)
            self.assertGreaterEqual(len(features), 3)
            self.assertEqual(len(features[0]), 3)

    def test_probe_video_without_ffprobe(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "silent.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=320x180:rate=25:duration=2",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(path),
                ],
                check=True,
            )
            duration, has_audio = probe_video(path)
            self.assertGreater(duration, 1.0)
            self.assertFalse(has_audio)

    def test_probe_video_rejects_audio_only(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audio.m4a"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=2",
                    "-c:a",
                    "aac",
                    str(path),
                ],
                check=True,
            )
            with self.assertRaisesRegex(RuntimeError, "No video stream"):
                probe_video(path)

    def test_chunk_video_creates_valid_mp4(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.mp4"
            output = Path(temp) / "chunk.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=320x180:rate=25:duration=5",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ],
                check=True,
            )
            chunk_video(source, output, 1.0, 3.0)
            duration, has_audio = probe_video(output)
            self.assertGreater(duration, 2.0)
            self.assertFalse(has_audio)

    def test_probe_video_decode_full_uses_last_timestamp(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=320x180:rate=25:duration=5",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(path),
                ],
                check=True,
            )
            duration, _ = probe_video(path, decode_full=True)
            self.assertGreater(duration, 4.0)
            self.assertLess(duration, 5.2)


if __name__ == "__main__":
    unittest.main()
