"""Integration check using generated test patterns and no model downloads."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from timeline import cut_video

FFMPEG = os.getenv("FFMPEG_BINARY", "ffmpeg")


@unittest.skipUnless(shutil.which(FFMPEG), "FFmpeg required")
class VideoTest(unittest.TestCase):
    def test_audio_and_silent_input(self):
        import cv2
        for sound in [False, True]:
            with self.subTest(audio=sound), tempfile.TemporaryDirectory() as td:
                source = Path(td) / "source.mp4"
                out = Path(td) / "output.mp4"
                audio = ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo"] if sound else []
                subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=10",
                                *audio, "-t", "6", "-c:v", "libx264", str(source)], check=True)
                cut_video(source, [1, 4], out, 2)
                cap = cv2.VideoCapture(str(out))
                duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
                cap.release()
                self.assertAlmostEqual(duration, 4, delta=0.2)
                if sound:
                    subprocess.run([FFMPEG, "-v", "error", "-i", str(out), "-map", "0:a:0",
                                    "-f", "null", "-"], check=True)
