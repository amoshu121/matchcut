"""Plan and render highlights without loading the classifier."""
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess


def windows(events, width=5.0):
    if not isfinite(width) or width <= 0:
        raise ValueError("Clip width must be positive")
    result = []
    for t in sorted(events):
        if not isfinite(t) or t < 0:
            raise ValueError("Expected a non-negative time in seconds")
        start, end = max(0, t - width / 2), t + width / 2
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return result


def cut_video(source, events, output, width=5.0):
    ffmpeg = os.getenv("FFMPEG_BINARY", "ffmpeg")
    spans = windows(events, width)
    if not spans:
        return []
    command = [ffmpeg, "-nostdin", "-v", "error", "-n"]
    with TemporaryDirectory() as tmp:
        playlist = Path(tmp) / "clips.txt"
        names = []
        for i, (start, end) in enumerate(spans):
            name = f"clip{i}.mp4"
            names.append(f"file '{name}'")
            subprocess.run(command + ["-ss", str(start), "-i", str(Path(source).resolve()),
                "-t", str(end - start), "-map", "0:v:0", "-map", "0:a:0?",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(Path(tmp) / name)], check=True)
        playlist.write_text("\n".join(names), encoding="ascii")
        subprocess.run(command + ["-f", "concat", "-i", playlist.name, "-c", "copy",
                                  "-movflags", "+faststart", str(Path(output).resolve())],
                       cwd=tmp, check=True)
    return spans


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("seconds", nargs="+", type=float)
    parser.add_argument("--source")
    parser.add_argument("--output", default="highlight.mp4")
    args = parser.parse_args()
    if args.source:
        print(cut_video(args.source, args.seconds, args.output))
    else:
        print(windows(args.seconds))
