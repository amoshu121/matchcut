"""Plan and render highlights without loading the classifier."""
import csv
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
    return render_spans(source, windows(events, width), output)


def read_cuts(stream):
    """Keep the exact endpoints from a chronological Matchcut browser export."""
    rows = csv.DictReader(stream)
    if not {"start_s", "end_s"}.issubset(rows.fieldnames or []):
        raise ValueError("Expected start_s and end_s columns")
    spans = []
    for row in rows:
        try:
            start, end = float(row["start_s"]), float(row["end_s"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid timestamp on CSV line {rows.line_num}") from exc
        if not (0 <= start < end and isfinite(end)):
            raise ValueError(f"Invalid interval on CSV line {rows.line_num}")
        if spans and start < spans[-1][1]:
            raise ValueError(f"Overlapping or unordered cut on CSV line {rows.line_num}")
        spans.append((start, end))
    if not spans:
        raise ValueError("The edit list is empty")
    return spans


def render_spans(source, spans, output):
    ffmpeg = os.getenv("FFMPEG_BINARY", "ffmpeg")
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
    parser.add_argument("seconds", nargs="*", type=float)
    parser.add_argument("--csv", type=Path, help="Edit list exported by the Matchcut demo")
    parser.add_argument("--source")
    parser.add_argument("--output", default="highlight.mp4")
    args = parser.parse_args()
    if bool(args.seconds) == bool(args.csv):
        parser.error("Provide either timestamps or --csv")
    try:
        if args.csv:
            with args.csv.open(encoding="utf-8-sig", newline="") as stream:
                spans = read_cuts(stream)
        else:
            spans = windows(args.seconds)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    if args.source:
        render_spans(args.source, spans, args.output)
    print(spans)
