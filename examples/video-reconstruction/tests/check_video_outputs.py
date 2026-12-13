"""Run the PC example against the bundled 24-frame moving-cat fixture on CPU."""

import argparse
import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
VIDEO = HERE / "moving-cat.mp4"


def frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def border_coverage(before, after, box):
    """Fraction of each edge with a visible change within two pixels."""
    x1, y1, x2, y2 = box
    changed = cv2.absdiff(before, after).max(axis=2) > 35
    near = cv2.dilate(changed.astype(np.uint8), np.ones((5, 5), np.uint8))
    return min(
        near[y1, x1:x2].mean(), near[y2, x1:x2].mean(),
        near[y1:y2, x1].mean(), near[y1:y2, x2].mean(),
    )


def verify(output):
    with output.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_frame = {int(row["frame"]): row for row in rows}
    assert len(rows) == len(by_frame) == 20 and set(by_frame) == set(range(3, 23)), (
        "Expected one cat on frames 3–22 and no detections on the four blank frames"
    )

    originals = list(frames(VIDEO))
    marked = list(frames(output))
    assert len(originals) == len(marked) == 24, "Expected two complete 24-frame videos"
    captured = output.parent / "frames"
    expected_jpegs = {f"frame_{n:08d}.jpg" for n in range(1, 25, 5)}
    assert {p.name for p in captured.glob("*.jpg")} == expected_jpegs
    for n, (before, after) in enumerate(zip(originals, marked), start=1):
        assert before.shape == after.shape == (288, 480, 3)
        if (n - 1) % 5 == 0:
            ok, encoded = cv2.imencode(".jpg", before, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ok and encoded.tobytes() == (captured / f"frame_{n:08d}.jpg").read_bytes()
        if n in by_frame:
            row = by_frame[n]
            assert row["class"] == "cat" and 0.35 <= float(row["confidence"]) <= 1
            assert math.isclose(float(row["time_sec"]), (n - 1) / 8, abs_tol=0.001)
            box = tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
            x1, y1, x2, y2 = box
            assert 0 <= x1 < x2 < 480 and 0 <= y1 < y2 < 288
            # MP4 encoding can change nearby pixels even away from a box.
            assert border_coverage(before, after, box) > 0.80, f"Box mismatch on frame {n}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO11n weights")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "marked.mp4"
        subprocess.run([
            sys.executable, str(HERE.parent / "detect_video.py"),
            "--source", str(VIDEO), "--model", args.model, "--device", "cpu",
            "--no-display", "--output", str(out), "--extract-frames", "--frame-step", "5",
            "--frame-dir", str(out.parent / "frames"),
        ], check=True)
        verify(out)
    print("PASS: 24 frames, 20 CSV boxes and timestamps, 4 blank frames, 5 original JPEGs.")


if __name__ == "__main__":
    main()
