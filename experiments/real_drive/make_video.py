"""Encode a directory of numbered frame_*.jpg images as a video."""
import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, default=5)
    args = parser.parse_args()

    frames = [p for p in args.frames.glob("frame_*.jpg") if p.stem[6:].isdigit()]
    frames.sort(key=lambda p: int(p.stem[6:]))
    if not frames:
        parser.error("no numbered frame_*.jpg images found")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    writer = None
    try:
        for path in frames:
            image = cv2.imread(str(path))
            if image is None:
                raise OSError(f"Cannot read {path}")
            if writer is None:
                size = image.shape[1], image.shape[0]
                writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         args.fps, size)
                if not writer.isOpened():
                    raise OSError(f"Cannot open {args.output} for writing")
            if (image.shape[1], image.shape[0]) != size:
                raise ValueError(f"{path} has a different frame size")
            writer.write(image)
    finally:
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    main()
