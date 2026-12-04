"""Compute the stored depth range for PNG labels."""
import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="root directory of depth PNGs")
    parser.add_argument("--ignore-255", action="store_true",
                        help="treat pixel value 255 as missing (zero)")
    args = parser.parse_args()
    minimum = maximum = None
    for path in args.directory.rglob("*.png"):
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise OSError(f"Cannot read {path}")
        if args.ignore_255:
            depth[depth == 255] = 0
        lower, upper = depth.min(), depth.max()
        minimum = lower if minimum is None else min(lower, minimum)
        maximum = upper if maximum is None else max(upper, maximum)
    if minimum is None:
        parser.error(f"no depth PNGs in {args.directory}")
    print("Ground truth depth range:", minimum, maximum)


if __name__ == "__main__":
    main()
