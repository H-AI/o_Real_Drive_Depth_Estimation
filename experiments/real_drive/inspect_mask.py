"""Inspect a depth PNG and save its validity mask."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("depth", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    depth = cv2.imread(str(args.depth), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise OSError(f"Cannot read {args.depth}")
    if depth.ndim == 3:
        depth = depth[..., 0]
    bins = [*range(11), *range(20, 150, 10), 260]
    hist, _ = np.histogram(depth, bins=bins)
    print("Histogram:", hist, "sum:", hist.sum())
    valid = (depth > 1e-3) & (depth < 256)
    print("Valid pixels:", valid.sum())
    mask = valid.astype(np.uint8) * 255
    if not cv2.imwrite(str(args.output), mask):
        raise OSError(f"Cannot write {args.output}")
    if not args.no_show:
        cv2.imshow("Mask", mask)
        cv2.waitKey()


if __name__ == "__main__":
    main()
