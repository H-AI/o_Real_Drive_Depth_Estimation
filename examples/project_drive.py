"""Generate and project a small calibrated frame using local files only."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from vizloc.real_drive import export_drive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output/example"))
    args = parser.parse_args()

    with TemporaryDirectory() as directory:
        root = Path(directory)
        height, width = 24, 32
        fx, fy, cx, cy = 24., 24., 16., 12.
        # Sample a flat surface ten metres ahead of the camera.
        u, v = np.meshgrid(np.arange(2, width, 2), np.arange(2, height, 2))
        z = np.full(u.size, 10.)
        points = np.column_stack(((u.ravel() - cx) * z / fx, (v.ravel() - cy) * z / fy, z))
        np.save(root / "points.npy", points)
        image = np.full((height, width, 3), 120, dtype=np.uint8)
        if not cv2.imwrite(str(root / "frame.png"), image):
            raise OSError("Could not write the sample image")
        manifest = root / "drive.json"
        manifest.write_text(json.dumps({
            "drive_id": "sample_drive",
            "frames": [{
                "id": "frame_0001", "image": "frame.png", "points": "points.npy",
                "intrinsics": [fx, fy, cx, cy],
            }],
        }), encoding="utf-8")
        result = export_drive(manifest, args.output_dir, frame_stride=1)
    print(result)
    return int(result.written != 1 or result.failed or result.drive_failures)


if __name__ == "__main__":
    raise SystemExit(main())
