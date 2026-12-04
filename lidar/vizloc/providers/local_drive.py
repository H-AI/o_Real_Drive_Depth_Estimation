"""Read a calibrated drive from local images and camera-frame NumPy point clouds."""
import json
from pathlib import Path

import cv2
import numpy as np


def filename_component(value):
    if not isinstance(value, str) or not value or value in (".", "..") or any(
        char in value for char in ("/", "\\", "\x00")
    ):
        raise ValueError(f"Expected a single filename component, got {value!r}")
    return value


def load_manifest(path):
    with Path(path).open(encoding="utf-8") as source:
        data = json.load(source)
    drive_id = filename_component(data["drive_id"])
    if not isinstance(data["frames"], list) or not data["frames"]:
        raise ValueError("Expected a nonempty list of frames")
    return drive_id, data["frames"]


def load_frame(directory, frame):
    """Return the stored BGR image, XYZ points in metres, and pinhole intrinsics."""
    def relative_path(key):
        path = Path(frame[key])
        if path.is_absolute():
            raise ValueError(f"{key} must be relative to the manifest")
        return directory / path

    intrinsics = np.asarray(frame["intrinsics"], dtype=float)
    if (intrinsics.shape != (4,) or not np.isfinite(intrinsics).all()
            or min(intrinsics[:2]) <= 0):
        raise ValueError("Expected finite [fx, fy, cx, cy] with positive focal lengths")
    image_path = relative_path("image")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not read {image_path}")
    points_path = relative_path("points")
    if points_path.suffix.lower() != ".npy":
        raise ValueError("Expected a .npy point cloud")
    points = np.load(points_path, allow_pickle=False)
    if isinstance(points, np.lib.npyio.NpzFile):
        points.close()
        raise ValueError("Expected a single .npy array")
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "fiu":
        raise ValueError("Expected an N x 3 array of real camera-frame coordinates")
    return image, points, intrinsics


def project_ranges(points, intrinsics, shape, point_radius):
    """Project to the nearest pixel and retain the nearest range over each footprint."""
    height, width = shape
    fx, fy, cx, cy = intrinsics
    xyz = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)].astype(float)
    with np.errstate(over="ignore", invalid="ignore"):
        x = np.floor(fx * (xyz[:, 0] / xyz[:, 2]) + cx + 0.5)
        y = np.floor(fy * (xyz[:, 1] / xyz[:, 2]) + cy + 0.5)
    visible = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    ranges = np.full(shape, np.inf)
    np.minimum.at(ranges, (y[visible].astype(int), x[visible].astype(int)),
                  np.hypot.reduce(xyz[visible], axis=1))
    if point_radius:
        diameter = 2 * point_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        ranges = cv2.erode(ranges, kernel, borderType=cv2.BORDER_REPLICATE)
    ranges[~np.isfinite(ranges)] = 0
    return ranges
