"""Generate aligned RGB images, camera-to-point ranges, and validity masks."""
import logging
import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from vizloc.providers.local_drive import filename_component, load_frame, load_manifest, project_ranges

LOG = logging.getLogger(__name__)
MIN_DEPTH = 1e-3
MAX_DEPTH = 256


@dataclass
class ExportSummary:
    """Sampled frame counts and the number of drives that failed setup."""
    written: int = 0
    filtered: int = 0
    failed: int = 0
    drive_failures: int = 0


def _write_images(outputs):
    # Stage all three encodings before replacing any existing capture files.
    with ExitStack() as stack:
        moves = []
        for destination, image in outputs:
            tmp = Path(stack.enter_context(TemporaryDirectory(dir=destination.parent)))
            staged = tmp / destination.name
            if not cv2.imwrite(str(staged), image):
                raise OSError(f"Could not encode {destination}")
            backup = None
            if destination.exists():
                backup = tmp / "previous"
                os.link(destination, backup)
            moves.append((staged, destination, backup))

        committed = []
        try:
            for staged, destination, backup in moves:
                staged.replace(destination)
                committed.append((destination, backup))
        except OSError:
            for destination, backup in reversed(committed):
                if backup is None:
                    destination.unlink()
                else:
                    backup.replace(destination)
            raise


def export_drive(manifest, output_dir, frame_stride=5, point_radius=1):
    """Write aligned PNG triples for sampled frames and count all export outcomes."""
    if type(frame_stride) is not int or frame_stride < 1:
        raise ValueError("frame_stride must be a positive integer")
    if type(point_radius) is not int or point_radius < 0:
        raise ValueError("point_radius must be a nonnegative integer")

    manifest = Path(manifest)
    summary = ExportSummary()
    try:
        drive_id, frames = load_manifest(manifest)
        rgb_dir, depth_dir, mask_dir = directories = [
            Path(output_dir) / kind / drive_id for kind in ("rgb", "depth", "mask")
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        LOG.error("Manifest %s: %s", manifest, error)
        summary.drive_failures += 1
        return summary

    seen = set()
    for index in range(0, len(frames), frame_stride):
        frame = frames[index]
        frame_id = frame.get("id") if isinstance(frame, dict) else None
        try:
            name = filename_component(frame_id) + ".png"
            if name in seen:
                raise ValueError(f"Duplicate frame ID {frame_id!r}")
            seen.add(name)
            image, points, intrinsics = load_frame(manifest.parent, frame)
            depth = project_ranges(points, intrinsics, image.shape[:2], point_radius)
            if depth.mean() < 1 or image.mean() > 215:
                summary.filtered += 1
                continue
            encoded = np.clip(np.rint(depth), 0, 255).astype(np.uint8)
            mask = ((depth > MIN_DEPTH) & (depth < MAX_DEPTH)).astype(np.uint8) * 255
            _write_images([(rgb_dir / name, image), (depth_dir / name, encoded),
                           (mask_dir / name, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))])
            summary.written += 1
        except (OSError, ValueError, KeyError, TypeError, cv2.error, EOFError) as error:
            summary.failed += 1
            LOG.error("Drive %s, frame %s (%s): %s", drive_id, index, frame_id, error)
    return summary
