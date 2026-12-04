"""Batch label export from local calibrated drive manifests."""
import argparse
from pathlib import Path

from .exporter import ExportSummary, export_drive


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate aligned RGB, depth, and mask PNGs.")
    parser.add_argument("--manifest", required=True, type=Path, nargs="+", action="extend",
                        help="One or more calibrated drive JSON files")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--frame-stride", type=int, default=5, help="Sample every Nth frame (default 5)")
    parser.add_argument("--point-radius", type=int, default=1, help="Projection radius in pixels (default 1)")
    args = parser.parse_args(argv)
    if args.frame_stride < 1 or args.point_radius < 0:
        parser.error("frame stride must be positive and point radius must be nonnegative")
    totals = ExportSummary()
    for path in args.manifest:
        stats = export_drive(path, args.output_dir, args.frame_stride, args.point_radius)
        totals.written += stats.written
        totals.filtered += stats.filtered
        totals.failed += stats.failed
        totals.drive_failures += stats.drive_failures
    print(f"written={totals.written} filtered={totals.filtered} failed={totals.failed} "
          f"drive_failures={totals.drive_failures}")
    return int(bool(totals.failed or totals.drive_failures))


if __name__ == "__main__":
    raise SystemExit(main())
