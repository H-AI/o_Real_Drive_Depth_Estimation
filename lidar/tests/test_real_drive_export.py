import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vizloc.real_drive import export_drive
from vizloc.real_drive.cli import main


def make_manifest(root, ids=("ok",)):
    assert cv2.imwrite(str(root / "scene.png"), np.full((3, 5, 3), [10, 20, 30], np.uint8))
    # Two returns share the centre pixel. The third projects one right and down.
    points = [[0, 0, 260], [0, 0, 12], [3, 3, 6], [-130, 0, 260],
              [0, 0, -1], [99, 0, 1], [np.nan, 0, 1]]
    np.save(root / "scan.npy", points)
    frames = [dict(id=name, image="scene.png", points="scan.npy", intrinsics=[2, 2, 2, 1])
              for name in ids]
    path = root / "drive.json"
    path.write_text(json.dumps(dict(drive_id="drive", frames=frames)))
    return path


def test_projects_calibrated_camera_points_to_aligned_outputs(tmp_path):
    manifest = make_manifest(tmp_path)
    out = tmp_path / "out"
    stats = export_drive(manifest, out, point_radius=0)
    assert (stats.written, stats.filtered, stats.failed, stats.drive_failures) == (1, 0, 0, 0)
    def read(folder):
        return cv2.imread(str(out / folder / "drive/ok.png"), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(read("depth"), [[0]*5, [0, 255, 12, 0, 0], [0, 0, 0, 7, 0]])
    np.testing.assert_array_equal(read("mask")[:, :, 0], [[0]*5, [0, 0, 255, 0, 0], [0, 0, 0, 255, 0]])
    assert read("rgb")[1, 2].tolist() == [10, 20, 30]


def test_stride_quality_filters_and_partial_failures(tmp_path, caplog):
    path = make_manifest(tmp_path, ["empty", "skip", "bright", "skip2", "broken", "skip3", "ok"])
    data = json.loads(path.read_text())
    np.save(tmp_path / "empty.npy", np.empty((0, 3)))
    assert cv2.imwrite(str(tmp_path / "bright.png"), np.full((3, 5, 3), 255, np.uint8))
    data["frames"][0]["points"] = "empty.npy"
    data["frames"][2]["image"] = "bright.png"
    data["frames"][4]["points"] = "missing.npy"
    path.write_text(json.dumps(data))
    stats = export_drive(path, tmp_path / "out", frame_stride=2)
    assert (stats.written, stats.filtered, stats.failed, stats.drive_failures) == (1, 2, 1, 0)
    assert "broken" in caplog.text
    assert len(list((tmp_path / "out").rglob("*.png"))) == 3
    depth = cv2.imread(str(tmp_path / "out/depth/drive/ok.png"), cv2.IMREAD_UNCHANGED)
    assert depth[0, 2] == 12


def test_batch_continues_after_bad_manifest(tmp_path, capsys):
    path = make_manifest(tmp_path)
    assert main(["--manifest", str(tmp_path / "missing.json"), str(path),
                 "--output-dir", str(tmp_path / "out")]) == 1
    assert "written=1 filtered=0 failed=0 drive_failures=1" in capsys.readouterr().out


def test_failed_encoding_leaves_no_partial_capture(tmp_path, monkeypatch):
    path = make_manifest(tmp_path)
    write = cv2.imwrite
    monkeypatch.setattr(cv2, "imwrite", lambda p, a: False if "mask" in Path(p).parts else write(p, a))
    out = tmp_path / "out"
    assert export_drive(path, out).failed == 1
    assert not list(out.rglob("*.png"))


@pytest.mark.parametrize("field,value", [("id", "../escape"), ("intrinsics", [0, 1, 2, 3]),
                                         ("points", "bad.npy")])
def test_invalid_frame_is_reported(tmp_path, field, value):
    path = make_manifest(tmp_path)
    data = json.loads(path.read_text())
    np.save(tmp_path / "bad.npy", np.ones((2, 4)))
    data["frames"][0][field] = value
    path.write_text(json.dumps(data))
    assert export_drive(path, tmp_path / "out").failed == 1
