# VizLoc

VizLoc works with local camera images, calibration, and LiDAR measurements. Install it from the repository root with `python -m pip install -e ./lidar`.

Use `vizloc.real_drive.export_drive` to project camera-frame point clouds into images and write aligned RGB, range, and validity-mask files. The [manifest format](../README.md#generate-labels-from-a-local-dataset) describes how to supply each frame's files and intrinsics. The [runnable example](../examples/project_drive.py) builds a calibrated scene on disk and projects it offline.

For georeferenced observations, `vizloc.providers.image_file_data.FileDirectory` reads local geotagged images, and `vizloc.geometry` converts between geographic and local east-north-up coordinates.
