# Real Drive Depth Estimation

Train a monocular depth model on paired road images and range maps. For datasets with LiDAR, VizLoc projects calibrated point clouds into the camera image to produce sparse supervision. The trained model predicts a dense depth map from RGB alone. The training code builds on the [Monocular Depth Estimation Toolbox](https://github.com/zhyever/Monocular-Depth-Estimation-Toolbox).

## Generate labels from a local dataset

Install VizLoc in a dedicated preprocessing environment. To try the complete workflow offline, run the example below. It creates a synthetic camera frame and point cloud, then writes matching images under `output/example/{rgb,depth,mask}/sample_drive/`.

```bash
python -m pip install -e ./lidar
python examples/project_drive.py --output-dir output/example
```

For your own sequence, obtain synchronized camera images, point clouds, and calibration from the dataset publisher. Use rectified pinhole images. Apply the dataset's LiDAR-to-camera transform to each cloud and save the resulting XYZ coordinates as a numeric NumPy array of shape `(N, 3)` in metres. In camera coordinates, **X points right, Y down, and Z forward**. The intrinsics must match the image resolution after rectification or resizing. Datasets that already provide paired RGB and depth images can go directly to [training](#train-and-inspect-a-depth-model).

Create a JSON manifest for each drive. Image and point-cloud paths are relative to the manifest. Use a unique drive ID per sequence and a unique frame ID within each drive. The four intrinsic values are `[fx, fy, cx, cy]` in pixels.

```json
{
  "drive_id": "drive_001",
  "frames": [
    {
      "id": "frame_0001",
      "image": "images/0001.png",
      "points": "camera_points/0001.npy",
      "intrinsics": [700.0, 700.0, 640.0, 360.0]
    }
  ]
}
```

```bash
python tools/real_drive/generate_depth_maps.py --manifest recordings/drive_001.json \
  --output-dir data/real_drive --frame-stride 1 --point-radius 1
```

The exporter writes `rgb/drive_001/frame_0001.png`, `depth/drive_001/frame_0001.png`, and `mask/drive_001/frame_0001.png`. Each depth value encodes **3D camera-to-point range** in whole metres, rounded and saturated at 255. Uncovered pixels are zero. The mask marks projected ranges strictly between 0.001 and 256 metres before rounding. The exporter skips frames with mean image brightness above 215 or mean projected range below 1 metre (including uncovered pixels). The command reports written, filtered, and failed frames. [Exporter](lidar/vizloc/real_drive/exporter.py)

## Work with georeferenced images

The geometry toolbox also supports local geotagged images. Use `FileDirectory` to load images with EXIF metadata, `ImageCapture.project_points` to project latitude, longitude, and altitude into pixels, and `triangulate_pts_3d` to estimate a 3D point from matching observations across views. [File provider](lidar/vizloc/providers/image_file_data.py) · [Camera geometry](lidar/vizloc/providers/drive_data.py) · [Triangulation](lidar/vizloc/point_triangulation.py)

## Train and inspect a depth model

1. **Install the training environment.** Follow the [PyTorch, CUDA, and MMCV installation guide](docs/get_started.md), then run `python -m pip install -e .` from the root of this checkout. The included [DepthFormer](configs/depthformer/depthformer_swinl_22k_w7_real_drive.py) and [BinsFormer](configs/binsformer/binsformer_swinl_22k_w7_real_drive.py) configurations already use the Real Drive dataset loader.
2. **Prepare the splits.** Set `data_root` in the selected configuration to the directory containing `train_split.txt` and `test_split.txt`. Each line contains an RGB path and its matching depth-map path separated by whitespace. Absolute paths work. The [dataset loader](depth/datasets/real_drive.py) resolves relative entries from the split file’s directory. The default root is `data/real_drive` relative to the working directory. A split entry for the example manifest would be

   ```text
   rgb/drive_001/frame_0001.png depth/drive_001/frame_0001.png
   ```

3. **Start training.** From the repository root, launch DepthFormer on one GPU. The config specifies a pretrained Swin backbone. Logs and checkpoints go into the chosen work directory.

   ```bash
   bash tools/dist_train.sh configs/depthformer/depthformer_swinl_22k_w7_real_drive.py 1 \
     --work-dir work_dirs/real_drive_depthformer
   ```

4. **Inspect predictions.** Use a split to compare RGB, predicted depth, measured range, and absolute error. Pass `--image-dir` for a directory of unlabelled images. Press `s` to save the comparison and floating-point prediction, or use `--no-show` to save every frame without a display.

   ```bash
   python tools/real_drive/inspect_predictions.py \
     --config configs/depthformer/depthformer_swinl_22k_w7_real_drive.py \
     --checkpoint work_dirs/real_drive_depthformer/latest.pth \
     --split /data/real_drive/test_split.txt --device cuda:0
   ```

See the [training guide](docs/train.md) for distributed runs and the [inference guide](docs/inference.md) for checkpoint evaluation.

## Repository guide

| Location | Contents |
| --- | --- |
| [depth/](depth/) and [configs/](configs/) | OpenMMLab model code, dataset loaders, and experiment configurations. |
| [lidar/vizloc/](lidar/vizloc/) | Installable camera geometry and drive-data library, including the [Real Drive label exporter](lidar/vizloc/real_drive/). |
| [tools/](tools/) | Model training and evaluation commands. The [Real Drive tools](tools/real_drive/) handle label generation, prediction inspection, and TorchScript export. Run a tool with `--help` for its arguments. |
| [examples/](examples/) | Runnable examples of the public Python API. |
| [experiments/](experiments/) | Exploratory scripts, including the older dataset and visualization studies. Some use paths from the original experiments. |

### Verify preprocessing

In the VizLoc environment, install pytest and run the offline checks. These exercise synthetic camera geometry, label generation, and LAS export.

```bash
python -m pip install pytest
python -m pytest -q lidar/tests
```

## License

[Apache License 2.0](LICENSE)
