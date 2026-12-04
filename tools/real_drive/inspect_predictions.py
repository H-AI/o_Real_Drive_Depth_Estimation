"""Inspect depth predictions for a Real Drive split or directory of RGB frames."""
import argparse
from pathlib import Path

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def samples(args):
    if args.split:
        root = args.path_root or args.split.parent
        with args.split.open() as split:
            for lineno, line in enumerate(split, 1):
                if not line.strip():
                    continue
                fields = line.split()
                if len(fields) != 2:
                    raise ValueError(f'{args.split}:{lineno}: expected image and depth paths')
                yield tuple(root / Path(field).expanduser() for field in fields)
    else:
        for image in sorted(args.image_dir.iterdir()):
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                yield image, None


def color_depth(depth, maximum, valid):
    import cv2
    import numpy as np

    indices = np.zeros(depth.shape, dtype=np.uint8)
    indices[valid] = np.round(255 * np.clip(depth[valid] / maximum, 0, 1))
    colors = cv2.applyColorMap(255 - indices, cv2.COLORMAP_MAGMA)
    colors[~valid] = 0
    return colors


def panel(image, title):
    import cv2

    image = cv2.copyMakeBorder(image, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(image, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return image


def comparison(image, prediction, gt_path, test_cfg, maximum):
    import cv2
    import numpy as np
    from PIL import Image

    size = prediction.shape[::-1]
    rgb = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    valid_pred = np.isfinite(prediction)
    legend = f'0-{maximum:g} m'
    top = np.hstack((panel(rgb, 'RGB'),
                     panel(color_depth(prediction, maximum, valid_pred), f'Prediction ({legend})')))
    if gt_path is None:
        return top
    with Image.open(gt_path) as source:
        gt = np.asarray(source, dtype=np.float32)
    if gt.ndim == 3:
        gt = gt[..., 0]
    gt = cv2.resize(gt, size, interpolation=cv2.INTER_NEAREST) / test_cfg.get('depth_scale', 1)
    valid = (np.isfinite(gt) & (gt > test_cfg.get('min_depth', 1e-3))
             & (gt < test_cfg.get('max_depth', 254)))
    error = np.abs(prediction - gt)
    bottom = np.hstack((panel(color_depth(gt, maximum, valid), f'LiDAR ({legend})'),
                        panel(color_depth(error, maximum, valid & valid_pred), f'Absolute error ({legend})')))
    return np.vstack((top, bottom))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--split', type=Path, help='two-column RGB/depth split')
    source.add_argument('--image-dir', type=Path, help='directory of RGB images')
    parser.add_argument('--path-root', type=Path,
                        help='base for relative paths in split entries (default: split file directory)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output-dir', type=Path, default=Path('predictions'))
    parser.add_argument('--no-show', action='store_true',
                        help='save every frame without opening a window')
    parser.add_argument('--delay', type=int, default=0, metavar='MS',
                        help='advance after MS milliseconds (default: wait for a key)')
    args = parser.parse_args()
    if args.delay < 0:
        parser.error('--delay must be nonnegative')

    import cv2
    import numpy as np
    from depth.apis import inference_depther, init_depther

    model = init_depther(args.config, args.checkpoint, args.device)
    if not args.no_show:
        print('Press s to save, Space to toggle playback, q or Esc to quit, or another key to advance.')
    wait_ms = args.delay
    count = 0
    for count, (path, gt_path) in enumerate(samples(args), 1):
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f'Cannot read {path}')
        prediction = inference_depther(model, image)[0][0]
        frame = comparison(image, prediction, gt_path, model.cfg.data.test,
                           model.decode_head.max_depth)
        if not args.no_show:
            cv2.imshow('Real Drive depth', frame)
            key = cv2.waitKey(wait_ms) & 0xff
            if key == ord(' '):
                wait_ms = 0 if wait_ms else (args.delay or 30)
            if key in (ord('q'), 27):
                break
            if key != ord('s'):
                continue
        args.output_dir.mkdir(parents=True, exist_ok=True)
        stem = f'{count - 1:06d}_{path.stem}'
        output = args.output_dir / f'{stem}.png'
        if not cv2.imwrite(str(output), frame):
            raise OSError(f'Cannot write {output}')
        np.save(args.output_dir / f'{stem}.npy', prediction)
        print(output)
    if count == 0:
        parser.error('no images in the selected input')
    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
