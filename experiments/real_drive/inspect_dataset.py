import argparse
from typing import Any
import cv2
import numpy as np

from depth.datasets.real_drive import RealDriveDataset


def array_info(name: str, en: Any) -> None:
    print(name, ": ", en.shape, en.dtype, en.max(), en.min())


def main() -> None:

    parser = argparse.ArgumentParser(description="Inspect paired RGB and depth images")
    parser.add_argument("data_root", help="directory containing train_split.txt")
    args = parser.parse_args()

    img_norm_cfg = dict(
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True
    )

    tail_pipeline = [
        dict(type='Normalize', **img_norm_cfg),
        dict(type='DefaultFormatBundle'),
        dict(
            type='Collect',
            keys=['img', 'depth_gt'],
            meta_keys=(
                'filename',
                'ori_filename',
                'ori_shape',
                'img_shape',
                'pad_shape',
                'scale_factor',
                'flip',
                'flip_direction',
                'img_norm_cfg',
                # 'cam_intrinsic',
            )
        ),
    ]

    train_pipeline = [
        dict(type='LoadImageFromFile'),
        dict(type='DepthLoadAnnotations'),
        dict(type='RandomFlip', prob=0.5),
        dict(type='Resize', img_scale=(960, 960), keep_ratio=False),
        dict(
            type='ColorAug',
            prob=0.5,
            gamma_range=[0.9, 1.1],
            brightness_range=[0.9, 1.1],
            color_range=[0.9, 1.1]
        ),
    ]

    test_pipeline = [
        dict(type='LoadImageFromFile'),
        dict(type='Resize', img_scale=(960, 960), keep_ratio=False),
    ]

    study_model_input = False
    test_mode = False

    pipeline = test_pipeline if test_mode else train_pipeline
    if study_model_input:
        pipeline.extend(tail_pipeline)
    trainset = RealDriveDataset(
        data_root=args.data_root,
        pipeline=pipeline,
        test_mode=test_mode,
    )

    if study_model_input:
        emp = trainset[0]
        print(emp["img_metas"]._data)
        array_info("img", emp["img"]._data)
        array_info("depth", emp["depth_gt"]._data)
    else:
        for emp in trainset:
            for k, v in emp.items():
                if isinstance(v, (str, tuple)):
                    print(k, v)
            array_info("input", emp['img'])
            cv2.imshow("image", emp['img'].astype(np.uint8))
            if not test_mode:
                array_info("depth", emp['depth_gt'])
                cv2.imshow("depth", emp['depth_gt'].astype(np.uint8))
            key = cv2.waitKey()
            if key == 27:
                break


if __name__ == "__main__":
    main()
