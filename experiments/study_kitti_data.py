import cv2
import numpy as np
from mmcv.utils import Config
from depth.datasets import build_dataset


def study_train(cfg: Config, show_emp: bool = False) -> None:
    if show_emp:
        use_pipeline = [
            dict(type='LoadImageFromFile'),
            dict(type='DepthLoadAnnotations'),
            dict(type='LoadKITTICamIntrinsic'),
            dict(type='KBCrop', depth=True),
            dict(type='RandomRotate', prob=0.5, degree=2.5),
            dict(type='RandomFlip', prob=0.5),
            dict(type='RandomCrop', crop_size=(352, 704)),
            dict(
                type='ColorAug',
                prob=0.5,
                gamma_range=[0.9, 1.1],
                brightness_range=[0.9, 1.1],
                color_range=[0.9, 1.1]
            ),
            dict(
                type='Collect',
                keys=['img', 'depth_gt'],
                meta_keys=(
                    'filename', 'ori_filename', 'ori_shape',
                    'img_shape', 'pad_shape', 'scale_factor',
                    'flip', 'flip_direction', 'img_norm_cfg',
                    'cam_intrinsic'
                )
            ),
        ]
        cfg.data.train.pipeline = use_pipeline

    dataset = build_dataset(cfg.data.train, dict(test_mode=False))
    print(cfg.data.val)
    print(len(dataset))

    if show_emp:
        """After removing
        img_metas <class 'list'>
        img <class 'list'>
        """
        for emp in dataset:
            print(emp['img_metas'])
            print(emp['img'].shape, emp['img'].dtype)
            print(emp['depth_gt'].shape, emp['depth_gt'].dtype)
            cv2.imshow("img", emp['img'])
            cv2.imshow("depth", emp['depth_gt'].astype(np.uint8))
            key = cv2.waitKey()
            if key == 27:
                break
    else:
        """Fully loaded example containing the following fields:
        img_metas:
        img: torch.Size([3, 352, 704]) float32 tensor(2.6400) tensor(-2.1179)
        depth_gt: torch.Size([1, 352, 704]) float32 tensor(79.7773) tensor(0.)
        """
        emp = dataset[0]
        print(emp['img_metas']._data)
        imt = emp['img']._data
        print(imt.shape, imt.dtype, imt.max(), imt.min())
        deptht = emp['depth_gt']._data
        print(deptht.shape, deptht.dtype, deptht.max(), deptht.min())


def study_test(cfg: Config) -> None:
    # dataset = build_dataset(cfg.data.train, dict(test_mode=False))
    dataset = build_dataset(cfg.data.val, dict(test_mode=True))
    print(cfg.data.val)
    print(len(dataset))

    """Info:
    Each element in img_meta list is a DataContainer
    Each element in img is a Tensor
    """
    emp = dataset[0]
    for meta, im in zip(emp['img_metas'], emp['img']):
        print(meta._data)
        print(im.shape, im.dtype, im.max(), im.min())


def main() -> None:

    cfg = Config.fromfile(
        "configs/depthformer/depthformer_swinl_22k_w7_kitti.py"
    )

    # study_train(cfg, show_emp=True)
    study_test(cfg)


if __name__ == "__main__":
    main()
