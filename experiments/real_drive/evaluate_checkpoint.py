import argparse

from mmcv.utils import Config
from mmcv.runner import load_checkpoint
from mmcv.parallel import MMDataParallel

from depth.models import build_depther
from depth.datasets import build_dataloader, build_dataset
from depth.apis import single_gpu_test


def main() -> None:

    parser = argparse.ArgumentParser(description="Evaluate a depth checkpoint on its test split")
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)

    model = build_depther(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=[0])

    dataset = build_dataset(cfg.data.val, dict(test_mode=True))
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=False,
        shuffle=False
    )

    results = single_gpu_test(
        model,
        data_loader,
        pre_eval=True,  # Set to True to use RealDriveDataset.pre_eval()
    )

    eval_res = dataset.evaluate(results, logger=None)
    print(eval_res)


if __name__ == "__main__":
    main()
