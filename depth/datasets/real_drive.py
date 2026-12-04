import os.path as osp
from typing import Dict, List
from collections import OrderedDict
import numpy as np
from PIL import Image
from prettytable import PrettyTable

import mmcv
from mmcv.utils import print_log
from torch.utils.data import Dataset

from depth.utils import get_root_logger
from depth.datasets.builder import DATASETS
from depth.datasets.pipelines import Compose
from depth.core import pre_eval_to_metrics, metrics


@DATASETS.register_module()
class RealDriveDataset(Dataset):
    """Read paired RGB and metric depth paths from train_split.txt or test_split.txt.

    Each nonempty line contains an image path followed by its depth-map path.
    Relative paths are resolved against data_root.
    """

    def __init__(
        self,
        data_root: str,
        pipeline: List[Dict],
        test_mode: bool = False,
        depth_scale: int = 1,
        min_depth: float = 1e-3,
        max_depth: float = 254,
    ) -> None:
        split_txt = "test_split.txt" if test_mode else "train_split.txt"
        self.data_root = osp.abspath(osp.expanduser(data_root))
        self.split = osp.join(self.data_root, split_txt)
        self.pipeline = Compose(pipeline)
        self.eval_shape = None
        for proc in pipeline:
            if proc['type'] == 'Resize':
                self.eval_shape = proc['img_scale']
        self.depth_scale = depth_scale
        self.min_depth = min_depth  # for evaluate. (crop gt to certain range)
        self.max_depth = max_depth  # for evaluate.
        self.img_infos = self.load_annotations()

    def __len__(self):
        return len(self.img_infos)

    def load_annotations(self) -> List:
        img_infos = []
        with open(self.split) as f:
            for lineno, line in enumerate(f, 1):
                fields = line.split()
                if not fields:
                    continue
                if len(fields) != 2:
                    raise ValueError(f"{self.split}:{lineno}: expected image and depth paths")
                imf, dpf = fields
                img_infos.append(
                    {
                        "img_info": {"filename": osp.join(self.data_root, osp.expanduser(imf))},
                        "ann_info": {"depth_map": osp.join(self.data_root, osp.expanduser(dpf))},
                    }
                )
        print_log(f"Loaded {len(img_infos)} images", logger=get_root_logger())
        return img_infos

    def pre_pipeline(self, results):
        """Prepare results dict for pipeline."""
        results["depth_fields"] = []
        results["depth_scale"] = self.depth_scale

    def __getitem__(self, idx):
        return self.prepare_example(idx)

    def prepare_example(self, idx):
        results = self.img_infos[idx]
        self.pre_pipeline(results)
        return self.pipeline(results)

    def eval_mask(self, depth_gt):
        depth_gt = np.squeeze(depth_gt)
        valid_mask = np.logical_and(
            depth_gt > self.min_depth, depth_gt < self.max_depth
        )
        valid_mask = np.expand_dims(valid_mask, axis=0)
        return valid_mask

    def pre_eval(self, preds, indices):
        """Collect eval result from each iteration.
        Args:
            preds (list[torch.Tensor] | torch.Tensor): the depth estimation.
            indices (list[int] | int): the prediction related ground truth
                indices.
        Returns:
            list[torch.Tensor]: (area_intersect, area_union, area_prediction,
                area_ground_truth).
        """
        assert self.eval_shape is not None
        # In order to compat with batch inference
        if not isinstance(indices, list):
            indices = [indices]
        if not isinstance(preds, list):
            preds = [preds]

        pre_eval_results = []
        pre_eval_preds = []

        for pred, index in zip(preds, indices):
            depth_map = self.img_infos[index]['ann_info']['depth_map']

            depth_map_gt = np.asarray(
                Image.open(depth_map), dtype=np.float32
            )
            if len(depth_map_gt.shape) > 2:
                depth_map_gt = depth_map_gt[..., 0]
            depth_map_gt = mmcv.imrescale(depth_map_gt, self.eval_shape)
            depth_map_gt = np.expand_dims(depth_map_gt, axis=0)
            valid_mask = self.eval_mask(depth_map_gt)

            eval = metrics(
                depth_map_gt[valid_mask],
                pred[valid_mask],
                min_depth=self.min_depth,
                max_depth=self.max_depth,
            )
            pre_eval_results.append(eval)

            # save prediction results
            pre_eval_preds.append(pred)

        return pre_eval_results, pre_eval_preds

    def evaluate(self, results, logger=None, **kwargs) -> Dict:
        """Evaluate the dataset.
        metric = [
            "a1", "a2", "a3", "abs_rel", "rmse", "log_10", "rmse_log",
            "silog", "sq_rel"
        ]

        Args:
            results list[str]: per image pre_eval
            logger (logging.Logger | None | str): Logger used for printing
                related information during evaluation. Default: None.
        Returns:
            dict[str, float]: Default metrics.
        """
        eval_results = {}
        ret_metrics = pre_eval_to_metrics(results)

        ret_metric_names = []
        ret_metric_values = []
        for ret_metric, ret_metric_value in ret_metrics.items():
            ret_metric_names.append(ret_metric)
            ret_metric_values.append(ret_metric_value)

        num_table = len(ret_metrics) // 9
        for i in range(num_table):
            names = ret_metric_names[i*9: i*9 + 9]
            values = ret_metric_values[i*9: i*9 + 9]

            # summary table
            ret_metrics_summary = OrderedDict({
                ret_metric: np.round(np.nanmean(ret_metric_value), 4)
                for ret_metric, ret_metric_value in zip(names, values)
            })

            # for logger
            summary_table_data = PrettyTable()
            for key, val in ret_metrics_summary.items():
                summary_table_data.add_column(key, [val])

            print_log('Summary:', logger)
            print_log('\n' + summary_table_data.get_string(), logger=logger)

        # each metric dict
        for key, value in ret_metrics.items():
            eval_results[key] = value

        return eval_results
