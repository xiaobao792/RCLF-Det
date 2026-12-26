import math
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch import nn
from ultralytics.nn.tasks import DetectionModel, parse_model
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.torch_utils import initialize_weights

from utils.initialization import initialize_from_coco

from .apf import PostConcatCell
from .dot_neck import ConcatCellAligned
from .layers import build_alignment
from .napdown import NAPDown, apply_poly_left, apply_support

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DATASETS = ("visdrone", "aitodv2", "seadronessee")


class RCLFDet(DetectionModel):

    def __init__(self, names, checkpoint):
        nn.Module.__init__(self)
        self.yaml = yaml.safe_load((CONFIGS / "rclf_det_s.yaml").read_text(encoding="utf-8"))
        self.yaml["channels"] = 3
        self.names, self.nc = names, len(names)
        self.task, self.inplace = "detect", True
        self.args = SimpleNamespace(**deepcopy(DEFAULT_CFG_DICT))

        graph = deepcopy(self.yaml)
        down, fusion = [], {}
        for index, row in enumerate(graph["backbone"] + graph["head"]):
            if row[2] == "NAPDown":
                down.append(index)
                row[2], row[3] = "Conv", [row[3][0], 3, 2]
            elif row[2] == "APF":
                fusion[index] = row[3]
                row[2], row[3] = "Concat", [1]
        self.model, self.save = parse_model(graph, ch=3, verbose=False)
        for index in down:
            conv = self.model[index].conv
            self._replace(index, NAPDown(conv.in_channels, conv.out_channels))
        for index, (channels, _, _) in fusion.items():
            align = build_alignment(*channels)
            self._replace(index, ConcatCellAligned(align))

        head = self.model[-1]
        self.stride = head.stride = torch.tensor([4.0, 16.0])
        initialize_weights(self)
        head.bias_init()
        apply_support(self)
        apply_poly_left(self)
        for index, (channels, width, spatial) in fusion.items():
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(160000 + index)
                branch = PostConcatCell(sum(channels), width, spatial)
            branch.checkpoint = checkpoint
            self.model[index].poly_refine = branch

        if self.nc != head.nc:
            self._adapt_classifiers(head)
        self.yaml["nc"] = self.nc
        for layer in self.model:
            layer.np = sum(p.numel() for p in layer.parameters())

    def forward(self, x, *args, **kwargs):
        limit = getattr(self, "inference_batch", None)
        if not self.training and limit and isinstance(x, torch.Tensor):
            predict = super().forward
            return torch.cat([predict(chunk, *args, **kwargs)[0] for chunk in x.split(limit)], 0)
        return super().forward(x, *args, **kwargs)

    def _replace(self, index, layer):
        old = self.model[index]
        layer.i, layer.f = old.i, old.f
        layer.type = type(layer).__name__
        self.model[index] = layer

    def _adapt_classifiers(self, head):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(510008)
            for stride, tower in zip(head.stride, head.cv3):
                tower[-1] = nn.Conv2d(tower[-1].in_channels, self.nc, 1)
                nn.init.constant_(tower[-1].bias, math.log(5 / self.nc / (640 / stride) ** 2))
        head.nc, head.no = self.nc, self.nc + 4 * head.reg_max


def build_model(dataset="visdrone", pretrained=None):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Choose from {DATASETS}.")
    config = yaml.safe_load((CONFIGS / f"{dataset}.yaml").read_text(encoding="utf-8"))
    names = config["names"]
    if sorted(names) != list(range(config["nc"])):
        raise ValueError(f"Expected consecutive zero-based class IDs in {dataset}.yaml")

    visdrone = dataset == "visdrone"
    with torch.random.fork_rng(devices=[], enabled=not visdrone):
        torch.random.default_generator.manual_seed(0)
        model = RCLFDet(names, checkpoint=not visdrone)
    if pretrained is not None:
        initialize_from_coco(model, pretrained)
    return model
