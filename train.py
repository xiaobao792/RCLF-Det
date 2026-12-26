import argparse
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

from utils.runtime import setup

setup()

import torch
import ultralytics.utils as yolo_utils
from ultralytics.models.yolo.detect import DetectionTrainer

from models import build_model
from utils.data import DATASETS, dataset_yaml, split_images


SPLIT_SIZES = {"visdrone": (6471, 548), "aitodv2": (11214, 2804), "seadronessee": (8930, 1547)}
AMP_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


def settings(args, yaml_path):
    visdrone = args.dataset == "visdrone"
    options = dict(
        model=str(args.pretrained), data=str(yaml_path), device=args.device,
        project=str(args.output.parent), name=args.output.name, exist_ok=True,
        epochs=150 if visdrone else 250, patience=20, imgsz=640, batch=32, nbs=64,
        workers=4, seed=0, deterministic=True, amp=True, optimizer="auto",
        lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
        warmup_epochs=3.0, warmup_bias_lr=0.1 if visdrone else 0.0,
        max_det=902, iou=0.7, nms=True if visdrone else None,
    )
    if args.smoke:
        options.update(epochs=1, batch=4, nbs=4, imgsz=160, workers=0, plots=False,
                       amp=False, optimizer="MuSGD", momentum=0.9, close_mosaic=0)
    return options


class BoundedAssignment:

    def __init__(self, assigner, limit=244_800_000):
        self.assigner = assigner
        self.limit = limit

    def __call__(self, scores, boxes, anchors, labels, gt_boxes, mask):
        batch, locations = scores.shape[:2]
        per_image = locations * gt_boxes.shape[1]
        if batch * per_image <= self.limit:
            return self.assigner(scores, boxes, anchors, labels, gt_boxes, mask)
        step = max(1, self.limit // per_image)
        parts = []
        for start in range(0, batch, step):
            i = slice(start, start + step)
            parts.append(self.assigner(scores[i], boxes[i], anchors, labels[i], gt_boxes[i], mask[i]))
        self.assigner.bs = batch
        return tuple(torch.cat(values, dim=0) for values in zip(*parts))


class RCLFTrainer(DetectionTrainer):
    def __init__(self, args, yaml_path):
        self.dataset = args.dataset
        self.engineering = args.smoke
        self.best_epoch = None
        super().__init__(overrides=settings(args, yaml_path))
        self.add_callback("on_train_batch_start", self.fixed_batch)

    def setup_model(self):
        self.model = build_model(dataset=self.dataset, pretrained=self.args.model)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if self.dataset == "visdrone" and mode == "val":
            batch_size = 4
        if self.engineering:
            images = sorted(split_images(Path(self.data["path"]), mode).values())[:4]
            if self.dataset == "visdrone" and mode == "val" and len(images) != 4:
                raise ValueError("VisDrone smoke validation needs four images in images/val.")
            dataset_path = self.save_dir / f"smoke_{mode}.txt"
            dataset_path.write_text("".join(f"{p.as_posix()}\n" for p in images), encoding="utf-8")
        return super().get_dataloader(str(dataset_path), batch_size, rank, mode)

    def get_validator(self):
        if self.dataset != "visdrone":
            from utils.metrics import DenseValidator

            return DenseValidator(self.test_loader, save_dir=self.save_dir,
                                  args=deepcopy(self.args), _callbacks=self.callbacks)
        from utils.metrics import HardValidator

        self.loss_names = ()
        return HardValidator(dataloader=self.test_loader, save_dir=self.save_dir, args=deepcopy(self.args),
                             _callbacks=self.callbacks, max_images=4 if self.engineering else None)

    def label_loss_items(self, loss_items=None, prefix="train"):
        if self.dataset == "visdrone" and prefix == "val":
            return [] if loss_items is None else {}
        return super().label_loss_items(loss_items, prefix)

    def _setup_train(self):
        super()._setup_train()
        sizes = len(self.train_loader.dataset), len(self.test_loader.dataset)
        if not self.engineering and sizes != SPLIT_SIZES[self.dataset]:
            raise ValueError(f"Expected train/val sizes {SPLIT_SIZES[self.dataset]}, got {sizes}. "
                             "Use --smoke to test a small subset.")
        if self.args.max_det != 902 or type(self.optimizer).__name__ != "MuSGD":
            raise RuntimeError("Expected max_det=902 and MuSGD. Check the dataset and Ultralytics version.")
        if self.device.type == "cuda" and not self.engineering and not self.amp:
            raise RuntimeError("The CUDA AMP check failed. Full training requires AMP.")
        if self.dataset != "visdrone" and self.device.type == "cuda":
            for model in (self.model, self.ema.ema):
                model.criterion = model.init_criterion()
                model.criterion.assigner = BoundedAssignment(model.criterion.assigner)

    @staticmethod
    def fixed_batch(trainer):
        trainer._oom_retries = 3

    def _handle_nan_recovery(self, epoch):
        if not math.isfinite(self.fitness) or any(not torch.isfinite(v).all() for v in self.tloss.values()):
            raise FloatingPointError(f"Non-finite loss or validation AP at epoch {epoch + 1}")
        return False

    def save_model(self):
        for name, owner in (("model", self.model), ("EMA", self.ema.ema)):
            for key, value in owner.state_dict().items():
                if value.is_floating_point() and not (value.abs() <= 65504).all():
                    raise FloatingPointError(f"Invalid FP16 state in {name}: {key}")
        state = {k: (v.half() if v.is_floating_point() else v).cpu().contiguous()
                 for k, v in self.ema.ema.state_dict().items()}
        torch.save(state, self.last)
        if self.best_fitness == self.fitness:
            torch.save(state, self.best)
            self.best_epoch = self.epoch + 1
        return True

    def final_eval(self):
        model = deepcopy(self.ema.ema).float().eval()
        model.criterion = None
        model.load_state_dict(torch.load(self.best, map_location="cpu", weights_only=True))
        self.validator.args.plots = self.args.plots
        self.metrics = self.validator(model=model)
        report = dict(dataset=self.dataset, smoke=self.engineering, epochs=self.epoch + 1,
                      best_epoch=self.best_epoch, selection_ap=float(self.best_fitness),
                      metrics={k: float(v) for k, v in self.metrics.items()})
        (self.save_dir / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Best checkpoint at epoch {self.best_epoch}: {self.best}")


def main():
    parser = argparse.ArgumentParser(description="Train RCLF-Det-S from COCO initialization on a supported dataset.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Prepared dataset root")
    parser.add_argument("--pretrained", type=Path, required=True, help="Official COCO yolo11s.pt")
    parser.add_argument("--output", type=Path, required=True, help="New or empty run directory")
    parser.add_argument("--device", help="Single CUDA index or cpu. Defaults to 0, or cpu with --smoke")
    parser.add_argument("--smoke", action="store_true", help="One small epoch on up to four images per split")
    args = parser.parse_args()
    args.device = args.device or ("cpu" if args.smoke else "0")
    if args.device != "cpu" and not args.device.isdecimal():
        parser.error("Specify cpu or a single CUDA device index")
    args.data = args.data.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.pretrained = args.pretrained.expanduser().resolve()
    if not args.pretrained.is_file():
        parser.error(f"Missing pretrained weights: {args.pretrained}")
    if not (args.data / "images/train").is_dir() or not (args.data / "labels/train").is_dir():
        parser.error("Training requires images/train and labels/train. Run prepare_data.py first.")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"Choose a new or empty output directory: {args.output}")
    if args.device != "cpu" and not args.smoke:
        probe = args.pretrained.with_name("yolo26n.pt")
        if not probe.is_file() or hashlib.sha256(probe.read_bytes()).hexdigest() != AMP_SHA256:
            parser.error(f"CUDA AMP checks require the official yolo26n.pt at {probe}. See the README.")
        yolo_utils.WEIGHTS_DIR = probe.parent
    torch.set_num_threads(4)
    yaml_path = dataset_yaml(args.dataset, args.data, args.output, require_train=True)
    RCLFTrainer(args, yaml_path).train()


if __name__ == "__main__":
    main()
