import argparse
import json
from pathlib import Path

from utils.runtime import load_model, setup

setup()

from utils.data import DATASETS, dataset_yaml, split_images
from utils.metrics import DenseValidator, HardValidator


class NativeValidator(DenseValidator):
    def __init__(self, *args, smoke=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.smoke = smoke

    def get_dataloader(self, dataset_path, batch_size):
        if self.smoke:
            files = sorted(split_images(Path(self.data["path"]), "val").values())[:4]
            dataset_path = self.save_dir / "smoke_val.txt"
            dataset_path.write_text("".join(f"{p.as_posix()}\n" for p in files), encoding="utf-8")
        return super().get_dataloader(str(dataset_path), batch_size)


def main():
    parser = argparse.ArgumentParser(description="Evaluate an RCLF-Det-S state dictionary on a validation split.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", type=Path, required=True, help="External dataset root")
    parser.add_argument("--weights", type=Path, required=True, help="State dict produced by train.py")
    parser.add_argument("--device", default="cpu", help="cpu or CUDA device index")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Evaluate at most four images")
    parser.add_argument("--forward-batch", type=int, help="Optional native validation microbatch")
    parser.add_argument("--area", action="store_true", help="Compute COCO small/medium/large AP")
    parser.add_argument("--annotations", type=Path, help="Original annotations for --area")
    args = parser.parse_args()
    if args.area and args.smoke:
        parser.error("--area requires a full validation split")
    if args.annotations and not args.area:
        parser.error("Use --annotations with --area")
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("--device must be cpu or a CUDA device index")
    if args.forward_batch is not None and (args.dataset == "visdrone" or args.forward_batch < 1):
        parser.error("--forward-batch must be positive and is only for AI-TODv2 and SeaDronesSee")
    if args.area and args.dataset != "visdrone" and args.forward_batch is None:
        args.forward_batch = 8
    output = args.output.expanduser().resolve()
    data = dataset_yaml(args.dataset, args.data, output)
    model = load_model(args.dataset, args.weights)
    options = dict(data=str(data), model=str(args.weights), task="detect", mode="val",
                   imgsz=640, batch=64, rect=True, device=args.device, workers=0,
                   plots=False, conf=0.001, iou=0.7, max_det=902, save_json=False,
                   quantize=None if args.device == "cpu" else 16)
    if args.dataset == "visdrone":
        validator = HardValidator(args=options, save_dir=output, max_images=4 if args.smoke else None)
    else:
        validator = NativeValidator(args=options, save_dir=output, smoke=args.smoke)
        if args.forward_batch:
            model.inference_batch = args.forward_batch
    if args.area:
        from utils.area import AreaMetrics

        folder = (args.annotations or args.data / "annotations").expanduser().resolve()
        validator.area = AreaMetrics(args.dataset, folder, model.names)
    validator(model=model)
    count = (validator.seen, int(validator.metrics.nt_per_class.sum()))
    expected = {"visdrone": (548, 38759), "aitodv2": (2804, 75082), "seadronessee": (1547, 9630)}
    if not args.smoke and count != expected[args.dataset]:
        raise ValueError(f"Expected {expected[args.dataset]} images and objects, got {count}")
    box = validator.metrics.box
    result = dict(dataset=args.dataset, images=count[0], objects=count[1],
                  smoke=args.smoke, device=args.device, forward_batch=args.forward_batch,
                  AP=float(box.map * 100), AP50=float(box.map50 * 100),
                  AP75=float(box.all_ap[:, 5].mean() * 100))
    result.update(precision=float(box.mp * 100), recall=float(box.mr * 100),
                  F1=float(box.f1.mean() * 100), parameters=sum(p.numel() for p in model.parameters()))
    if args.area:
        result.update(validator.area.results(count))
    report = json.dumps(result, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
