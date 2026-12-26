import argparse
import json
from pathlib import Path

from utils.runtime import load_model, setup

setup()

import cv2
import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes

from utils.data import DATASETS
from utils.postprocess import extract_candidates, postprocess_hard_candidates


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Run RCLF-Det-S on a single image and save detections in original pixel coordinates.")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="EMA state dict from train.py")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu or a single CUDA index")
    parser.add_argument("--conf", type=float, default=0.25, help="Display confidence threshold")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if args.device != "cpu" and not args.device.isdigit():
        parser.error("--device must be cpu or a CUDA device index")
    device = torch.device("cpu" if args.device == "cpu" else "cuda:" + args.device)
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if source in (output / "prediction.jpg", output / "prediction.json"):
        parser.error("Choose a different output directory to preserve the source image")
    image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Could not decode {source}")
    model = load_model(args.dataset, args.weights).to(device)
    if device.type == "cuda":
        model.half()
    canvas = LetterBox(new_shape=(640, 640), auto=False)(image=image)
    rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb)[None].to(device, dtype=next(model.parameters()).dtype) / 255
    decoded = model(tensor)[0][0]
    candidates, shifted, _ = extract_candidates(decoded, nc=model.nc, conf=args.conf)
    detections = postprocess_hard_candidates(candidates, shifted, conf=args.conf)
    scale_boxes(canvas.shape[:2], detections[:, :4], image.shape[:2])
    results = []
    for x1, y1, x2, y2, score, label in detections.tolist():
        name = model.names[int(label)]
        results.append(dict(class_id=int(label), label=name, confidence=score, xyxy=[x1, y1, x2, y2]))
        x, y = round(x1), round(y1)
        cv2.rectangle(image, (x, y), (round(x2), round(y2)), (80, 220, 255), 2)
        cv2.putText(image, f"{name} {score:.2f}", (x, max(14, y - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 220, 255), 1, cv2.LINE_AA)
    output.mkdir(exist_ok=True, parents=True)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Failed to encode the annotated image")
    encoded.tofile(output / "prediction.jpg")
    text = json.dumps(results, indent=2, allow_nan=False)
    (output / "prediction.json").write_text(text + "\n", encoding="utf-8")
    print(f"Saved {len(results)} detections in {output}")


if __name__ == "__main__":
    main()
