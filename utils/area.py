import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def original_boxes(rows, original_hw, input_hw, clip=False):
    h, w = original_hw
    ih, iw = input_hw
    ratio = 640 / max(h, w)
    rw, rh = min(math.ceil(w * ratio), 640), min(math.ceil(h * ratio), 640)
    scale = min(ih / rh, iw / rw, 1.0)
    px = round((iw - round(rw * scale)) / 2 - 0.1)
    py = round((ih - round(rh * scale)) / 2 - 0.1)
    gain = np.array([rw / w * scale, rh / h * scale] * 2)
    boxes = (rows[:, :4].astype(np.float64) - [px, py, px, py]) / gain
    if clip:
        boxes[:, ::2] = boxes[:, ::2].clip(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, h)
    boxes[:, 2:] -= boxes[:, :2]
    return boxes


def load_annotations(dataset, folder):
    truth, image_ids = defaultdict(list), {}
    if dataset == "visdrone":
        for path in sorted((folder / "val").glob("*.txt")):
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if not line.strip():
                    continue
                fields = line.split(",")
                label = int(fields[5]) - 1
                if float(fields[4]) and 0 <= label < 10:
                    truth[path.stem].append((label, list(map(float, fields[:4]))))
    else:
        marine = dataset == "seadronessee"
        path = folder / ("instances_val.json" if marine else "aitod_val_v2.json")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        names = {item["id"]: Path(item["file_name"]).stem for item in data["images"]}
        image_ids = {stem: image_id for image_id, stem in names.items()}
        for item in data["annotations"]:
            bbox = item["bbox"]
            label = item["category_id"] - int(marine)
            if marine and (label < 0 or item.get("ignore") or item.get("iscrowd")):
                continue
            if min(bbox[2:]) > 0:
                truth[names[item["image_id"]]].append((label, bbox))
    if not truth:
        raise ValueError(f"Missing validation annotations in {folder}")
    return truth, image_ids


class AreaMetrics:
    def __init__(self, dataset, folder, names):
        self.max_dets = 902 if dataset == "visdrone" else 100
        self.dataset = dataset
        self.truth, self.image_ids = load_annotations(dataset, folder)
        self.images = []
        self.categories = [{"id": label, "name": name} for label, name in names.items()]
        self.gt = []
        self.predictions = defaultdict(list)

    def add(self, preds, batch):
        for i, pred in enumerate(preds):
            stem = Path(batch["im_file"][i]).stem
            image_id = self.image_ids[stem] if self.image_ids else len(self.images) + 1
            self.images.append(dict(id=image_id))
            for label, bbox in self.truth[stem]:
                self.gt.append(dict(id=len(self.gt) + 1, image_id=image_id, category_id=label,
                                    bbox=bbox, area=bbox[2] * bbox[3], iscrowd=0))
            rows = torch.cat((pred["bboxes"], pred["conf"][:, None], pred["cls"][:, None]), 1)
            rows = rows.detach().float().cpu().numpy()
            shape = batch["img"].shape[-2:]
            original = batch["ori_shape"][i]
            if self.dataset == "seadronessee":
                from ultralytics.utils import ops

                scaled = ops.scale_boxes(shape, pred["bboxes"].float().clone(), original,
                                         ratio_pad=batch["ratio_pad"][i])
                boxes = ops.xyxy2ltwh(scaled).cpu().numpy().astype(np.float64)
            else:
                boxes = original_boxes(rows, original, shape, clip=self.dataset == "aitodv2")
            for label in np.unique(rows[:, 5]):
                indices = np.flatnonzero(rows[:, 5] == label)
                order = np.argsort(-rows[indices, 4], kind="stable")[:self.max_dets]
                keep = indices[order]
                self.predictions[int(label)].append((image_id, boxes[keep], rows[keep, 4]))

    def results(self, expected):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        if (len(self.images), len(self.gt)) != expected:
            raise ValueError("Original annotations disagree with the validation split")
        gt = COCO()
        gt.dataset = dict(images=self.images, categories=self.categories, annotations=self.gt)
        gt.createIndex()
        by_category = []
        for category in self.categories:
            label = category["id"]
            print(f"COCO area AP for {category['name']}", flush=True)
            detections = []
            for image_id, boxes, scores in self.predictions.pop(label, []):
                for box, score in zip(boxes, scores):
                    detections.append(dict(id=len(detections) + 1, image_id=image_id,
                                           category_id=label, bbox=box.tolist(), score=float(score),
                                           area=float(box[2] * box[3]), iscrowd=0))
            dt = COCO()
            dt.dataset = dict(images=self.images, categories=[category], annotations=detections)
            dt.createIndex()
            evaluator = COCOeval(gt, dt, "bbox")
            evaluator.params.catIds = [label]
            evaluator.params.maxDets = [1, 10, self.max_dets]
            evaluator.evaluate()
            evaluator.accumulate()
            by_category.append(evaluator.eval["precision"][:, :, 0, 1:, -1].copy())
            del evaluator, dt, detections
        values = np.stack(by_category)
        result = {"area_max_dets": self.max_dets}
        for i, key in enumerate(("AP_s", "AP_m", "AP_l")):
            valid = values[..., i]
            valid = valid[valid > -1]
            result[key] = float(valid.mean() * 100) if valid.size else None
        return result
