import argparse
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

from PIL import Image

from utils.data import DATASETS, dataset_config, split_images


def visdrone_labels(images, source, split):
    folder = source / split
    stems = {p.stem for p in folder.glob("*.txt")}
    if stems != images.keys():
        raise ValueError(f"Image and annotation sets differ in {folder}: {min(stems ^ images.keys())}")
    for stem, image in images.items():
        with Image.open(image) as im:
            dx, dy = 1 / im.width, 1 / im.height
        rows = []
        for record in (folder / f"{stem}.txt").read_text(encoding="utf-8-sig").splitlines():
            if not record.strip():
                continue
            x, y, w, h, score, category = map(int, record.split(",")[:6])
            if not score:
                continue
            if not 1 <= category <= 10:
                raise ValueError(f"Invalid VisDrone category {category} for {stem}")
            rows.append(f"{category - 1} {(x + w / 2) * dx:.6f} {(y + h / 2) * dy:.6f} "
                        f"{w * dx:.6f} {h * dy:.6f}\n")
        yield stem, "".join(rows)


def coco_rows(annotations, width, height, marine):
    seen = set()
    for obj in annotations:
        category = obj["category_id"]
        if marine and (category == 0 or obj.get("ignore") or obj.get("iscrowd")):
            continue
        if not (1 <= category <= 5 if marine else 0 <= category <= 7):
            raise ValueError(f"Unexpected category {category} in annotation {obj['id']}")
        x, y, w, h = map(float, obj["bbox"])
        if not all(map(math.isfinite, (x, y, w, h))):
            raise ValueError(f"Nonfinite box in annotation {obj['id']}")
        if w <= 0 or h <= 0:
            continue
        coords = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
        if not all(0 <= v <= 1 for v in coords):
            if not marine:
                raise ValueError(f"Out-of-range AI-TODv2 box in annotation {obj['id']}")
            left, right = max(0, x), min(width, x + w)
            top, bottom = max(0, y), min(height, y + h)
            if right <= left or bottom <= top:
                continue
            coords = ((left + right) / (2 * width), (top + bottom) / (2 * height),
                      (right - left) / width, (bottom - top) / height)
        label = category - 1 if marine else category
        values = [f"{v or 0.0:.10f}" for v in coords]
        key = struct.pack("<5f", label, *map(float, values))
        if key not in seen:
            seen.add(key)
            yield f"{label} {' '.join(values)}\n"


def coco_labels(images, source, split, dataset):
    marine = dataset == "seadronessee"
    path = source / (f"instances_{split}.json" if marine else f"aitod_{split}_v2.json")
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    names = {c["id"] - int(marine): c["name"] for c in raw["categories"] if not marine or c["id"]}
    if names != dataset_config(dataset)["names"]:
        raise ValueError(f"Category IDs or names in {path} do not match {dataset}")
    records = {image["id"]: image for image in raw["images"]}
    filenames = {Path(image["file_name"]).name for image in records.values()}
    if len(filenames) != len(raw["images"]) or filenames != {p.name for p in images.values()}:
        raise ValueError(f"Image set does not match {path}. Check the split and file names.")
    grouped = defaultdict(list)
    for obj in raw["annotations"]:
        if obj["image_id"] not in records:
            raise ValueError(f"Unknown image in annotation {obj['id']} of {path}")
        grouped[obj["image_id"]].append(obj)
    for image_id, image in records.items():
        stem = Path(image["file_name"]).stem
        with Image.open(images[stem]) as im:
            if im.size != (image["width"], image["height"]):
                raise ValueError(f"Image dimensions differ from {path}: {images[stem]}")
        yield stem, "".join(coco_rows(grouped[image_id], image["width"], image["height"], marine))


def prepare_split(dataset, root, source, split, check):
    images = split_images(root, split)
    labels = root / "labels" / split
    extra = {p.stem for p in labels.glob("*.txt")} - images.keys()
    if extra:
        raise ValueError(f"Label without a matching image: {labels / (min(extra) + '.txt')}")
    if not check:
        labels.mkdir(parents=True, exist_ok=True)
    pairs = (visdrone_labels(images, source, split) if dataset == "visdrone"
             else coco_labels(images, source, split, dataset))
    boxes = empty = written = 0
    for stem, expected in pairs:
        target = labels / f"{stem}.txt"
        if check or target.exists():
            if target.read_text(encoding="ascii") != expected:
                raise ValueError(f"Label mismatch: {target}. Existing files are never overwritten.")
        else:
            with target.open("x", encoding="ascii", newline="\n") as out:
                out.write(expected)
            written += 1
        boxes += expected.count("\n")
        empty += not expected
    print(f"{dataset} {split}: {len(images)} images, {boxes} boxes, {empty} empty, "
          f"{written} labels created, {len(images) - written} verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Convert the official train/val annotations to the labels used for RCLF-Det-S.")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data", required=True, type=Path, help="Root containing images/train and images/val")
    parser.add_argument("--annotations", type=Path, help="Raw annotation directory (default: DATA/annotations)")
    parser.add_argument("--split", default="both", choices=("train", "val", "both"))
    parser.add_argument("--check", action="store_true", help="Compare every label with the source without writing")
    args = parser.parse_args()
    root = args.data.expanduser().resolve()
    source = args.annotations.expanduser().resolve() if args.annotations else root / "annotations"
    for split in (("train", "val") if args.split == "both" else (args.split,)):
        prepare_split(args.dataset, root, source, split, args.check)


if __name__ == "__main__":
    main()
