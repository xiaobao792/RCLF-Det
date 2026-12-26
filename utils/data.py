import os
from pathlib import Path

import yaml


DATASETS = ("visdrone", "aitodv2", "seadronessee")
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def dataset_config(dataset):
    if dataset not in DATASETS:
        raise ValueError(f"Choose a dataset from {DATASETS}, got {dataset!r}")
    return yaml.safe_load((CONFIGS / f"{dataset}.yaml").read_text(encoding="utf-8"))


def split_images(root, split):
    folder = root / "images" / split
    images = {}
    with os.scandir(folder) as files:
        for entry in files:
            if entry.name.lower().endswith((".jpg", ".jpeg", ".png")) and entry.is_file():
                image = Path(entry.path)
                if image.stem in images:
                    raise ValueError(f"Duplicate image stem in {folder}: {image.stem}")
                images[image.stem] = image
    if not images:
        raise FileNotFoundError(f"No JPG or PNG images in {folder}")
    return images


def dataset_yaml(dataset, data_root, output_dir, *, require_train=False):
    config = dataset_config(dataset)
    root = Path(data_root).expanduser().resolve()
    config["path"] = root.as_posix()
    splits = ("val", "train") if require_train else ("val",)
    for split in splits:
        images = split_images(root, split)
        labels = root / "labels" / split
        if not labels.is_dir():
            raise FileNotFoundError(f"Missing {labels}. Run prepare_data.py first.")
        with os.scandir(labels) as files:
            missing = images.keys() - {e.name[:-4] for e in files if e.name.endswith(".txt") and e.is_file()}
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} label files in {labels}, including {min(missing)}.txt. "
                "Run prepare_data.py first."
            )
    if dataset == "visdrone" and (root / "images/test").is_dir():
        config["test"] = "images/test"
    output = Path(output_dir).expanduser().resolve() / f"{dataset}.yaml"
    if output.parent == CONFIGS:
        raise ValueError("Choose a run directory outside the source configs folder")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return output
