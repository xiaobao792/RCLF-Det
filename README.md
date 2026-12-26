# RCLF-Det

RCLF-Det-S is a two-scale detector for aerial images. DOT-Neck routes features to the P2 and P4 detection levels. NAPDown replaces three backbone downsampling stages, and APF refines the two aligned feature groups.

This repository provides the full RCLF-Det-S model, data preparation, training, validation and single-image inference. All datasets and weights stay outside the repository. Train a model for each dataset before running validation or prediction.

See [Dataset preparation](DATASETS.md) for validation splits and download links.

## 1. Install

Use a clean Python 3.11 environment. Install the matched [PyTorch and torchvision wheels](https://pytorch.org/get-started/previous-versions/) for the intended dataset. The reference setup uses one RTX 5090 (32 GB), CUDA 12.8 and [Ultralytics 8.4.142](https://pypi.org/project/ultralytics/8.4.142/). Use a separate environment for each PyTorch version.

**VisDrone**

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

**AI-TODv2 and SeaDronesSee OD v2**

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

After installing one of the pairs above, run these commands from this directory.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision, ultralytics as u; print(torch.__version__, torchvision.__version__, u.__version__, u.__file__, torch.cuda.is_available())"
```

For CPU checks, use the corresponding [CPU wheels](https://download.pytorch.org/whl/cpu) and pass `--device cpu`. Check that `ultralytics` resolves to the installed package. No upstream source checkout, editable install or changes to site-packages are needed.

## 2. Get the external files

The paths below are examples. Relative arguments resolve from the directory where you run the command. Absolute paths work too. Quote paths containing spaces. Use a separate folder for each dataset and a new output directory for each training run.

### Images and annotations

See **[DATASETS.md](DATASETS.md)** for the training and validation downloads, exact folder layout, archive assembly, checksums and label verification.

| Dataset | Images and annotations | Command after extraction |
| --- | --- | --- |
| VisDrone2019-DET | [DET release](https://github.com/VisDrone/VisDrone-Dataset#download) | `python prepare_data.py --dataset visdrone --data ../datasets/visdrone` |
| AI-TODv2 | [Project](https://chasel-tsui.github.io/AI-TOD-v2/) · [Images and v2 annotations](https://huggingface.co/datasets/jwwangchn/AI-TOD/tree/main) | `python prepare_data.py --dataset aitodv2 --data ../datasets/aitodv2` |
| SeaDronesSee OD v2 | [MaCVi](https://www.macvi.org/dataset) · [JPEG release mirror](https://huggingface.co/datasets/ObjEarth/ObjEarth-Data/tree/main/SeaDronesSee) | `python prepare_data.py --dataset seadronessee --data ../datasets/seadronessee` |

Existing matching labels are preserved. Add `--check` to verify them without writing. Keep the original validation annotations for area-specific AP.

### Weights from Ultralytics

Save the files with these exact names in the same external folder, for example `../weights/`. Training verifies the SHA-256 digests before use. No model is downloaded automatically.

| File | Purpose | Official download | Alternative |
| --- | --- | --- | --- |
| `yolo11s.pt` | COCO initialization, including the small training check | [GitHub](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt) | [Hugging Face](https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11s.pt) |
| `yolo26n.pt` | Ultralytics CUDA automatic mixed precision (AMP) preflight only | [GitHub](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) | [Hugging Face](https://huggingface.co/Ultralytics/YOLO26/resolve/main/yolo26n.pt) |

```text
85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5  yolo11s.pt
9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef  yolo26n.pt
```

Only `yolo11s.pt` contributes parameters to RCLF-Det-S. Neither file is a trained RCLF-Det-S checkpoint.

## 3. Check the installation

Use four or more images in each prepared split. This one-epoch check exercises the optimizer, EMA, checkpoint save, reload and validation. The reduced 160-pixel training run has no accuracy target.

```sh
python train.py --dataset visdrone --data ../datasets/visdrone --pretrained ../weights/yolo11s.pt --output ../runs/check --device cpu --smoke
python val.py --dataset visdrone --data ../datasets/visdrone --weights ../runs/check/weights/best.pt --output ../runs/check-val --device cpu --smoke
```

For a CUDA check use `--device 0 --smoke`. Smoke training keeps AMP off. To check another dataset, change both the dataset identifier and data path.

## 4. Train

Run each experiment independently using the appropriate environment.

```sh
python train.py --dataset visdrone --data ../datasets/visdrone --pretrained ../weights/yolo11s.pt --device 0 --output ../runs/visdrone
python train.py --dataset aitodv2 --data ../datasets/aitodv2 --pretrained ../weights/yolo11s.pt --device 0 --output ../runs/aitodv2
python train.py --dataset seadronessee --data ../datasets/seadronessee --pretrained ../weights/yolo11s.pt --device 0 --output ../runs/seadronessee
```

The full recipe uses 640-pixel inputs, batch 32, nominal batch 64, four workers, seed 0, AMP and automatic optimizer selection (MuSGD). The epoch limits are 150 for VisDrone and 250 for the other datasets. Early stopping uses 20 epochs of patience. A smaller GPU may run out of memory. Full training keeps the original batch size and stops on an allocation error.

Each run writes `weights/best.pt`, `weights/last.pt`, `results.csv` and `validation.json`. Both checkpoint files are EMA state dictionaries. They omit the optimizer and private Python module paths. Use `val.py` and `predict.py` with the same dataset identifier. The training script selects the best checkpoint by validation AP and evaluates it again after loading it from disk.

## 5. Validate

```sh
python val.py --dataset visdrone --data ../datasets/visdrone --weights ../runs/visdrone/weights/best.pt --device 0 --output ../runs/val-visdrone --area
python val.py --dataset aitodv2 --data ../datasets/aitodv2 --weights ../runs/aitodv2/weights/best.pt --device 0 --output ../runs/val-aitodv2 --area
python val.py --dataset seadronessee --data ../datasets/seadronessee --weights ../runs/seadronessee/weights/best.pt --device 0 --output ../runs/val-seadronessee --area
```

- `metrics.json` reports AP, AP50, AP75, precision, recall and macro F1 in percent. The training logs use fractions.
- `--area` adds COCO bbox AP by original image area using [pycocotools](https://pypi.org/project/pycocotools/2.0.11/). It uses raw validation annotations under `<dataset-root>/annotations` or the folder specified by `--annotations`. Omit `--area` for labels-only validation. On dense scenes, COCO area evaluation can take several minutes per class.
- The COCO evaluator applies a separate **per-image, per-category** limit after NMS. The limit is 902 for VisDrone and 100 for AI-TODv2 and SeaDronesSee. The `area_max_dets` field records this limit. This setting affects only the area-specific metrics.
- All runs use rectangular batches, a confidence floor of 0.001, class-aware hard NMS at IoU 0.7 and up to 902 detections per image. VisDrone uses the unfused model and batch 4. AI-TODv2 and SeaDronesSee use the native Ultralytics evaluator with batch 64 and no wall-clock cutoff during NMS. For AI-TODv2 and SeaDronesSee, `--area` uses groups of eight for inference, retaining the rectangular geometry. Omit `--area` for the original batch-64 overall evaluation. On smaller devices, append `--forward-batch 4` for these two datasets to split only the forward pass. This preserves batch padding and can change floating-point results.
- Full validation checks image and object counts. `--smoke` runs a small subset and cannot be combined with `--area`.

## 6. Predict

Replace the example source with an image on your computer.

```sh
python predict.py --dataset visdrone --weights ../runs/visdrone/weights/best.pt --source ../datasets/visdrone/images/val/0000001_02999_d_0000005.jpg --device cpu --output ../runs/example
```

The outputs are `prediction.jpg` and `prediction.json`. The JSON stores class IDs, names, scores and original-image pixel boxes in xyxy order. The default display threshold is 0.25. Use `--conf` to adjust it. Use the validation entry point for quantitative comparisons.

## Implementation and attribution

- [Model assembly](models/rclf_det.py) reads [the model configuration](configs/rclf_det_s.yaml) and uses [COCO parameter transfer](utils/initialization.py). The configuration adapts the [RAFDE architecture](https://github.com/b-yanchao/RAFDE/blob/main/yolo11-ACat-new-tiny-HDown.yaml) (AGPL-3.0-or-later). Use `models.build_model` to construct the custom graph.
- [DOT-Neck](models/dot_neck.py), [NAPDown](models/napdown.py) and [the shared layers](models/layers.py) adapt alignment, coordinate features, response reconstruction and grouped attention from [RAFDE](https://github.com/b-yanchao/RAFDE) (AGPL-3.0-or-later) and [EMA](https://github.com/YOLOonMe/EMA-attention-module). NAPDown uses route coefficients 0.75 and 0.25, polynomial channel mixing and adaptive support pooling.
- [APF](models/apf.py) adapts the polynomial recurrence and initialization of the three-pair cell from [PolyNeXt](https://github.com/jjwang8/PolyNeXt/tree/be990cbcc898f67b8ed1f8c66a37ae61c73ff65a) (Apache-2.0). The two fusion sites use widths 96 and 24, residual projections and a single FP32 retry for nonfinite cell outputs. AI-TODv2 and SeaDronesSee also use activation recomputation during training.

RCLF-Det is provided under [AGPL-3.0](LICENSE). See the [Apache-2.0 license](LICENSE-APACHE-2.0) for the PolyNeXt-derived components. [Ultralytics](https://github.com/ultralytics/ultralytics/tree/v8.4.142), datasets and external weights retain their respective licenses and usage terms.
