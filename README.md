# RCLF-Det

RCLF-Det-S is designed to distinguish closely spaced small objects in aerial images. During downsampling, [NAPDown](models/napdown.py) adjusts each local peak based on how it differs from the center and mean responses in its neighborhood. [APF](models/apf.py) refines the aligned features from different backbone stages before detection at the P2 and P4 levels.

This repository includes the [model architecture](configs/rclf_det_s.yaml) and scripts for data preparation, training, validation and single-image prediction. It does not include datasets or trained RCLF-Det-S checkpoints. If you already have a checkpoint, go to [single-image prediction](#5-predict-on-one-image) after installation.

## Results

| Dataset | AP (%) | AP50 (%) | AP75 (%) | APs (%) | Params (M) | GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisDrone2019-DET | 25.18 | 43.28 | 25.08 | 17.08 | 6.30 | 25.05 |
| AI-TODv2 | 29.20 | 62.56 | 23.17 | 25.45 | 6.30 | 25.04 |
| SeaDronesSee OD v2 | 45.74 | 79.05 | 44.69 | 39.91 | 6.29 | 25.03 |

## Getting started

### 1. Install and check the model

Clone the repository or open the folder containing `train.py` if you have already downloaded the code.

```sh
git clone https://github.com/xiaobao792/RCLF-Det.git
cd RCLF-Det
```

Run the remaining commands from this folder in a Python 3.11 environment. For GPU training, install a CUDA-enabled build of PyTorch and a matching version of torchvision first.

```sh
python -m pip install -r requirements.txt
python -c "from models import build_model; print(build_model('visdrone').nc)"
```

The last command builds the model without downloading data or weights. It prints `10`, the number of VisDrone classes.

### 2. Prepare the data

The examples use VisDrone2019-DET. Create `datasets/` and `weights/` next to the `RCLF-Det/` folder. Arrange the downloaded training and validation files as shown below.

```text
../datasets/visdrone/
├── images/
│   ├── train/          # Training images
│   └── val/            # Validation images
└── annotations/
    ├── train/          # One .txt file per training image
    └── val/            # One .txt file per validation image
```

Use the same image layout for all three datasets. The original annotation files go under `annotations/`.

| Dataset | `--dataset` | Training annotations | Validation annotations |
| --- | --- | --- | --- |
| [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset#download) | `visdrone` | `train/<image_stem>.txt` | `val/<image_stem>.txt` |
| [AI-TODv2](https://huggingface.co/datasets/jwwangchn/AI-TOD/tree/main) | `aitodv2` | `aitod_train_v2.json` | `aitod_val_v2.json` |
| [SeaDronesSee OD v2](https://www.macvi.org/dataset) | `seadronessee` | `instances_train.json` | `instances_val.json` |

For another dataset, replace `visdrone` in the commands and paths below with its identifier. Run the following command to create YOLO labels in `labels/train/` and `labels/val/`.

```sh
python prepare_data.py --dataset visdrone --data ../datasets/visdrone
```

### 3. Train

Download [`yolo11s.pt`](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt) into `../weights/` to initialize the model. For full GPU training, also place [`yolo26n.pt`](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) there. It is used only to check automatic mixed precision (AMP).

For a quick CPU check, run one epoch on four images from each split. The resulting checkpoint at `../runs/check/weights/best.pt` is for testing the workflow and may produce no detections.

```sh
python train.py --dataset visdrone --data ../datasets/visdrone --pretrained ../weights/yolo11s.pt --device cpu --output ../runs/check --smoke
```

For full training on the first GPU, choose a new or empty output directory.

```sh
python train.py --dataset visdrone --data ../datasets/visdrone --pretrained ../weights/yolo11s.pt --device 0 --output ../runs/visdrone
```

Full training saves `weights/best.pt`, `weights/last.pt` and `validation.json` under `../runs/visdrone/`. To try the next two steps after the CPU check, use `../runs/check/weights/best.pt` for `--weights` and set `--device cpu`.

### 4. Validate

```sh
python val.py --dataset visdrone --data ../datasets/visdrone --weights ../runs/visdrone/weights/best.pt --device 0 --output ../runs/val --area
```

Open `../runs/val/metrics.json` for the results. The `--area` option uses the original validation annotations to report AP for small, medium and large objects. Use `--device cpu` for CPU validation.

### 5. Predict on one image

Set `--dataset` to the dataset used for training. Replace `--weights` and `--source` with the paths to your RCLF-Det-S checkpoint and image. Prediction runs on CPU by default.

```sh
python predict.py --dataset visdrone --weights ../runs/visdrone/weights/best.pt --source ../datasets/visdrone/images/val/0000001_02999_d_0000005.jpg --output ../runs/predict
```

Open `../runs/predict/prediction.jpg` to see the boxes. The accompanying `prediction.json` lists each detection's class, confidence and box coordinates `[x1, y1, x2, y2]` in pixels of the original image.
