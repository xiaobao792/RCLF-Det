# RCLF-Det

RCLF-Det-S detects small objects in aerial images.

## Results

| Dataset | AP (%) | AP50 (%) | AP75 (%) | APs (%) | Params (M) | GFLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VisDrone2019-DET | 25.18 | 43.28 | 25.08 | 17.08 | 6.30 | 25.05 |
| AI-TODv2 | 29.20 | 62.56 | 23.17 | 25.45 | 6.30 | 25.04 |
| SeaDronesSee OD v2 | 45.74 | 79.05 | 44.69 | 39.91 | 6.29 | 25.03 |

## Usage

```sh
python -m pip install -r requirements.txt
```

```python
from models import build_model

model = build_model("visdrone")
```

Use `visdrone`, `aitodv2` or `seadronessee`. Place images in `images/train` and `images/val` under each dataset root, with the original labels in `annotations`. For VisDrone, use `annotations/train` and `annotations/val`.

Place `yolo11s.pt` in `../weights/`. CUDA training also needs `yolo26n.pt` in that folder for the AMP check.

```sh
python prepare_data.py --dataset visdrone --data ../datasets/visdrone
python train.py --dataset visdrone --data ../datasets/visdrone --pretrained ../weights/yolo11s.pt --device 0 --output ../runs/visdrone
python val.py --dataset visdrone --data ../datasets/visdrone --weights ../runs/visdrone/weights/best.pt --device 0 --output ../runs/val --area
python predict.py --dataset visdrone --weights ../runs/visdrone/weights/best.pt --source image.jpg --output ../runs/predict
```
