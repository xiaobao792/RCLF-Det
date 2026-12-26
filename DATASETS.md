# Dataset preparation

RCLF-Det-S uses the official training and validation splits. Keep one directory per dataset outside this repository. Preserve the image files, names and split assignments. The commands below use `../datasets/` as an example. Any location works, including an absolute path.

## Downloads

### VisDrone2019-DET

Get the **DET** [training archive](https://drive.google.com/file/d/1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn/view?usp=sharing) and [validation archive](https://drive.google.com/file/d/1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59/view?usp=sharing) from the [VisDrone release](https://github.com/VisDrone/VisDrone-Dataset#download). Each archive contains both JPEG images and comma-separated annotation files. Place the contents of each `images/` and `annotations/` folder in the corresponding split below.

```text
visdrone/
  images/train/*.jpg
  images/val/*.jpg
  annotations/train/*.txt
  annotations/val/*.txt
```

### AI-TODv2

[AI-TODv2](https://chasel-tsui.github.io/AI-TOD-v2/) shares the original AI-TOD images and provides revised annotations. From the [dataset file list](https://huggingface.co/datasets/jwwangchn/AI-TOD/tree/main), download `train.zip.part1` through `train.zip.part4`, `val.zip` and [annotations_v2.zip](https://huggingface.co/datasets/jwwangchn/AI-TOD/blob/main/annotations_v2.zip). The [project's annotation folder](https://drive.google.com/drive/folders/1Er14atDO1cBraBD4DSFODZV1x7NHO_PY?usp=sharing) provides another source for the v2 JSON files.

Join the four parts in order. Run this Python snippet in their directory with enough space for the [reassembled archive](https://huggingface.co/datasets/jwwangchn/AI-TOD) (9,827,495,367 bytes).

```python
from shutil import copyfileobj

with open("train.zip", "xb") as archive:
    for n in range(1, 5):
        with open(f"train.zip.part{n}", "rb") as part:
            copyfileobj(part, archive)
```

Extract `train.zip`, `val.zip` and `annotations_v2.zip`. Use only the PNGs from `train/images/` and `val/images/` and the two v2 JSON files. Skip the embedded TXT labels and the v1 annotations.

```text
aitodv2/
  images/train/*.png
  images/val/*.png
  annotations/aitod_train_v2.json
  annotations/aitod_val_v2.json
```

### SeaDronesSee Object Detection v2

Select **SeaDronesSee → Detection v2** in the [MaCVi catalogue](https://www.macvi.org/dataset). Use the JPEG release for the [object detection task](https://www.macvi.org/workshop/macvi23/challenges/uav). The [ObjEarth mirror](https://huggingface.co/datasets/ObjEarth/ObjEarth-Data/tree/main/SeaDronesSee) lists the archive used here, [ObjectDetection_v2_Compressed.zip](https://huggingface.co/datasets/ObjEarth/ObjEarth-Data/resolve/main/SeaDronesSee/ObjectDetection_v2_Compressed.zip) (9,961,340,233 bytes). Extract the training and validation images and their COCO JSON files.

```text
seadronessee/
  images/train/*.jpg
  images/val/*.jpg
  annotations/instances_train.json
  annotations/instances_val.json
```

<details>
<summary>File checksums (SHA-256)</summary>

The AI-TODv2 hashes apply to files from the linked Hugging Face repository before joining or extracting them. The SeaDronesSee hashes apply to the original JSON files after extraction.

| Dataset | File | SHA-256 |
| --- | --- | --- |
| AI-TODv2 | [train.zip.part1](https://huggingface.co/datasets/jwwangchn/AI-TOD/blob/main/train.zip.part1) | `7db471750315d6e5b84eeca67d8b87909b24bed34cd7a3c2fce3c85b246e1323` |
| AI-TODv2 | [train.zip.part2](https://huggingface.co/datasets/jwwangchn/AI-TOD/blob/main/train.zip.part2) | `8f02eb1848ede60713b485efd4618e6d76af5feda79d5b903aa6d831026e4a5d` |
| AI-TODv2 | [train.zip.part3](https://huggingface.co/datasets/jwwangchn/AI-TOD/blob/main/train.zip.part3) | `543d0da75f5e60639a780852711f71146238e7e0109f58cd88f7231ce5c56012` |
| AI-TODv2 | [train.zip.part4](https://huggingface.co/datasets/jwwangchn/AI-TOD/blob/main/train.zip.part4) | `f68aa56d744a3d8065aa62548e15f792f9b569f7e97996e7835ab71642b44940` |
| AI-TODv2 | [val.zip](https://huggingface.co/datasets/jwwangchn/AI-TOD/blob/main/val.zip) | `e5ea728d8d24d562f035942cd948a5250e8dbc108799929e2c4694d1baa953dd` |
| AI-TODv2 | [annotations_v2.zip](https://huggingface.co/datasets/jwwangchn/AI-TOD/blob/main/annotations_v2.zip) | `60b6e0d992ab87efac8411b6a90d66c3a38fbd32bd726d4234a0de217210facd` |
| SeaDronesSee OD v2 | `instances_train.json` | `5706b042f6b6c50267ed06076b8c27594ff4da76569edbd99ed53ed8bfa1db95` |
| SeaDronesSee OD v2 | `instances_val.json` | `9e965c832263e6b9b9dd299637833e5b93924ecf9a1780b16fbd7c53e4a63f5e` |

</details>

## Convert and verify

Run the command for your dataset from the repository root after installing the dependencies in the [README](README.md).

```sh
python prepare_data.py --dataset visdrone --data ../datasets/visdrone
python prepare_data.py --dataset aitodv2 --data ../datasets/aitodv2
python prepare_data.py --dataset seadronessee --data ../datasets/seadronessee
```

The converter creates `labels/train/` and `labels/val/` with one TXT file per image, including empty files for background images. It verifies existing labels and stops on a mismatch without overwriting them. Use the same `--dataset` and `--data` arguments for training or evaluation.

- For validation alone, add `--split val`. Only the validation images and annotations are required for conversion.
- For raw annotations stored separately, pass `--annotations "path/to/annotations"`. For VisDrone this directory contains the `train/` and `val/` subdirectories.
- To verify previously prepared labels against the raw annotations without writing files, add `--check`. The check compares every label line, including ordering and decimal precision, and accepts LF or CRLF line endings.

```sh
python prepare_data.py --dataset visdrone --data ../datasets/visdrone --check
python prepare_data.py --dataset aitodv2 --data ../datasets/aitodv2 --check
python prepare_data.py --dataset seadronessee --data ../datasets/seadronessee --check
```

Expected counts for the complete splits after conversion (before loading or augmentation):

| Dataset | Train images | Train label rows | Val images | Val label rows |
| --- | ---: | ---: | ---: | ---: |
| VisDrone2019-DET | 6,471 | 343,205 | 548 | 38,759 |
| AI-TODv2 | 11,214 | 301,490 | 2,804 | 75,082 |
| SeaDronesSee OD v2 | 8,930 | 57,744 | 1,547 | 9,630 |

Class order is defined in [configs](configs/). VisDrone skips zero-score records and maps categories 1–10 to 0–9. AI-TODv2 keeps categories 0–7 and retains the ten empty training images. SeaDronesSee maps categories 1–5 to 0–4 and excludes ignored or crowd records. Both JSON conversions omit nonpositive boxes and remove duplicate float32 rows within each image. Boxes crossing an image boundary are preserved when their normalized centers and sizes are valid.
