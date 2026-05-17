# Machine Room Detection Starter

This repository is a clean starter for a course-style project based on:

- `Ultralytics YOLO` for object detection
- `EasyOCR` for text recognition
- `LabelImg` for annotation

The recommended workflow is:

1. Collect machine room images.
2. Annotate objects in `LabelImg`.
3. Export annotations in YOLO format.
4. Train a YOLO model.
5. Detect `screen` / `label` regions.
6. Run EasyOCR on those cropped regions.

## Project Structure

```text
yolov8/
├── datasets/
│   └── machine_room/
│       ├── images/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       ├── labels/
│       │   ├── train/
│       │   ├── val/
│       │   └── test/
│       └── data.yaml
├── outputs/
├── test_images/
├── detect_and_ocr.py
├── requirements.txt
├── train_yolo.py
└── README.md
```

## Class Design

The sample dataset config uses these classes:

```text
0 cabinet
1 server
2 switch
3 screen
4 label
5 indicator_light
```

If you change the class order in `LabelImg`, you must keep the same order in `datasets/machine_room/data.yaml`.

## Install

It is best to create a virtual environment first:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If your machine uses NVIDIA GPU, install the matching PyTorch build first from the official PyTorch instructions, then run `pip install -r requirements.txt`.

## Prepare the Dataset

Put images and label files here:

```text
datasets/machine_room/images/train/
datasets/machine_room/images/val/
datasets/machine_room/images/test/
datasets/machine_room/labels/train/
datasets/machine_room/labels/val/
datasets/machine_room/labels/test/
```

Each image should have a label file with the same base name, for example:

```text
room_001.jpg
room_001.txt
```

YOLO label format:

```text
class_id x_center y_center width height
```

## Train

Quick start:

```powershell
python train_yolo.py
```

Custom example:

```powershell
python train_yolo.py --model yolov8n.pt --epochs 100 --imgsz 640 --batch 8
```

The best weight file is usually saved under:

```text
runs/detect/machine_room_yolo/weights/best.pt
```

## Detect and OCR

Run inference on one image:

```powershell
python detect_and_ocr.py --source test_images/room_test.jpg --model runs/detect/machine_room_yolo/weights/best.pt
```

Outputs:

- JSON result: `outputs/result.json`
- Annotated image: `outputs/annotated.jpg`

## Suggested Milestones

### Stage 1

- Collect 100+ images.
- Annotate 3 to 5 classes.
- Train YOLO only.
- Verify boxes are reasonable.

### Stage 2

- Add `screen` and `label` classes.
- Run OCR only on those classes.
- Export final detection + OCR results.

## Annotation Tool

Recommended:

- LabelImg: <https://github.com/HumanSignal/labelImg>

Optional if your dataset grows larger:

- Label Studio: <https://github.com/HumanSignal/label-studio>
