# Panel Detection Starter

This repository is a clean starter for a course-style project based on:

- `Ultralytics YOLO` for object detection
- `EasyOCR` for text recognition
- `LabelImg` for annotation

The recommended workflow is:

1. Collect panel images.
2. Annotate objects in `LabelImg`.
3. Export annotations in YOLO format.
4. Train a YOLO model.
5. Detect panel objects, indicators, and text regions.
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

The current dataset config uses these classes:

```text
0 panel
1 indicator
2 text_region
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
panel_001.jpg
panel_001.txt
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
runs/detect/meter_yolo/weights/best.pt
```

## Detect and OCR

Run inference on one image:

```powershell
python detect_and_ocr.py --source test_images/meter_test.jpg --model runs/detect/meter_yolo/weights/best.pt
```

Outputs:

- JSON result: `outputs/result.json`
- Annotated image: `outputs/annotated.jpg`

## Suggested Milestones

### Stage 1

- Collect 80 to 150 images.
- Annotate `panel`, `indicator`, and `text_region`.
- Train YOLO only.
- Verify boxes are reasonable.

### Stage 2

- Run OCR only on `text_region`.
- Export final detection + OCR results.

## What You Should Do Next

1. Put all raw panel images into a temporary folder such as `raw_images/meter/`.
2. Remove images that are too blurry or too dark.
3. Use `LabelImg` to annotate three classes:
   - `panel`
   - `indicator`
   - `text_region`
4. Split the labeled images into:
   - `datasets/machine_room/images/train`
   - `datasets/machine_room/images/val`
   - `datasets/machine_room/images/test`
5. Put the matching YOLO `.txt` files into:
   - `datasets/machine_room/labels/train`
   - `datasets/machine_room/labels/val`
   - `datasets/machine_room/labels/test`
6. Start training:

```powershell
python train_yolo.py
```

## Annotation Rules

- `panel`: one large box around the full device panel.
- `indicator`: one box for each indicator light, button, or alarm unit you want to detect.
- `text_region`: one box for each text area you want OCR to read, such as labels under buttons or short text on indicator caps.
- Do not label brand logos unless they are part of the text you want OCR to recognize later.

## Annotation Tool

Recommended:

- LabelImg: <https://github.com/HumanSignal/labelImg>

Optional if your dataset grows larger:

- Label Studio: <https://github.com/HumanSignal/label-studio>
