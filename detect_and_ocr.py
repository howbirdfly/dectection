from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.error import ContentTooShortError

import cv2
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO detection and EasyOCR on selected classes."
    )
    parser.add_argument(
        "--source",
        default="test_images/meter_test.jpg",
        help="Path to one test image.",
    )
    parser.add_argument(
        "--model",
        default="runs/detect/panel_yolo/weights/best.pt",
        help="Path to the trained YOLO weight file.",
    )
    parser.add_argument(
        "--data",
        default="datasets/machine_room/data.yaml",
        help="Path to the dataset YAML file for class names.",
    )
    parser.add_argument(
        "--ocr-classes",
        nargs="+",
        default=["text_region"],
        help="Class names that should be cropped and sent to OCR.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for JSON and annotated image outputs.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detection.",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Run detection only and skip EasyOCR.",
    )
    return parser.parse_args()


def load_class_names(data_path: Path) -> dict[int, str]:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")

    with data_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    names = data.get("names", {})
    if isinstance(names, list):
        return {idx: name for idx, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(idx): name for idx, name in names.items()}

    raise ValueError("Unsupported 'names' format in data.yaml")


def draw_box(image, bbox, label) -> None:
    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 180, 0), 2)
    cv2.putText(
        image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 180, 0),
        2,
        cv2.LINE_AA,
    )


def build_ocr_reader(skip_ocr: bool):
    if skip_ocr:
        return None

    try:
        import easyocr
    except ImportError as exc:
        raise SystemExit(
            "easyocr is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        return easyocr.Reader(["ch_sim", "en"])
    except ContentTooShortError as exc:
        raise SystemExit(
            "EasyOCR model download was interrupted.\n"
            "Delete C:\\Users\\lin11\\.EasyOCR\\model\\temp.zip and rerun,\n"
            "or use --skip-ocr to test detection only."
        ) from exc
    except Exception as exc:
        raise SystemExit(
            "EasyOCR failed to initialize.\n"
            "You can retry after checking the model download, or run with --skip-ocr."
        ) from exc


def main() -> None:
    args = parse_args()
    source_path = Path(args.source)
    model_path = Path(args.model)
    data_path = Path(args.data)
    output_dir = Path(args.output_dir)

    if not source_path.exists():
        raise SystemExit(f"Input image not found: {source_path}")
    if not model_path.exists():
        raise SystemExit(
            f"Model weight not found: {model_path}\n"
            "Train the model first or pass --model with a valid .pt file."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed. Run: pip install -r requirements.txt"
        ) from exc

    class_names = load_class_names(data_path)
    image = cv2.imread(str(source_path))
    if image is None:
        raise SystemExit(f"OpenCV failed to read image: {source_path}")

    model = YOLO(str(model_path))
    reader = build_ocr_reader(args.skip_ocr)
    results = model.predict(source=str(source_path), conf=args.conf, verbose=False)

    output_dir.mkdir(parents=True, exist_ok=True)
    annotated = image.copy()
    final_results: list[dict] = []

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = class_names.get(cls_id, f"class_{cls_id}")

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bbox = [x1, y1, x2, y2]
            item = {
                "class": class_name,
                "confidence": round(confidence, 4),
                "bbox": bbox,
                "ocr_text": "",
            }

            if reader is not None and class_name in args.ocr_classes:
                crop = image[y1:y2, x1:x2]
                if crop.size > 0:
                    ocr_result = reader.readtext(crop, detail=0)
                    item["ocr_text"] = " ".join(ocr_result)

            display_text = f"{class_name} {confidence:.2f}"
            if item["ocr_text"]:
                display_text += f" | {item['ocr_text']}"
            draw_box(annotated, bbox, display_text)
            final_results.append(item)

    json_path = output_dir / "result.json"
    image_path = output_dir / "annotated.jpg"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(final_results, handle, ensure_ascii=False, indent=2)

    cv2.imwrite(str(image_path), annotated)

    print(f"Saved JSON result to: {json_path}")
    print(f"Saved annotated image to: {image_path}")
    print(json.dumps(final_results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
