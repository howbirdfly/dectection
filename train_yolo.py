from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a YOLO model on the machine room dataset."
    )
    parser.add_argument(
        "--data",
        default="datasets/machine_room/data.yaml",
        help="Path to the dataset YAML file.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="Pretrained model checkpoint to start from.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument(
        "--name",
        default="machine_room_yolo",
        help="Run name under runs/detect/.",
    )
    return parser.parse_args()


def validate_dataset(data_path: Path) -> None:
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_path}\n"
            "Please create your dataset first and keep data.yaml in place."
        )


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    validate_dataset(data_path)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is not installed. Run: pip install -r requirements.txt"
        ) from exc

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
    )

    print(
        f"Training finished. Check runs/detect/{args.name}/weights/best.pt for the best model."
    )


if __name__ == "__main__":
    main()
