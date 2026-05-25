from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy labeled image/annotation pairs into YOLO train/val/test folders."
    )
    parser.add_argument(
        "--raw-images",
        default="raw_images/meter",
        help="Directory containing raw images.",
    )
    parser.add_argument(
        "--raw-labels",
        default="raw_labels/meter",
        help="Directory containing YOLO txt labels.",
    )
    parser.add_argument(
        "--dataset-root",
        default="datasets/machine_room",
        help="Root dataset directory with images/ and labels/ subfolders.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def clear_split_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        if item.is_file():
            item.unlink()


def collect_pairs(raw_images: Path, raw_labels: Path) -> list[tuple[Path, Path]]:
    image_map: dict[str, Path] = {}
    for image_path in raw_images.iterdir():
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_map[image_path.stem] = image_path

    pairs: list[tuple[Path, Path]] = []
    for label_path in raw_labels.glob("*.txt"):
        if label_path.name.startswith("classes"):
            continue
        image_path = image_map.get(label_path.stem)
        if image_path:
            pairs.append((image_path, label_path))

    pairs.sort(key=lambda pair: pair[0].name)
    return pairs


def split_pairs(
    pairs: list[tuple[Path, Path]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[Path, Path]]]:
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("train/val/test ratios must sum to 1.0")

    shuffled = pairs[:]
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_count = max(1, int(total * train_ratio))
    val_count = max(1, int(total * val_ratio)) if total >= 3 else max(0, total - train_count)
    if train_count + val_count >= total:
        val_count = max(0, total - train_count - 1)
    test_count = total - train_count - val_count
    if test_count <= 0 and total >= 3:
        test_count = 1
        if val_count > 1:
            val_count -= 1
        else:
            train_count -= 1

    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count: train_count + val_count],
        "test": shuffled[train_count + val_count:],
    }


def copy_split(dataset_root: Path, split_name: str, items: list[tuple[Path, Path]]) -> None:
    image_dir = dataset_root / "images" / split_name
    label_dir = dataset_root / "labels" / split_name
    clear_split_dir(image_dir)
    clear_split_dir(label_dir)

    for image_path, label_path in items:
        shutil.copy2(image_path, image_dir / image_path.name)
        shutil.copy2(label_path, label_dir / label_path.name)


def main() -> None:
    args = parse_args()
    raw_images = Path(args.raw_images)
    raw_labels = Path(args.raw_labels)
    dataset_root = Path(args.dataset_root)

    pairs = collect_pairs(raw_images, raw_labels)
    if not pairs:
        raise SystemExit("No labeled image/annotation pairs found.")

    splits = split_pairs(
        pairs,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed,
    )

    for split_name, items in splits.items():
        copy_split(dataset_root, split_name, items)

    print(f"Prepared dataset from {len(pairs)} labeled images.")
    for split_name, items in splits.items():
        print(f"{split_name}: {len(items)}")


if __name__ == "__main__":
    main()
