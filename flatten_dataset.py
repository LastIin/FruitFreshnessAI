"""
Flatten  Fruits/<split>/<Fruit>/<Fresh|Rotten>/*.jpg
into     Fruits_flat/<split>/<Fruit>_<Fresh|Rotten>/*.jpg

This matches the pizza/steak/sushi style layout used by torchvision's
ImageFolder and Keras' image_dataset_from_directory.

Usage:
    python flatten_dataset.py --src "D:\\Downloads\\FoodClass2\\FoodClass2\\Fruits" --dst "D:\\Downloads\\Fruits_flat"
"""
import argparse
import shutil
from pathlib import Path

EXTS = {".jpg", ".jpeg"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--dst", required=True, type=Path)
    p.add_argument("--move", action="store_true", help="move files instead of copying")
    args = p.parse_args()

    op = shutil.move if args.move else shutil.copy2
    counts = {}

    for split in ("train", "test"):
        split_dir = args.src / split
        if not split_dir.is_dir():
            print(f"WARNING: {split_dir} not found, skipping")
            continue
        for fruit_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            for state_dir in sorted(d for d in fruit_dir.iterdir() if d.is_dir()):
                class_name = f"{fruit_dir.name}_{state_dir.name}"
                out = args.dst / split / class_name
                out.mkdir(parents=True, exist_ok=True)
                n = 0
                for f in state_dir.iterdir():
                    if f.suffix.lower() in EXTS:
                        op(str(f), str(out / f.name))
                        n += 1
                counts[(split, class_name)] = n
                print(f"{split}/{class_name}: {n} images")

    print("\nTotal:", sum(counts.values()), "images")


if __name__ == "__main__":
    main()