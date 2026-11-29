#!/usr/bin/env python3
"""Extract the Roboflow YOLOv8 zip into data/raw and check the layout.

Handles zips that put everything inside an extra top-level folder,
and refuses to continue if a split is missing.

Example (run from the project root):
    uv run python data/new_dataset/prepare_roboflow.py ~/Downloads/roboflow.zip

uv sync --extra camera --extra data
uv run python -m unittest discover -s tests -v
uv run python -c "import torch; print(torch.cuda.is_available())"
"""

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

SPLITS = ("train", "valid", "test")
EXPECTED_TEST_IMAGES = 188
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def find_dataset_root(folder: Path) -> Path:
    """Return the folder that directly contains data.yaml (may be one level down)."""
    matches = sorted(folder.rglob("data.yaml"), key=lambda p: len(p.parts))
    if not matches:
        sys.exit("No data.yaml in the zip. Was it exported in YOLOv8 format?")
    return matches[0].parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zip", type=Path, help="the zip downloaded from Roboflow")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    zip_path = args.zip.expanduser()
    if not zip_path.is_file():
        sys.exit(f"{zip_path} not found")
    leftovers = [p for p in args.out.iterdir() if p.name != ".gitkeep"] if args.out.exists() else []
    if leftovers:
        sys.exit(f"{args.out} is not empty ({', '.join(p.name for p in leftovers)}); "
                 "empty it first (keep .gitkeep)")
    args.out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(tmp)
        root = find_dataset_root(Path(tmp))
        for item in root.iterdir():
            shutil.move(str(item), args.out / item.name)

    problems = []
    for split in SPLITS:
        images = [p for p in (args.out / split / "images").glob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
        labels = list((args.out / split / "labels").glob("*.txt"))
        print(f"{split:>5}: {len(images)} images, {len(labels)} labels")
        if not images:
            problems.append(f"{split}/images is empty or missing")
        elif len(images) != len(labels):
            problems.append(f"{split}: image and label counts differ")
    test_count = len(list((args.out / "test" / "images").glob("*")))
    if test_count and test_count != EXPECTED_TEST_IMAGES:
        print(f"note: expected {EXPECTED_TEST_IMAGES} test images for Roboflow version 6, found {test_count}")
    if problems:
        sys.exit("Problem: " + "; ".join(problems))
    print(f"Dataset ready in {args.out}")


if __name__ == "__main__":
    main()
