from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


MODEL_URL = (
    "https://github.com/Fuyucch1/yolov8_animeface/releases/download/v1/"
    "yolov8x6_animeface.pt"
)
DEFAULT_OUTPUT = Path("assets/yolov8x6_animeface.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the YOLOv8 anime face detector weights."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination path. Defaults to {DEFAULT_OUTPUT}.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the model if it already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = args.output.expanduser()
    if output_path.exists() and not args.force:
        print(f"Model already exists: {output_path}")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    print(f"Downloading YOLOv8 anime face model to {output_path}...")
    urllib.request.urlretrieve(MODEL_URL, temporary_path)
    temporary_path.replace(output_path)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
