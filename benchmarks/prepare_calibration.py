"""Prepare five additional regression splits without replacing earlier inputs."""

import argparse
from pathlib import Path
import shutil

import make_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="prepared MSN data directory")
    parser.add_argument("dest", type=Path, help="a new output directory")
    parser.add_argument("--full-panel", action="store_true",
                        help="prepare all seven tasks using seeds 65001 through 65005")
    args = parser.parse_args()
    names = ("parkinsons", "sarcos", "wine")
    if args.full_panel:
        names = make_splits.NAMES
    if not all((args.data / f"{name}.mat").is_file() for name in names):
        parser.error("missing prepared data")
    args.dest.mkdir(parents=True, exist_ok=False)
    start = 65001 if args.full_panel else 55001
    make_splits.SEEDS = list(range(start, start + 5))
    for name in names:
        shutil.copyfile(args.data / f"{name}.mat", args.dest / f"{name}.mat")
        make_splits.generate(args.dest, name)


if __name__ == "__main__":
    main()
