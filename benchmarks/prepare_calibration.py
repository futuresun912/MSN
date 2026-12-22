"""Prepare five additional regression splits without replacing earlier inputs."""

import argparse
from pathlib import Path
import shutil

import make_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="prepared MSN data directory")
    parser.add_argument("dest", type=Path, help="a new output directory")
    args = parser.parse_args()
    names = ("parkinsons", "sarcos", "wine")
    if not all((args.data / f"{name}.mat").is_file() for name in names):
        parser.error("missing prepared regression data")
    args.dest.mkdir(parents=True, exist_ok=False)
    make_splits.SEEDS = list(range(55001, 55006))
    for name in names:
        shutil.copyfile(args.data / f"{name}.mat", args.dest / f"{name}.mat")
        make_splits.generate(args.dest, name)


if __name__ == "__main__":
    main()
