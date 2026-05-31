#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_SAMPLES = ["sample_001"]
DEFAULT_CHANNELS = ["DAPI", "CY3", "430", "Cy5"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialize a reusable mIHC project folder layout."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Project root to initialize. Default: current directory",
    )
    parser.add_argument(
        "--samples",
        nargs="+",
        default=DEFAULT_SAMPLES,
        help="Sample folder names to create under data/raw",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        default=DEFAULT_CHANNELS,
        help="Default channel names to write into configs/default.yaml",
    )
    parser.add_argument(
        "--mask-channel",
        type=str,
        default="DAPI",
        help="Default ROI channel written into configs/default.yaml",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite scaffolded text files if they already exist.",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_text_if_needed(path: Path, content: str, force: bool) -> None:
    if path.exists() and not force:
        return
    path.write_text(content, encoding="utf-8")


def build_default_yaml(sample: str, channels: list[str], mask_channel: str) -> str:
    channel_block = "\n".join(f"  - {channel}" for channel in channels)
    return f"""sample: {sample}

channels:
{channel_block}

mask_channel: {mask_channel}
roi_mode: tissue_bbox
threshold: 100

pyramid:
  n_levels: 5
  scale_factor: 2

zarr:
  chunk_size: [1, 1024, 1024]

segmentation:
  tile_size: 2048
  overlap: 128
  batch_size: 32
  min_foreground_fraction: 0.01
"""


def build_readme() -> str:
    return """# wsi-zarr-pipeline

WSI / mIHC pipeline for:

- TIFF -> ROI -> multiscale Zarr
- Cellpose segmentation
- Per-cell table
- SpatialData packaging

Main entry points:

- `run_pipeline_cli.ipynb`: parameterized notebook runner
- `scripts/run_all.py`: full CLI pipeline
- `scripts/init_project.py`: scaffold a fresh project layout
"""


def build_notebook() -> dict:
    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# mIHC Pipeline Runner\n",
                    "\n",
                    "Edit the parameter cell below, then run the command cells.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    'SAMPLE = "sample_001"\n',
                    'CHANNELS = ["DAPI", "CY3", "430", "Cy5"]\n',
                    'MASK_CHANNEL = "DAPI"\n',
                    'SEG_CHANNEL_NAME = "DAPI"\n',
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    'channel_args = " ".join(CHANNELS)\n',
                    'print(SAMPLE, CHANNELS, MASK_CHANNEL, SEG_CHANNEL_NAME)\n',
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!pixi run run-all --sample {SAMPLE} --channels {channel_args} --mask-channel {MASK_CHANNEL} --seg-channel-name {SEG_CHANNEL_NAME} --recursive --overwrite\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def create_layout(root: Path, samples: list[str]) -> None:
    dirs = [
        "configs",
        "scripts",
        "scripts/seg",
        "src",
        "data/processed/zarr",
        "data/processed/labels",
        "data/processed/tables",
        "data/processed/spatialdata",
    ]
    for rel in dirs:
        ensure_dir(root / rel)
    for sample in samples:
        ensure_dir(root / "data" / "raw" / sample)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    channels = list(dict.fromkeys(args.channels))
    samples = list(dict.fromkeys(args.samples))

    if not channels:
        raise ValueError("At least one channel must be provided.")
    if not samples:
        raise ValueError("At least one sample name must be provided.")
    if args.mask_channel not in channels:
        raise ValueError(
            f"mask-channel '{args.mask_channel}' is not present in channels: {channels}"
        )

    create_layout(root, samples)

    write_text_if_needed(root / "README.md", build_readme(), args.force)
    write_text_if_needed(
        root / "configs" / "default.yaml",
        build_default_yaml(samples[0], channels, args.mask_channel),
        args.force,
    )

    notebook_path = root / "run_pipeline.ipynb"
    if args.force or not notebook_path.exists():
        notebook_path.write_text(
            json.dumps(build_notebook(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(f"Initialized project at: {root}")
    print("Created sample folders:")
    for sample in samples:
        print(f"  - data/raw/{sample}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
