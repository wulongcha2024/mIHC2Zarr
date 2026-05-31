#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the whole mIHC pipeline from root."
    )
    parser.add_argument("--sample", required=True, type=str, help="Sample name, e.g. sample_001")
    parser.add_argument(
        "--channels",
        nargs="+",
        default=None,
        help="Optional ordered channel names passed through to build-zarr.",
    )
    parser.add_argument(
        "--mask-channel",
        type=str,
        default="DAPI",
        help="Channel used for ROI detection. Default: DAPI",
    )
    parser.add_argument("--skip-zarr", action="store_true")
    parser.add_argument("--skip-multiscale", action="store_true")
    parser.add_argument("--skip-seg", action="store_true")
    parser.add_argument("--skip-table", action="store_true")
    parser.add_argument("--skip-spatialdata", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--recursive", action="store_true", help="Pass through to build_zarr")
    parser.add_argument("--threshold", type=int, default=100)
    parser.add_argument("--padding", type=int, default=256)
    parser.add_argument("--tile-size", type=int, default=2048)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--diameter", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--seg-channel-name",
        type=str,
        default="DAPI",
        help="Channel name for Cellpose segmentation. Default: DAPI",
    )
    return parser.parse_args()


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print("\n[RUN]", " ".join(shlex.quote(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> int:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[1]
    seg_manifest = project_root / "scripts" / "seg"

    overwrite_flag = ["--overwrite"] if args.overwrite else []

    if not args.skip_zarr:
        cmd = [
            "pixi", "run", "build-zarr",
            "--sample", args.sample,
            "--threshold", str(args.threshold),
            "--padding", str(args.padding),
            "--mask-channel", args.mask_channel,
            *overwrite_flag,
        ]
        if args.channels:
            cmd.extend(["--channels", *args.channels])
        if args.recursive:
            cmd.append("--recursive")
        run_cmd(cmd, cwd=project_root)

    if not args.skip_multiscale:
        cmd = [
            "pixi", "run", "build-multiscale",
            "--sample", args.sample,
        ]
        if args.overwrite:
            cmd.append("--overwrite")
        run_cmd(cmd, cwd=project_root)

    if not args.skip_seg:
        cmd = [
            "pixi", "run", "-m", str(seg_manifest), "run-cellpose",
            "--sample", args.sample,
            "--channel-name", args.seg_channel_name,
            "--tile-size", str(args.tile_size),
            "--overlap", str(args.overlap),
            "--diameter", str(args.diameter),
            "--batch-size", str(args.batch_size),
            *overwrite_flag,
        ]
        run_cmd(cmd, cwd=project_root)

    if not args.skip_table:
        cmd = [
            "pixi", "run", "build-table",
            "--sample", args.sample,
            *overwrite_flag,
        ]
        run_cmd(cmd, cwd=project_root)

    if not args.skip_spatialdata:
        cmd = [
            "pixi", "run", "build-spatialdata",
            "--sample", args.sample,
            *overwrite_flag,
        ]
        run_cmd(cmd, cwd=project_root)

    print("\n[INFO] Pipeline completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
