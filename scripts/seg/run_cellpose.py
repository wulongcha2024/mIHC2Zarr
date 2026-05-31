#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import zarr
from cellpose import models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tile-based Cellpose segmentation from level-0 Zarr."
    )
    parser.add_argument(
        "--sample",
        type=str,
        required=True,
        help="Sample name, e.g. sample_001",
    )
    parser.add_argument(
        "--zarr-root",
        type=Path,
        default=Path("../../data/processed/zarr"),
        help="Root directory containing image zarrs. Default: ../../data/processed/zarr",
    )
    parser.add_argument(
        "--labels-root",
        type=Path,
        default=Path("../../data/processed/labels"),
        help="Root directory for output label zarrs. Default: ../../data/processed/labels",
    )
    parser.add_argument(
        "--level",
        type=str,
        default="0",
        help="Zarr level to segment. Default: 0",
    )
    parser.add_argument(
        "--channel-index",
        type=int,
        default=None,
        help="Channel index for segmentation input. Optional if --channel-name is used.",
    )
    parser.add_argument(
        "--channel-name",
        type=str,
        default="DAPI",
        help="Channel name for segmentation input. Default: DAPI",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=2048,
        help="Core tile size. Default: 2048",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=128,
        help="Overlap in pixels. Default: 128",
    )
    parser.add_argument(
        "--foreground-threshold",
        type=float,
        default=100.0,
        help="Foreground threshold on tile intensities. Default: 100",
    )
    parser.add_argument(
        "--min-foreground-fraction",
        type=float,
        default=0.01,
        help="Skip tiles with foreground fraction below this value. Default: 0.01",
    )
    parser.add_argument(
        "--diameter",
        type=float,
        default=30.0,
        help="Cellpose diameter. Default: 30",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Cellpose batch_size. Default: 32",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="cyto3",
        help="Cellpose model_type. Default: cyto3",
    )
    parser.add_argument(
        "--flow-threshold",
        type=float,
        default=0.4,
        help="Cellpose flow_threshold. Default: 0.4",
    )
    parser.add_argument(
        "--cellprob-threshold",
        type=float,
        default=0.0,
        help="Cellpose cellprob_threshold. Default: 0.0",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing labels zarr.",
    )
    parser.add_argument(
        "--debug-store",
        action="store_true",
        help="Print some store keys for debugging.",
    )
    return parser.parse_args()


def log(msg: str) -> None:
    print(msg, flush=True)


def debug_list_store(zarr_path: Path, max_items: int = 80) -> None:
    try:
        store = zarr.storage.LocalStore(str(zarr_path))
        keys = list(store.list())
        log("[DEBUG] Store keys:")
        for i, k in enumerate(keys[:max_items]):
            log(f"   {k}")
        if len(keys) > max_items:
            log(f"   ... ({len(keys) - max_items} more)")
    except Exception as e:
        log(f"[DEBUG] Failed to list store keys: {e}")


def open_level_array(zarr_path: Path, level: str):
    """
    兼容三种情况：
    1. 标准 multiscale group zarr
    2. 根目录不是标准 group，但 level array 存在于同一个 store 里
    3. 单数组 zarr（只允许 level=0）
    """
    zarr_path = Path(zarr_path)

    # 方案1：标准 group
    try:
        root = zarr.open_group(str(zarr_path), mode="r")
        if level in root:
            return root[level], root
    except Exception:
        pass

    # 方案2：整个目录作为 store，用 path 打开 level
    try:
        store = zarr.storage.LocalStore(str(zarr_path))
        arr = zarr.open_array(store=store, path=str(level), mode="r")
        return arr, None
    except Exception:
        pass

    # 方案3：单数组 zarr
    try:
        arr = zarr.open_array(str(zarr_path), mode="r")
        if str(level) != "0":
            raise ValueError(
                f"{zarr_path} is a single-array zarr; only level 0 is available, got level={level}"
            )
        return arr, None
    except Exception:
        pass

    raise FileNotFoundError(
        f"Could not open {zarr_path} as multiscale group, level path={level}, or single-array zarr."
    )


def get_channel_names(img, root) -> list[str]:
    candidates = []
    if root is not None:
        candidates.append(root.attrs.asdict())
    candidates.append(img.attrs.asdict())

    for attrs in candidates:
        if "channel_names" in attrs:
            return list(attrs["channel_names"])

    return [f"ch_{i}" for i in range(img.shape[0])]


def resolve_channel_index(
    img,
    root,
    channel_index: int | None,
    channel_name: str | None,
) -> tuple[int, list[str]]:
    channel_names = get_channel_names(img, root)

    if channel_name is not None:
        for idx, name in enumerate(channel_names):
            if str(name).lower() == str(channel_name).lower():
                return idx, channel_names
        raise ValueError(
            f"channel-name '{channel_name}' not found. Available channels: {channel_names}"
        )

    if channel_index is None:
        raise ValueError("Either --channel-name or --channel-index must be provided.")
    if not (0 <= channel_index < img.shape[0]):
        raise ValueError(f"channel-index {channel_index} out of range for C={img.shape[0]}")
    return channel_index, channel_names


def tile_starts(length: int, tile_size: int) -> list[int]:
    return list(range(0, length, tile_size))


def clip_box(y0, y1, x0, x1, h, w):
    return max(0, y0), min(h, y1), max(0, x0), min(w, x1)


def is_informative(tile: np.ndarray, threshold: float, min_fraction: float) -> bool:
    fg_fraction = float((tile > threshold).mean())
    return fg_fraction >= min_fraction


def relabel_sequential(mask: np.ndarray, offset: int) -> tuple[np.ndarray, int]:
    """
    简单全局 relabel：把当前 tile 中所有非零 label 整体加上 offset。
    """
    out = mask.astype(np.int32, copy=True)
    if out.size == 0 or out.max() == 0:
        return out, offset

    out[out > 0] += offset
    new_offset = int(out.max())
    return out, new_offset


def ensure_empty_output(path: Path, overwrite: bool):
    if path.exists():
        if overwrite:
            shutil.rmtree(path)
        else:
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")


def main() -> int:
    args = parse_args()

    zarr_path = (args.zarr_root / f"{args.sample}.zarr").resolve()
    labels_path = (args.labels_root / f"{args.sample}_labels.zarr").resolve()
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    if not zarr_path.exists():
        raise FileNotFoundError(f"Input image zarr not found: {zarr_path}")

    if args.debug_store:
        debug_list_store(zarr_path)

    img, root = open_level_array(zarr_path, args.level)

    if len(img.shape) != 3:
        raise ValueError(f"Expected image shape (C, Y, X), got {img.shape}")

    C, H, W = img.shape
    channel_index, channel_names = resolve_channel_index(
        img,
        root,
        args.channel_index,
        args.channel_name,
    )

    ensure_empty_output(labels_path, args.overwrite)

    log(f"[INFO] Sample: {args.sample}")
    log(f"[INFO] Input zarr: {zarr_path}")
    log(f"[INFO] Output labels: {labels_path}")
    log(f"[INFO] Opened level: {args.level}")
    log(f"[INFO] Image shape: {img.shape}")
    log(f"[INFO] Available channels: {channel_names}")
    log(f"[INFO] Segmenting channel index={channel_index}, name={channel_names[channel_index]}")

    z_labels = zarr.open(
        str(labels_path),
        mode="w",
        shape=(H, W),
        chunks=(min(args.tile_size, H), min(args.tile_size, W)),
        dtype=np.int32,
    )

    z_labels.attrs["sample"] = args.sample
    z_labels.attrs["source_zarr"] = str(zarr_path)
    z_labels.attrs["source_level"] = str(args.level)
    z_labels.attrs["channel_index"] = int(channel_index)
    z_labels.attrs["channel_name"] = str(channel_names[channel_index])
    z_labels.attrs["tile_size"] = int(args.tile_size)
    z_labels.attrs["overlap"] = int(args.overlap)
    z_labels.attrs["diameter"] = float(args.diameter)
    z_labels.attrs["model_type"] = args.model_type
    z_labels.attrs["foreground_threshold"] = float(args.foreground_threshold)
    z_labels.attrs["min_foreground_fraction"] = float(args.min_foreground_fraction)

    log("[INFO] Initializing Cellpose model...")
    model = models.CellposeModel(gpu=True, model_type=args.model_type)

    y_starts = tile_starts(H, args.tile_size)
    x_starts = tile_starts(W, args.tile_size)

    total_tiles = len(y_starts) * len(x_starts)
    skipped_tiles = 0
    processed_tiles = 0
    global_offset = 0

    t0 = time.time()

    for yi, y0 in enumerate(y_starts):
        y1 = min(y0 + args.tile_size, H)

        for xi, x0 in enumerate(x_starts):
            x1 = min(x0 + args.tile_size, W)

            # expanded tile with overlap
            ey0, ey1, ex0, ex1 = clip_box(
                y0 - args.overlap,
                y1 + args.overlap,
                x0 - args.overlap,
                x1 + args.overlap,
                H,
                W,
            )

            tile = np.asarray(img[channel_index, ey0:ey1, ex0:ex1])

            if not is_informative(tile, args.foreground_threshold, args.min_foreground_fraction):
                skipped_tiles += 1
                continue

            # Cellpose eval
            masks, flows, styles = model.eval(
                tile,
                diameter=args.diameter,
                channels=[0, 0],
                batch_size=args.batch_size,
                flow_threshold=args.flow_threshold,
                cellprob_threshold=args.cellprob_threshold,
            )

            masks = np.asarray(masks, dtype=np.int32)

            # core region relative to expanded tile
            cy0 = y0 - ey0
            cy1 = cy0 + (y1 - y0)
            cx0 = x0 - ex0
            cx1 = cx0 + (x1 - x0)

            core_masks = masks[cy0:cy1, cx0:cx1]

            # global relabel
            core_masks, global_offset = relabel_sequential(core_masks, global_offset)

            # write only core region
            z_labels[y0:y1, x0:x1] = core_masks

            processed_tiles += 1
            log(
                f"[INFO] tile ({yi},{xi}) "
                f"y={y0}:{y1} x={x0}:{x1} "
                f"processed, current max label={global_offset}"
            )

    dt = time.time() - t0

    z_labels.attrs["total_tiles"] = int(total_tiles)
    z_labels.attrs["processed_tiles"] = int(processed_tiles)
    z_labels.attrs["skipped_tiles"] = int(skipped_tiles)
    z_labels.attrs["max_label"] = int(global_offset)
    z_labels.attrs["elapsed_sec"] = float(dt)

    log("\n[INFO] Segmentation done.")
    log(f"[INFO] Total tiles:     {total_tiles}")
    log(f"[INFO] Processed tiles: {processed_tiles}")
    log(f"[INFO] Skipped tiles:   {skipped_tiles}")
    log(f"[INFO] Max label:       {global_offset}")
    log(f"[INFO] Time:            {dt / 60:.2f} min")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
