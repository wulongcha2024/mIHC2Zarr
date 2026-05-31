#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import zarr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a self-contained multiscale Zarr pyramid with level 0 preserved."
    )
    parser.add_argument(
        "--sample",
        type=str,
        required=True,
        help="Sample name, e.g. sample_001",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path("data/processed/zarr"),
        help="Processed zarr root. Default: data/processed/zarr",
    )
    parser.add_argument(
        "--levels",
        type=int,
        default=5,
        help="Total number of levels including level 0. Default: 5",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=4096,
        help="Chunk size for pyramid levels in Y/X. Default: 4096",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing multiscale zarr if needed.",
    )
    return parser.parse_args()


def log(msg: str) -> None:
    print(msg, flush=True)


def downsample2_mean_uint8(tile: np.ndarray) -> np.ndarray:
    """
    Downsample a 2D uint8 tile by factor 2 using 2x2 mean.
    Output is uint8.
    """
    h, w = tile.shape
    h2 = h // 2
    w2 = w // 2
    tile = tile[: h2 * 2, : w2 * 2]

    out = (
        tile[0::2, 0::2].astype(np.uint16)
        + tile[0::2, 1::2].astype(np.uint16)
        + tile[1::2, 0::2].astype(np.uint16)
        + tile[1::2, 1::2].astype(np.uint16)
    ) // 4

    return out.astype(np.uint8)


def is_multiscale_group(path: Path) -> bool:
    try:
        root = zarr.open_group(str(path), mode="r")
        return "0" in root
    except Exception:
        return False


def open_level0_array(path: Path):
    """
    兼容两种输入：
    1. 旧版单数组 zarr: sample_001.zarr 直接是 (C,Y,X)
    2. 新版 multiscale group: sample_001.zarr/0 是 level 0
    """
    if is_multiscale_group(path):
        root = zarr.open_group(str(path), mode="r")
        return root["0"], root
    else:
        arr = zarr.open(str(path), mode="r")
        return arr, None


def copy_level0(src_arr, dst_root, chunk_y: int, chunk_x: int):
    C, Y, X = src_arr.shape
    dst0 = dst_root.create_array(
        name="0",
        shape=(C, Y, X),
        chunks=(1, min(chunk_y, Y), min(chunk_x, X)),
        dtype=src_arr.dtype,
    )

    for k, v in getattr(src_arr, "attrs", {}).items():
        dst0.attrs[k] = v
    dst0.attrs["axes"] = ["c", "y", "x"]
    dst0.attrs["scale_factor"] = 1

    for c in range(C):
        log(f"[INFO] Copying level 0 channel {c}")
        for y0 in range(0, Y, chunk_y):
            y1 = min(y0 + chunk_y, Y)
            for x0 in range(0, X, chunk_x):
                x1 = min(x0 + chunk_x, X)
                dst0[c, y0:y1, x0:x1] = src_arr[c, y0:y1, x0:x1]

    return dst0


def write_root_attrs(dst_root, src_arr, levels: int):
    # 尽量继承 level 0 attrs
    for k, v in getattr(src_arr, "attrs", {}).items():
        dst_root.attrs[k] = v

    dst_root.attrs["axes"] = ["c", "y", "x"]
    dst_root.attrs["multiscale_levels"] = list(range(levels))
    dst_root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "datasets": [{"path": str(i)} for i in range(levels)],
            "axes": [
                {"name": "c", "type": "channel"},
                {"name": "y", "type": "space"},
                {"name": "x", "type": "space"},
            ],
        }
    ]


def main() -> int:
    args = parse_args()

    zarr_path = (args.processed_root / f"{args.sample}.zarr").resolve()
    tmp_path = zarr_path.with_name(f"{zarr_path.name}.__tmp_multiscale__")

    if not zarr_path.exists():
        raise FileNotFoundError(f"Input zarr not found: {zarr_path}")

    if tmp_path.exists():
        shutil.rmtree(tmp_path)

    src_level0, src_root = open_level0_array(zarr_path)

    if len(src_level0.shape) != 3:
        raise ValueError(f"Expected level 0 shape (C, Y, X), got {src_level0.shape}")

    C, Y0, X0 = src_level0.shape
    chunk_y = args.chunk
    chunk_x = args.chunk

    log(f"[INFO] Sample: {args.sample}")
    log(f"[INFO] Input zarr: {zarr_path}")
    log(f"[INFO] Level 0 shape: {src_level0.shape}")
    log(f"[INFO] Level 0 dtype: {src_level0.dtype}")

    if args.levels < 1:
        raise ValueError("--levels must be >= 1")

    log(f"[INFO] Creating temporary multiscale zarr: {tmp_path}")
    dst_root = zarr.open_group(str(tmp_path), mode="w")

    total_start = time.time()

    # 复制 level 0
    log("\n[INFO] ===== Building level 0 =====")
    lvl0_start = time.time()
    prev = copy_level0(src_level0, dst_root, chunk_y, chunk_x)
    lvl0_dt = time.time() - lvl0_start
    log(f"[INFO] Level 0 done in {lvl0_dt / 60:.2f} min")

    # 写 root attrs
    write_root_attrs(dst_root, src_level0, args.levels)

    # 生成后续 levels
    for level in range(1, args.levels):
        log(f"\n[INFO] ===== Building level {level} =====")
        lvl_start = time.time()

        C_prev, Y_prev, X_prev = prev.shape
        Y_new = Y_prev // 2
        X_new = X_prev // 2

        if Y_new < 1 or X_new < 1:
            log(f"[WARN] Stopping at level {level}; next shape would be too small.")
            break

        curr = dst_root.create_array(
            name=str(level),
            shape=(C_prev, Y_new, X_new),
            chunks=(1, min(chunk_y, Y_new), min(chunk_x, X_new)),
            dtype=np.uint8,
        )
        curr.attrs["axes"] = ["c", "y", "x"]
        curr.attrs["downsample_from"] = str(level - 1)
        curr.attrs["scale_factor"] = 2 ** level

        for c in range(C_prev):
            ch_start = time.time()
            log(f"[INFO]   channel {c}")

            for y0 in range(0, Y_new, chunk_y):
                y1 = min(y0 + chunk_y, Y_new)
                src_y0 = y0 * 2
                src_y1 = y1 * 2

                for x0 in range(0, X_new, chunk_x):
                    x1 = min(x0 + chunk_x, X_new)
                    src_x0 = x0 * 2
                    src_x1 = x1 * 2

                    src_tile = np.asarray(prev[c, src_y0:src_y1, src_x0:src_x1])
                    dst_tile = downsample2_mean_uint8(src_tile)
                    curr[c, y0:y1, x0:x1] = dst_tile

            ch_dt = time.time() - ch_start
            log(f"[INFO]   done channel {c} in {ch_dt / 60:.2f} min")

        lvl_dt = time.time() - lvl_start
        log(f"[INFO] Level {level} done in {lvl_dt / 60:.2f} min")
        log(f"[INFO] Level {level} shape:  {curr.shape}")
        log(f"[INFO] Level {level} chunks: {curr.chunks}")

        prev = curr

    total_dt = time.time() - total_start

    log("\n[INFO] Final pyramid:")
    for k in sorted(dst_root.array_keys(), key=int):
        arr = dst_root[k]
        log(f"  {k} -> {arr.shape} {arr.chunks} {arr.dtype}")

    # 原地替换
    backup_path = zarr_path.with_name(f"{zarr_path.name}.__bak__")
    if backup_path.exists():
        shutil.rmtree(backup_path)

    log(f"\n[INFO] Replacing original zarr with multiscale version")
    zarr_path.rename(backup_path)
    tmp_path.rename(zarr_path)
    shutil.rmtree(backup_path)

    log(f"[INFO] Done: {zarr_path}")
    log(f"[INFO] Total time: {total_dt / 60:.2f} min")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())