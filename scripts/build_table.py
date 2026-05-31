#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import zarr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build per-cell table from image zarr and labels zarr."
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
        default=Path("data/processed"),
        help="Processed root. Default: data/processed",
    )
    parser.add_argument(
        "--image-name",
        type=str,
        default=None,
        help="Optional explicit image zarr filename. Default: {sample}.zarr",
    )
    parser.add_argument(
        "--labels-name",
        type=str,
        default=None,
        help="Optional explicit labels zarr filename. Default: {sample}_labels.zarr",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output table if it exists.",
    )
    return parser.parse_args()


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def open_level0_image(image_zarr_path: Path):
    """
    优先读取 multiscale group 的 level 0。
    否则回退到单数组 zarr。
    """
    try:
        root = zarr.open_group(str(image_zarr_path), mode="r")
        if "0" in root:
            return root["0"], root
    except Exception:
        pass

    arr = zarr.open_array(str(image_zarr_path), mode="r")
    return arr, None


def open_labels(labels_zarr_path: Path):
    return zarr.open_array(str(labels_zarr_path), mode="r")


def get_channel_names(image_arr, image_root) -> list[str]:
    candidates = []
    if image_root is not None:
        candidates.append(image_root.attrs.asdict())
    candidates.append(image_arr.attrs.asdict())

    for attrs in candidates:
        if "channel_names" in attrs:
            return list(attrs["channel_names"])

    c = image_arr.shape[0]
    return [f"ch_{i}" for i in range(c)]


def get_offset(image_arr, image_root) -> tuple[float, float]:
    candidates = []
    if image_root is not None:
        candidates.append(image_root.attrs.asdict())
    candidates.append(image_arr.attrs.asdict())

    for attrs in candidates:
        if "offset" in attrs:
            off = attrs["offset"]
            return float(off.get("x", 0)), float(off.get("y", 0))
        if "roi_bbox" in attrs:
            roi = attrs["roi_bbox"]
            return float(roi.get("xmin", 0)), float(roi.get("ymin", 0))

    return 0.0, 0.0


def main() -> int:
    args = parse_args()

    processed_root = args.processed_root.resolve()
    zarr_root = processed_root / "zarr"
    labels_root = processed_root / "labels"
    tables_root = processed_root / "tables"

    ensure_dir(zarr_root)
    ensure_dir(labels_root)
    ensure_dir(tables_root)

    image_name = args.image_name or f"{args.sample}.zarr"
    labels_name = args.labels_name or f"{args.sample}_labels.zarr"
    table_path = tables_root / f"{args.sample}_cells.parquet"

    image_zarr_path = zarr_root / image_name
    labels_zarr_path = labels_root / labels_name

    if not image_zarr_path.exists():
        raise FileNotFoundError(f"Image zarr not found: {image_zarr_path}")
    if not labels_zarr_path.exists():
        raise FileNotFoundError(f"Labels zarr not found: {labels_zarr_path}")

    if table_path.exists() and not args.overwrite:
        raise FileExistsError(f"Table already exists: {table_path}. Use --overwrite.")

    log(f"[INFO] Sample: {args.sample}")
    log(f"[INFO] Image zarr:  {image_zarr_path}")
    log(f"[INFO] Labels zarr: {labels_zarr_path}")
    log(f"[INFO] Output table: {table_path}")

    image_arr, image_root = open_level0_image(image_zarr_path)
    labels_arr = open_labels(labels_zarr_path)

    if len(image_arr.shape) != 3:
        raise ValueError(f"Expected image shape (C, Y, X), got {image_arr.shape}")
    if len(labels_arr.shape) != 2:
        raise ValueError(f"Expected labels shape (Y, X), got {labels_arr.shape}")

    C, Y, X = image_arr.shape
    if labels_arr.shape != (Y, X):
        raise ValueError(
            f"Shape mismatch: image={(Y, X)} labels={labels_arr.shape}"
        )

    channel_names = get_channel_names(image_arr, image_root)
    offset_x, offset_y = get_offset(image_arr, image_root)

    log(f"[INFO] Channel names: {channel_names}")
    log(f"[INFO] Offset: x={offset_x}, y={offset_y}")

    # ==============================================================
    # 核心重构：分块 Map-Reduce 榨取特征，免疫 OOM
    # ==============================================================
    log("[INFO] Initializing chunk-based Map-Reduce engine...")
    
    # 尝试从 Cellpose 生成的 zarr 中直接读取 max_label 设定初始容量
    max_label_attr = labels_arr.attrs.get("max_label", 0)
    current_capacity = int(max_label_attr) + 1 if max_label_attr > 0 else 100000

    # 全局状态累加器 (完全独立于图像大小，仅与细胞数量挂钩)
    global_area = np.zeros(current_capacity, dtype=np.int64)
    global_sum_y = np.zeros(current_capacity, dtype=np.float64)
    global_sum_x = np.zeros(current_capacity, dtype=np.float64)
    global_sum_c = np.zeros((C, current_capacity), dtype=np.float64)

    # 动态扩容函数 (应对 attrs 中没有 max_label 的 fallback 情况)
    def ensure_capacity(required_capacity: int):
        nonlocal global_area, global_sum_y, global_sum_x, global_sum_c, current_capacity
        if required_capacity > current_capacity:
            new_capacity = max(required_capacity, int(current_capacity * 1.5))
            pad_size = new_capacity - current_capacity
            global_area = np.pad(global_area, (0, pad_size))
            global_sum_y = np.pad(global_sum_y, (0, pad_size))
            global_sum_x = np.pad(global_sum_x, (0, pad_size))
            global_sum_c = np.pad(global_sum_c, ((0, 0), (0, pad_size)))
            current_capacity = new_capacity

    tile_size = 2048
    y_starts = list(range(0, Y, tile_size))
    x_starts = list(range(0, X, tile_size))
    total_tiles = len(y_starts) * len(x_starts)
    processed = 0

    log(f"[INFO] Processing {total_tiles} chunks...")

    for y0 in y_starts:
        y1 = min(y0 + tile_size, Y)
        for x0 in x_starts:
            x1 = min(x0 + tile_size, X)

            # 1. 加载当前小块到内存
            l_chunk = np.asarray(labels_arr[y0:y1, x0:x1])
            valid_mask = l_chunk > 0

            # 跳过纯背景区域
            if not valid_mask.any():
                processed += 1
                continue

            l_valid = l_chunk[valid_mask].astype(np.int32)
            chunk_max = int(l_valid.max())

            # 触发动态扩容
            if chunk_max >= current_capacity:
                ensure_capacity(chunk_max + 1)

            # 2. 计算形态学特征的中间态
            c_area = np.bincount(l_valid, minlength=chunk_max + 1)
            
            grid_y, grid_x = np.mgrid[y0:y1, x0:x1]
            y_valid = grid_y[valid_mask].astype(np.float64)
            x_valid = grid_x[valid_mask].astype(np.float64)
            
            c_sum_y = np.bincount(l_valid, weights=y_valid, minlength=chunk_max + 1)
            c_sum_x = np.bincount(l_valid, weights=x_valid, minlength=chunk_max + 1)

            # 聚合到全局累加器
            global_area[:chunk_max + 1] += c_area
            global_sum_y[:chunk_max + 1] += c_sum_y
            global_sum_x[:chunk_max + 1] += c_sum_x

            # 3. 榨取多通道表达量中间态
            for c_idx in range(C):
                i_chunk = np.asarray(image_arr[c_idx, y0:y1, x0:x1])
                i_valid = i_chunk[valid_mask].astype(np.float64)
                c_sum_i = np.bincount(l_valid, weights=i_valid, minlength=chunk_max + 1)
                global_sum_c[c_idx, :chunk_max + 1] += c_sum_i

            processed += 1
            if processed % 50 == 0 or processed == total_tiles:
                log(f"  ... processed {processed}/{total_tiles} chunks")

    log("[INFO] Map-Reduce completed. Finalizing table...")

    # ==============================================================
    # 数据落地：组装 DataFrame 并落盘
    # ==============================================================
    # 提取有效的实例 ID (严格过滤掉 0 号背景)
    valid_ids = np.where(global_area > 0)[0]
    valid_ids = valid_ids[valid_ids > 0]

    if len(valid_ids) == 0:
        raise ValueError("No labeled objects found after processing.")

    df = pd.DataFrame({"instance_id": valid_ids})
    df["area"] = global_area[valid_ids]
    
    # 归约：求均值并转换全局物理坐标
    df["centroid_y_local"] = global_sum_y[valid_ids] / df["area"]
    df["centroid_x_local"] = global_sum_x[valid_ids] / df["area"]
    df["centroid_x"] = df["centroid_x_local"] + offset_x
    df["centroid_y"] = df["centroid_y_local"] + offset_y
    df["region"] = "cells"

    # 归约：求各通道均值荧光
    for c_idx, ch_name in enumerate(channel_names):
        df[ch_name] = global_sum_c[c_idx, valid_ids] / df["area"]

    # 丢弃 local 坐标，保持表结构整洁
    df = df.drop(columns=["centroid_y_local", "centroid_x_local"])

    # Polars 极速落盘
    pl_df = pl.from_pandas(df)
    if table_path.exists():
        table_path.unlink()
    pl_df.write_parquet(table_path)

    log("[INFO] Done.")
    log(f"[INFO] Wrote table: {table_path}")
    log(f"[INFO] Total Cells quantified: {len(df)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())