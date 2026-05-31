#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import anndata as ad
import dask.array as da
import pandas as pd
import spatialdata as sd
import xarray as xr
import zarr
from spatialdata.models import Image2DModel, Labels2DModel, TableModel
from spatialdata.transformations import Translation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a SpatialData object from image zarr, labels zarr, and cell table."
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
        default="mIHC",
        help="SpatialData image element name. Default: mIHC",
    )
    parser.add_argument(
        "--labels-name",
        type=str,
        default="cells",
        help="SpatialData labels element name. Default: cells",
    )
    parser.add_argument(
        "--table-name",
        type=str,
        default="table",
        help="SpatialData table element name. Default: table",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output if present.",
    )
    return parser.parse_args()


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def open_level0_image(image_zarr_path: Path):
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


def main() -> int:
    args = parse_args()

    processed_root = args.processed_root.resolve()
    zarr_root = processed_root / "zarr"
    labels_root = processed_root / "labels"
    tables_root = processed_root / "tables"
    spatial_root = processed_root / "spatialdata"

    ensure_dir(zarr_root)
    ensure_dir(labels_root)
    ensure_dir(tables_root)
    ensure_dir(spatial_root)

    image_zarr_path = zarr_root / f"{args.sample}.zarr"
    labels_zarr_path = labels_root / f"{args.sample}_labels.zarr"
    table_path = tables_root / f"{args.sample}_cells.parquet"
    sdata_path = spatial_root / f"{args.sample}.zarr"

    if not image_zarr_path.exists():
        raise FileNotFoundError(f"Image zarr not found: {image_zarr_path}")
    if not labels_zarr_path.exists():
        raise FileNotFoundError(f"Labels zarr not found: {labels_zarr_path}")
    if not table_path.exists():
        raise FileNotFoundError(f"Cell table not found: {table_path}")

    if sdata_path.exists():
        if args.overwrite:
            shutil.rmtree(sdata_path)
        else:
            raise FileExistsError(f"SpatialData already exists: {sdata_path}. Use --overwrite.")

    log(f"[INFO] Sample: {args.sample}")
    log(f"[INFO] Image zarr:  {image_zarr_path}")
    log(f"[INFO] Labels zarr: {labels_zarr_path}")
    log(f"[INFO] Table:       {table_path}")
    log(f"[INFO] Output:      {sdata_path}")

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

    log(f"[INFO] Image shape: {image_arr.shape}")
    log(f"[INFO] Offset: x={offset_x}, y={offset_y}")
    log(f"[INFO] Channel names: {channel_names}")

    # -------------------------
    # lazy image
    # -------------------------
    image_dask = da.from_zarr(str(image_zarr_path), component="0")
    image_xr = xr.DataArray(
        image_dask,
        dims=("c", "y", "x"),
        coords={"c": channel_names},
    )

    image_element = Image2DModel.parse(
        image_xr,
        dims=("c", "y", "x"),
        transformations={
            "global": Translation([offset_y, offset_x], axes=("y", "x"))
        },
    )

    # -------------------------
    # lazy labels
    # -------------------------
    labels_dask = da.from_zarr(str(labels_zarr_path))
    labels_xr = xr.DataArray(
        labels_dask,
        dims=("y", "x"),
    )

    labels_element = Labels2DModel.parse(
        labels_xr,
        dims=("y", "x"),
        transformations={
            "global": Translation([offset_y, offset_x], axes=("y", "x"))
        },
    )

    # -------------------------
    # in-memory table
    # -------------------------
    df = pd.read_parquet(table_path)
    if "instance_id" not in df.columns:
        raise ValueError("Table must contain column 'instance_id'.")

    if "region" not in df.columns:
        df["region"] = args.labels_name

    meta_cols = {"instance_id", "region", "centroid_x", "centroid_y", "area"}
    feature_cols = [c for c in df.columns if c not in meta_cols]
    if not feature_cols:
        raise ValueError("No feature columns found in table.")

    adata = ad.AnnData(df[feature_cols].copy())
    adata.obs["instance_id"] = df["instance_id"].astype(int).values
    adata.obs["region"] = df["region"].astype(str).values

    for col in ["centroid_x", "centroid_y", "area"]:
        if col in df.columns:
            adata.obs[col] = df[col].values

    table_element = TableModel.parse(
        adata,
        region=args.labels_name,
        region_key="region",
        instance_key="instance_id",
    )

    # -------------------------
    # assemble
    # -------------------------
    sdata = sd.SpatialData(
        images={args.image_name: image_element},
        labels={args.labels_name: labels_element},
        tables={args.table_name: table_element},
        attrs={
            "sample": args.sample,
            "offset": {"x": offset_x, "y": offset_y},
            "source_image_zarr": str(image_zarr_path),
            "source_labels_zarr": str(labels_zarr_path),
            "source_table": str(table_path),
        },
    )

    log("[INFO] Writing SpatialData...")
    sdata.write(sdata_path, overwrite=True)

    log("[INFO] Done.")
    log(f"[INFO] SpatialData written to: {sdata_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())