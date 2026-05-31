#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import tifffile as tiff
import zarr


DEFAULT_CHANNEL_ORDER = ["DAPI", "CY3", "430", "Cy5"]

CHANNEL_ALIASES = {
    "DAPI": ["DAPI", "dapi"],
    "CY3": ["CY3", "Cy3", "cy3"],
    "430": ["430"],
    "Cy5": ["Cy5", "CY5", "cy5"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ROI-cropped multi-channel (C, Y, X) Zarr from TIFF files."
    )
    parser.add_argument(
        "--sample",
        type=str,
        required=True,
        help="Sample name under data/raw/, e.g. sample_001",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw"),
        help="Raw data root. Default: data/raw",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=Path("data/processed/zarr"),
        help="Processed zarr root. Default: data/processed/zarr",
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        default=DEFAULT_CHANNEL_ORDER,
        help=(
            "Ordered channel names to assemble into the output zarr. "
            f"Default: {' '.join(DEFAULT_CHANNEL_ORDER)}"
        ),
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=4096,
        help="Chunk size for Y/X. Default: 4096",
    )
    parser.add_argument(
        "--mask-channel",
        type=str,
        default="DAPI",
        help="Channel used for ROI detection. Default: DAPI",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=100,
        help="Threshold for ROI detection on mask channel. Default: 100",
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=256,
        help="Padding around ROI bounding box. Default: 256",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search TIFF files inside the sample folder.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing zarr if present.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only inspect and compute ROI; do not write zarr.",
    )
    parser.add_argument(
        "--strict-rgb-shell",
        action="store_true",
        help="Require RGB shell check to pass for all channels.",
    )
    return parser.parse_args()


def log(msg: str) -> None:
    print(msg, flush=True)


def list_tiffs(directory: Path, recursive: bool = False) -> list[Path]:
    patterns = ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]
    files: list[Path] = []
    for pat in patterns:
        files.extend(directory.rglob(pat) if recursive else directory.glob(pat))
    return sorted(set(files))


def channel_tokens(channel: str) -> list[str]:
    tokens = CHANNEL_ALIASES.get(channel)
    if tokens is not None:
        return tokens
    return [channel, channel.lower(), channel.upper()]


def score_candidate(path: Path, channel: str) -> tuple[int, int, int]:
    name = path.name
    aliases = channel_tokens(channel)
    hits = sum(tok in name for tok in aliases)
    return (-hits, len(name), len(str(path)))


def find_channel_file(files: list[Path], channel: str) -> Path:
    aliases = channel_tokens(channel)
    candidates = [p for p in files if any(tok in p.name for tok in aliases)]
    if not candidates:
        raise FileNotFoundError(f"Could not find TIFF for channel '{channel}'")
    candidates = sorted(candidates, key=lambda p: score_candidate(p, channel))
    if len(candidates) > 1:
        log(f"[WARN] Multiple candidates for {channel}, using first:")
        for p in candidates:
            log(f"       {p}")
    return candidates[0]


def inspect_tiff_basic(path: Path) -> dict:
    info: dict = {"path": path, "ok": False}
    try:
        with tiff.TiffFile(str(path)) as tif:
            series = tif.series[0]
            info["shape"] = series.shape
            info["dtype"] = str(series.dtype)

        store = tiff.imread(str(path), aszarr=True)
        arr = zarr.open(store, mode="r")

        y1 = min(64, arr.shape[0])
        x1 = min(64, arr.shape[1])
        if len(arr.shape) == 2:
            _ = np.asarray(arr[0:y1, 0:x1])
        elif len(arr.shape) == 3:
            c1 = min(3, arr.shape[2])
            _ = np.asarray(arr[0:y1, 0:x1, 0:c1])
        else:
            raise ValueError(f"Unsupported TIFF ndim: {arr.shape}")

        info["ok"] = True
    except Exception as e:
        info["error"] = repr(e)
    return info


def open_tiff_as_zarr_array(path: Path):
    store = tiff.imread(str(path), aszarr=True)
    return zarr.open(store, mode="r")


def validate_rgb_shell(arr, channel_name: str) -> tuple[bool, str]:
    y1 = min(256, arr.shape[0])
    x1 = min(256, arr.shape[1])
    patch = np.asarray(arr[0:y1, 0:x1, :])

    if patch.ndim != 3 or patch.shape[-1] != 3:
        return False, f"{channel_name}: expected shape (Y, X, 3), got patch shape {patch.shape}"

    rg = bool((patch[..., 0] == patch[..., 1]).all())
    rb = bool((patch[..., 0] == patch[..., 2]).all())
    gb = bool((patch[..., 1] == patch[..., 2]).all())
    return (rg and rb and gb), f"[CHECK] {channel_name}: R==G {rg}, R==B {rb}, G==B {gb}"


def compute_roi_bbox(arr, threshold: int, padding: int) -> tuple[int, int, int, int]:
    """
    arr: (Y, X, 3), use arr[..., 0] as signal channel
    """
    signal = np.asarray(arr[..., 0])
    mask = signal > threshold

    coords = np.where(mask)
    if len(coords[0]) == 0:
        raise ValueError("ROI mask is empty; threshold may be too high.")

    ymin = max(0, int(coords[0].min()) - padding)
    ymax = min(signal.shape[0], int(coords[0].max()) + 1 + padding)
    xmin = max(0, int(coords[1].min()) - padding)
    xmax = min(signal.shape[1], int(coords[1].max()) + 1 + padding)

    return ymin, ymax, xmin, xmax


def ensure_output_path(zarr_path: Path, overwrite: bool) -> None:
    if zarr_path.exists():
        if overwrite:
            log(f"[INFO] Removing existing output: {zarr_path}")
            shutil.rmtree(zarr_path)
        else:
            raise FileExistsError(
                f"Output already exists: {zarr_path}. Use --overwrite to replace it."
            )


def main() -> int:
    args = parse_args()
    channel_order = list(dict.fromkeys(args.channels))

    if not channel_order:
        raise ValueError("At least one channel must be provided via --channels.")
    if args.mask_channel not in channel_order:
        raise ValueError(
            f"mask-channel '{args.mask_channel}' is not present in --channels: {channel_order}"
        )

    sample_dir = (args.raw_root / args.sample).resolve()
    out_path = (args.processed_root / f"{args.sample}.zarr").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not sample_dir.exists():
        raise FileNotFoundError(f"Sample directory not found: {sample_dir}")

    log(f"[INFO] Sample: {args.sample}")
    log(f"[INFO] Input dir: {sample_dir}")
    log(f"[INFO] Output zarr: {out_path}")
    log(f"[INFO] Channel order: {channel_order}")

    all_tiffs = list_tiffs(sample_dir, recursive=args.recursive)
    if not all_tiffs:
        raise FileNotFoundError(f"No TIFF files found under: {sample_dir}")

    log(f"[INFO] Found {len(all_tiffs)} TIFF files")
    for p in all_tiffs:
        log(f"  - {p}")

    files: dict[str, Path] = {}
    missing_channels: list[str] = []
    for ch in channel_order:
        try:
            files[ch] = find_channel_file(all_tiffs, ch)
        except FileNotFoundError:
            missing_channels.append(ch)

    if missing_channels:
        log("\n[ERROR] Missing required channels:")
        for ch in missing_channels:
            log(f"  - {ch}")
        return 2

    log("\n[INFO] Matched input files:")
    for ch, path in files.items():
        log(f"  {ch:<4} -> {path}")

    log("\n[INFO] Checking TIFF integrity...")
    integrity_results = {ch: inspect_tiff_basic(path) for ch, path in files.items()}

    broken = [ch for ch, info in integrity_results.items() if not info["ok"]]
    for ch, info in integrity_results.items():
        if info["ok"]:
            log(f"  {ch:<4} OK    shape={info.get('shape')} dtype={info.get('dtype')}")
        else:
            log(f"  {ch:<4} FAIL  error={info.get('error')}")

    if broken:
        log("\n[ERROR] Broken TIFF files detected:")
        for ch in broken:
            log(f"  - {ch}: {files[ch]}")
        log("[ERROR] Aborting before assembly.")
        return 3

    log("\n[INFO] Opening TIFFs lazily...")
    arrays = {ch: open_tiff_as_zarr_array(path) for ch, path in files.items()}

    ref_shape = None
    ref_dtype = None

    for ch, arr in arrays.items():
        log(f"[INFO] {ch}: shape={arr.shape}, dtype={arr.dtype}")
        if len(arr.shape) != 3 or arr.shape[-1] != 3:
            raise ValueError(f"{ch}: expected shape (Y, X, 3), got {arr.shape}")

        if ref_shape is None:
            ref_shape = arr.shape
            ref_dtype = arr.dtype
        else:
            if arr.shape != ref_shape:
                raise ValueError(f"Shape mismatch: {ch} has {arr.shape}, expected {ref_shape}")
            if arr.dtype != ref_dtype:
                raise ValueError(f"Dtype mismatch: {ch} has {arr.dtype}, expected {ref_dtype}")

    log("\n[INFO] Checking RGB shell...")
    rgb_failures = []
    for ch, arr in arrays.items():
        ok, msg = validate_rgb_shell(arr, ch)
        log(msg)
        if not ok:
            rgb_failures.append(ch)

    if rgb_failures and args.strict_rgb_shell:
        log("\n[ERROR] RGB shell check failed:")
        for ch in rgb_failures:
            log(f"  - {ch}: {files[ch]}")
        return 4
    elif rgb_failures:
        log("\n[WARN] Some channels failed RGB shell check, continuing anyway.")

    # ROI detection on selected channel
    roi_channel = args.mask_channel
    log(f"\n[INFO] Computing ROI from channel: {roi_channel}")
    ymin, ymax, xmin, xmax = compute_roi_bbox(
        arrays[roi_channel],
        threshold=args.threshold,
        padding=args.padding,
    )

    Y0, X0, _ = ref_shape
    roi_h = ymax - ymin
    roi_w = xmax - xmin

    log(f"[INFO] Full shape:   (Y={Y0}, X={X0})")
    log(f"[INFO] ROI bbox:     y={ymin}:{ymax}, x={xmin}:{xmax}")
    log(f"[INFO] ROI shape:    (Y={roi_h}, X={roi_w})")

    if args.dry_run:
        log("\n[INFO] Dry run only. No zarr written.")
        return 0

    ensure_output_path(out_path, args.overwrite)

    chunk_y = args.chunk
    chunk_x = args.chunk

    log(f"\n[INFO] Creating output zarr: {out_path}")
    z_out = zarr.open(
        str(out_path),
        mode="w",
        shape=(len(channel_order), roi_h, roi_w),
        chunks=(1, chunk_y, chunk_x),
        dtype=np.uint8,
    )

    z_out.attrs["channel_names"] = channel_order
    z_out.attrs["axes"] = ["c", "y", "x"]
    z_out.attrs["source_sample"] = args.sample
    z_out.attrs["source_files"] = {ch: str(path) for ch, path in files.items()}
    z_out.attrs["roi_bbox"] = {
        "ymin": int(ymin),
        "ymax": int(ymax),
        "xmin": int(xmin),
        "xmax": int(xmax),
    }
    z_out.attrs["offset"] = {"x": int(xmin), "y": int(ymin)}
    z_out.attrs["mask_channel"] = roi_channel
    z_out.attrs["threshold"] = int(args.threshold)
    z_out.attrs["padding"] = int(args.padding)

    total_start = time.time()

    for c, ch_name in enumerate(channel_order):
        arr = arrays[ch_name]
        log(f"\n[INFO] ===== Writing channel {c}: {ch_name} =====")
        ch_start = time.time()

        for y0 in range(ymin, ymax, chunk_y):
            y1 = min(y0 + chunk_y, ymax)
            out_y0 = y0 - ymin
            out_y1 = y1 - ymin

            row_start = time.time()

            for x0 in range(xmin, xmax, chunk_x):
                x1 = min(x0 + chunk_x, xmax)
                out_x0 = x0 - xmin
                out_x1 = x1 - xmin

                tile = np.asarray(arr[y0:y1, x0:x1, 0], dtype=np.uint8)
                z_out[c, out_y0:out_y1, out_x0:out_x1] = tile

            row_dt = time.time() - row_start
            log(f"[INFO] {ch_name}: finished source y={y0}:{y1} in {row_dt:.2f}s")

        ch_dt = time.time() - ch_start
        log(f"[INFO] Done channel {ch_name} in {ch_dt / 60:.2f} min")

    total_dt = time.time() - total_start
    log("\n[INFO] Done.")
    log(f"[INFO] Output: {out_path}")
    log(f"[INFO] Total time: {total_dt / 60:.2f} min")

    # quick verification
    check_h = min(100, roi_h)
    check_w = min(100, roi_w)
    y0 = 0
    y1 = check_h
    x0 = 0
    x1 = check_w

    log("\n[INFO] Quick verification on ROI top-left patch:")
    for c, ch_name in enumerate(channel_order):
        src = np.asarray(arrays[ch_name][ymin:ymin+check_h, xmin:xmin+check_w, 0])
        dst = np.asarray(z_out[c, y0:y1, x0:x1])
        ok = np.array_equal(src, dst)
        log(f"  {ch_name:<4} -> {ok}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
