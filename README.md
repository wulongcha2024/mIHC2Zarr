# mIHC2Zarr

Pipeline for converting 4-channel or 5-channel mIHC TIFF images into ROI-cropped Zarr, multiscale pyramids, Cellpose labels, per-cell tables, and SpatialData outputs.

## Features

- Supports both 4-channel and 5-channel input without code changes
- Builds ROI-cropped multi-channel Zarr from TIFF files
- Generates multiscale pyramids for visualization
- Runs tile-based Cellpose segmentation
- Exports per-cell tables and SpatialData packages
- Includes both CLI and notebook-based entry points

## Repository Layout

```text
.
|-- configs/
|   `-- default.yaml
|-- scripts/
|   |-- build_zarr.py
|   |-- build_multiscale.py
|   |-- build_table.py
|   |-- build_spatialdata.py
|   |-- init_project.py
|   |-- run_all.py
|   `-- seg/
|       `-- run_cellpose.py
|-- src/
|-- run_pipeline.ipynb
|-- run_pipeline_cli.ipynb
|-- SERVER_GUIDE.md
|-- pixi.toml
`-- pixi.lock
```

## Environment

The main environment is managed with [Pixi](https://pixi.sh/).

```bash
pixi install
```

The segmentation sub-environment also needs its own install:

```bash
cd scripts/seg
pixi install
cd ../..
```

## Expected Data Layout

Create sample folders under `data/raw/`:

```text
data/
|-- raw/
|   `-- sample_001/
|       |-- xxx_DAPI.tif
|       |-- xxx_CY3.tif
|       |-- xxx_430.tif
|       |-- xxx_Cy5.tif
|       `-- xxx_FITC.tif
`-- processed/
    |-- zarr/
    |-- labels/
    |-- tables/
    `-- spatialdata/
```

You can scaffold the folders with:

```bash
pixi run init-project --samples sample_001 --channels DAPI CY3 430 Cy5 FITC --mask-channel DAPI
```

## Main Commands

Build ROI-cropped Zarr:

```bash
pixi run build-zarr --sample sample_001 --channels DAPI CY3 430 Cy5 FITC --mask-channel DAPI --recursive --overwrite
```

Build multiscale output:

```bash
pixi run build-multiscale --sample sample_001 --overwrite
```

Run Cellpose segmentation:

```bash
pixi run -m scripts/seg run-cellpose --sample sample_001 --channel-name DAPI --tile-size 2048 --overlap 128 --diameter 30 --batch-size 32 --overwrite
```

Run the full pipeline:

```bash
pixi run run-all --sample sample_001 --channels DAPI CY3 430 Cy5 FITC --mask-channel DAPI --seg-channel-name DAPI --recursive --overwrite
```

## 4-Channel and 5-Channel Usage

- For 4-channel data, use: `DAPI CY3 430 Cy5`
- For 5-channel data, add the fifth channel name, for example: `DAPI CY3 430 Cy5 FITC`
- `--mask-channel` controls ROI detection
- `--seg-channel-name` controls which channel is passed to Cellpose

## Notes

- `run_pipeline_cli.ipynb` provides a parameterized notebook runner
- `SERVER_GUIDE.md` includes Linux server setup and execution notes
- Output data under `data/processed/` is intentionally not tracked by git
