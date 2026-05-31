# Linux Server Guide

这份指南适合你把项目上传到 Linux 服务器后，重新生成目录、放入 TIFF、再运行完整流程。

## 1. 推荐目录结构

项目根目录建议长这样：

```text
project/
├─ configs/
│  └─ default.yaml
├─ data/
│  ├─ raw/
│  │  ├─ sample_001/
│  │  └─ sample_002/
│  └─ processed/
│     ├─ zarr/
│     ├─ labels/
│     ├─ tables/
│     └─ spatialdata/
├─ scripts/
│  ├─ build_zarr.py
│  ├─ build_multiscale.py
│  ├─ build_table.py
│  ├─ build_spatialdata.py
│  ├─ run_all.py
│  ├─ init_project.py
│  └─ seg/
│     └─ run_cellpose.py
├─ src/
├─ pixi.toml
├─ README.md
└─ run_pipeline_cli.ipynb
```

## 2. 上传并解压项目

如果你本地已经有打好的压缩包：

```bash
mkdir -p ~/mIHC_project
cd ~/mIHC_project
tar -xzf project_4or5ch.tar.gz
```

如果压缩包里本身已经包含一个项目根目录，就进入那个目录继续执行。

## 3. 自动生成目录结构

### 方法 A：直接用项目自带脚本

这个方法最适合以后复用。

```bash
cd ~/mIHC_project
pixi run init-project --samples sample_001 sample_002 --channels DAPI CY3 430 Cy5 FITC --mask-channel DAPI
```

说明：

- `--samples` 后面写你要创建的样本目录名。
- `--channels` 是默认写入 `configs/default.yaml` 的通道顺序。
- `--mask-channel` 是 ROI 检测通道，通常写 `DAPI`。
- 如果你想覆盖旧的 `README.md`、`default.yaml`、`run_pipeline.ipynb`，加 `--force`。

### 方法 B：纯 bash 生成空目录

如果你只想先建空目录，不改配置文件：

```bash
mkdir -p \
  configs \
  data/raw/sample_001 \
  data/raw/sample_002 \
  data/processed/zarr \
  data/processed/labels \
  data/processed/tables \
  data/processed/spatialdata \
  scripts/seg \
  src
```

### 方法 C：单独用 Python 建目录

如果你想在服务器上随手跑一个 Python 脚本：

```python
from pathlib import Path

root = Path(".")
samples = ["sample_001", "sample_002"]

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

for d in dirs:
    (root / d).mkdir(parents=True, exist_ok=True)

for sample in samples:
    (root / "data" / "raw" / sample).mkdir(parents=True, exist_ok=True)

print("Done.")
```

## 4. 放原始 TIFF

每个样本单独一个目录，例如：

```text
data/raw/sample_001/
├─ xxx_DAPI.tif
├─ xxx_CY3.tif
├─ xxx_430.tif
├─ xxx_Cy5.tif
└─ xxx_FITC.tif
```

注意：

- 通道匹配依赖文件名中的通道名。
- `--channels DAPI CY3 430 Cy5 FITC` 里的名字，最好和 TIFF 文件名中的关键字一致。
- 如果是 4 通道，就不要传第 5 个通道。

## 5. 安装环境

主环境：

```bash
cd ~/mIHC_project
pixi install
```

分割环境：

```bash
cd ~/mIHC_project/scripts/seg
pixi install
```

如果你需要 notebook：

```bash
cd ~/mIHC_project
pixi run register-kernel
cd scripts/seg
pixi run register-kernel
```

## 6. 如何指定 DAPI 通道

现在不需要自己数第几个通道，直接按名字指定。

### ROI 检测用 DAPI

```bash
--mask-channel DAPI
```

### Cellpose 分割用 DAPI

```bash
--seg-channel-name DAPI
```

如果以后你想改成别的通道，比如 `FITC`，直接把名字换掉就行。

## 7. 先分步跑

### 7.1 生成 zarr

4 通道：

```bash
pixi run build-zarr \
  --sample sample_001 \
  --channels DAPI CY3 430 Cy5 \
  --mask-channel DAPI \
  --recursive \
  --overwrite
```

5 通道：

```bash
pixi run build-zarr \
  --sample sample_001 \
  --channels DAPI CY3 430 Cy5 FITC \
  --mask-channel DAPI \
  --recursive \
  --overwrite
```

### 7.2 构建 multiscale

```bash
pixi run build-multiscale --sample sample_001 --overwrite
```

### 7.3 分割

```bash
cd ~/mIHC_project
pixi run -m scripts/seg run-cellpose \
  --sample sample_001 \
  --channel-name DAPI \
  --tile-size 2048 \
  --overlap 128 \
  --diameter 30 \
  --batch-size 32 \
  --overwrite
```

### 7.4 生成表格

```bash
pixi run build-table --sample sample_001 --overwrite
```

### 7.5 生成 SpatialData

```bash
pixi run build-spatialdata --sample sample_001 --overwrite
```

## 8. 一条命令全跑

4 通道示例：

```bash
pixi run run-all \
  --sample sample_001 \
  --channels DAPI CY3 430 Cy5 \
  --mask-channel DAPI \
  --seg-channel-name DAPI \
  --recursive \
  --overwrite
```

5 通道示例：

```bash
pixi run run-all \
  --sample sample_001 \
  --channels DAPI CY3 430 Cy5 FITC \
  --mask-channel DAPI \
  --seg-channel-name DAPI \
  --recursive \
  --overwrite
```

## 9. 用 notebook 跑

项目里已经带了：

- `run_pipeline_cli.ipynb`

你只需要改最上面的参数：

- `SAMPLE`
- `CHANNELS`
- `MASK_CHANNEL`
- `SEG_CHANNEL_NAME`

然后顺序运行下面单元格即可。

## 10. 常见建议

- 第一次上服务器时，先用 `build-zarr` 单独跑，确认通道匹配没问题。
- 如果 TIFF 不在样本目录的第一层，记得加 `--recursive`。
- 5 通道时，只是多写入一个通道；后面的表格和 SpatialData 会自动跟着读，不需要额外改代码。
- 如果 Cellpose 要用 DAPI，就写 `--channel-name DAPI`，不要再手工换成索引。
