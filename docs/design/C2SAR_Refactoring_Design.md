# C2SAR 重构设计文档

> **版本**: v1.3  
> **日期**: 2026-04-13  
> **状态**: 草案  
> **参考**: ISCE3 架构 (`/home/ysdong/Software/isce/isce3`)  
> **v1.1 变更**: 新增 §5.8 ISCE3→OpenCL 具体移植方案、§6.3 OpenCL kernel 源码设计、§6.4 Numba CPU 镜像实现、§16 Phase 4 细化路线图  
> **v1.2 变更**: 新增 §11 轨道质量与多普勒一致性模块、§12 YAML Schema v2、§13 时序InSAR与缺失功能模块、§14 GUI/Web界面与Docker部署方案；扩展路线图至 Phase 1-8；更新附录 B/C  
> **v1.3 变更**: 显著增强 §13 时序InSAR设计（详细MintPy/LiCSBAS/StaMPS/FRInGE流程、EMI/EVD相位链接、相位闭合解缠误差修正）；新增 §15 数据管理与文件I/O（VRT虚拟镶嵌、压缩包直接读取、DEM/Orbit缓存）；新增 Phase 1.5（数据I/O基础设施）；新增 §5.9 Apple Silicon支持与后端灵活切换（OpenCL/Numba CPU无缝切换）；更新附录 B/C；版本升至 v1.3

---

## 1. 设计目标

### 1.1 核心目标

1. **多卫星支持**：通过 Sensor Adapter 模式，统一支持 Sentinel-1、LuTan-1、天仪（DJ-1）等卫星数据，新增卫星只需实现一个 adapter 类
2. **计算后端可切换**：同一算法支持 CPU（NumPy/Numba）和 GPU（PyOpenCL）两种后端，运行时自动检测或手动指定
3. **消除代码重复**：将 `OrbitInterpolator`、坐标转换、辅助函数等提取到唯一来源模块
4. **正式包化**：支持 `pip install -e .`，消除 `sys.path.insert` hack
5. **可组合 Pipeline**：步骤可独立运行、可跳过、可组合，支持断点续处理

### 1.2 设计原则

| 原则 | 说明 |
|------|------|
| **参考 ISCE3，不照搬 ISCE3** | ISCE3 用 C++ 做核心计算 + pybind11 暴露给 Python；C2SAR 用 Python 做编排 + Numba/PyOpenCL 做加速。借鉴其 workflow/RunConfig/Product 分层，不引入 pyre 等重型框架 |
| **渐进式重构** | 每个 Phase 可独立交付，不破坏现有功能 |
| **数据模型优先** | 先统一数据模型（SARMetadata dataclass），再改编排逻辑 |
| **最小 API 面** | 对外暴露简洁的类/函数接口，内部实现可替换 |

### 1.3 ISCE3 借鉴点摘要

| ISCE3 模式 | C2SAR 对应设计 |
|------------|---------------|
| `Base → GenericProduct → SLCBase → RSLC` 产品读取层次 | `SensorAdapter(ABC) → Sentinel1Adapter / LuTanAdapter / DJ1Adapter` |
| `RunConfig` + YAML schema 校验 | `PipelineConfig` dataclass + YAML 加载/校验 |
| `insar.py` workflow 编排（`run_steps` dict 控制步骤） | `Pipeline` 类 + `Step` 注册机制 |
| `isce3.geometry.Geo2Rdr` / `isce3.cuda.geometry.Geo2Rdr` CPU/GPU 分离 | `ComputeBackend` 协议 + `NumpyBackend` / `OpenCLBackend` |
| `isce3.core.Orbit` 统一轨道类 | `c2sar.core.Orbit` dataclass + 插值方法 |
| `isce3.io.Raster` GDAL 封装 | `c2sar.io.Raster` 轻量 GDAL 封装 |
| `isce3.core.gpu_check.use_gpu()` 运行时 GPU 检测 | `c2sar.backend.select_backend()` |

---

## 2. 目标包结构

```
c2sar/
├── pyproject.toml                    # 包配置（PEP 621）
├── README.md
├── c2sar/
│   ├── __init__.py                   # 版本号、顶层导出
│   ├── constants.py                  # 物理常数（C_LIGHT, WGS84 等）
│   ├── exceptions.py                 # 自定义异常层次
│   ├── log.py                        # 统一 logging 配置
│   │
│   ├── core/                         # 核心数据结构与算法（无卫星特定逻辑）
│   │   ├── __init__.py
│   │   ├── orbit.py                  # Orbit dataclass + OrbitInterpolator（唯一来源）
│   │   ├── coordinates.py            # LLH↔ECEF、geodetic 变换
│   │   ├── ellipsoid.py              # Ellipsoid (WGS84) 参数与方法
│   │   ├── lut.py                    # LUT1d / LUT2d 插值表
│   │   ├── radar_grid.py             # RadarGridParameters dataclass
│   │   └── types.py                  # 通用类型定义（SARMetadata, SLCProduct 等）
│   │
│   ├── backend/                      # 计算后端抽象层
│   │   ├── __init__.py               # select_backend() 入口
│   │   ├── protocol.py               # ComputeBackend Protocol 定义
│   │   ├── numpy_backend.py          # CPU 后端：NumPy + Numba
│   │   └── opencl_backend.py         # GPU 后端：PyOpenCL
│   │
│   ├── geometry/                     # 几何计算模块
│   │   ├── __init__.py
│   │   ├── geo2rdr.py                # Geo2Rdr 类（参考 ISCE3 Geo2rdr 接口）
│   │   ├── rdr2geo.py                # Rdr2Geo 类
│   │   ├── dem.py                    # DEMInterpolator
│   │   ├── baseline.py               # 基线计算
│   │   └── shadow_layover.py         # 阴影/叠掩分析
│   │
│   ├── sensors/                      # 卫星 Sensor Adapter 层
│   │   ├── __init__.py
│   │   ├── base.py                   # SensorAdapter ABC + SLCProduct dataclass
│   │   ├── registry.py               # 传感器自动发现/注册
│   │   ├── sentinel1/
│   │   │   ├── __init__.py
│   │   │   ├── adapter.py            # Sentinel1Adapter(SensorAdapter)
│   │   │   ├── orbit_download.py     # 精密轨道下载
│   │   │   ├── burst.py              # burst 匹配/拼接
│   │   │   └── tops.py               # TOPS ESD、deramping
│   │   ├── lutan/
│   │   │   ├── __init__.py
│   │   │   └── adapter.py            # LuTanAdapter(SensorAdapter)
│   │   └── dj1/
│   │       ├── __init__.py
│   │       └── adapter.py            # DJ1Adapter(SensorAdapter)
│   │
│   ├── registration/                 # 配准模块（基本保持现有结构，提取公共部分）
│   │   ├── __init__.py
│   │   ├── pipeline.py               # 配准流程编排
│   │   ├── coarse.py                 # FFT 粗配准
│   │   ├── fine.py                   # 网格化精配准
│   │   ├── esd.py                    # TOPS ESD 配准
│   │   ├── offset.py                 # 偏移估计与拟合
│   │   ├── resample.py               # sinc/kaiser 重采样
│   │   └── quality.py                # 配准质量评估
│   │
│   ├── interferometry/               # 干涉处理模块
│   │   ├── __init__.py
│   │   ├── interferogram.py          # 干涉图生成（InterferogramGenerator）
│   │   ├── coherence.py              # 相干性计算（CoherenceCalculator）
│   │   ├── filter.py                 # 滤波（Goldstein 等）
│   │   ├── topo_phase.py             # 地形相位移除
│   │   └── unwrap.py                 # 解缠封装（snaphu/icu）
│   │
│   ├── geocoding/                    # 地理编码模块
│   │   ├── __init__.py
│   │   ├── forward.py                # SAR → 经纬度 (sar2ll)
│   │   └── inverse.py                # 经纬度 → SAR (ll2sar)
│   │
│   ├── io/                           # I/O 抽象层
│   │   ├── __init__.py
│   │   ├── raster.py                 # Raster 类（GDAL 轻量封装）
│   │   ├── dem_fetcher.py            # DEM 下载/裁剪/重投影
│   │   └── product_writer.py         # 输出产品写入器
│   │
│   ├── pipeline/                     # Pipeline 编排层
│   │   ├── __init__.py
│   │   ├── config.py                 # PipelineConfig dataclass + YAML I/O
│   │   ├── runner.py                 # Pipeline runner（步骤注册、条件执行）
│   │   └── steps.py                  # 各处理步骤的 Step 包装
│   │
│   └── cli/                          # 命令行入口
│       ├── __init__.py
│       └── main.py                   # c2sar CLI（click/argparse）
│
├── tests/                            # 测试
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_orbit.py
│   │   ├── test_coordinates.py
│   │   ├── test_radar_grid.py
│   │   ├── test_geo2rdr.py
│   │   ├── test_coherence.py
│   │   └── test_backend.py
│   └── integration/
│       ├── test_pipeline_stripmap.py
│       └── test_pipeline_tops.py
│
└── docs/
    └── design/
        └── C2SAR_Refactoring_Design.md   # 本文档
```

---

## 3. 核心数据模型

### 3.1 SARMetadata — 统一元数据 dataclass

**问题**：当前各 sensor processor 输出的 YAML dict 字段名不统一（`range_spacing` vs `range_pixel_spacing`，`top_left` vs `upper_left`）。

**方案**：定义强类型 dataclass 作为所有内部传递的唯一数据模型。

```python
# c2sar/core/types.py
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class StateVector:
    """单个轨道状态向量。"""
    time: datetime
    position: np.ndarray   # [x, y, z] ECEF, meters
    velocity: np.ndarray   # [vx, vy, vz] ECEF, m/s


@dataclass
class OrbitData:
    """轨道数据集合。"""
    state_vectors: list[StateVector]
    reference_epoch: datetime
    interp_method: str = "hermite"  # "hermite" | "legendre"
    orbit_type: str = ""            # "precise" | "restituted" | ""


@dataclass(frozen=True)
class BoundingBox:
    """地理边界框。"""
    north: float  # 纬度 (度)
    south: float
    east: float   # 经度 (度)
    west: float


@dataclass(frozen=True)
class RadarParameters:
    """雷达系统参数。"""
    wavelength: float          # 米
    prf: float                 # Hz
    range_sampling_rate: float # Hz
    near_range: float          # 米 (斜距)
    range_pixel_spacing: float # 米
    azimuth_pixel_spacing: float # 米
    chirp_bandwidth: float     # Hz
    pulse_duration: float      # 秒
    look_direction: str        # "right" | "left"


@dataclass(frozen=True)
class ImageParameters:
    """影像尺寸参数。"""
    n_lines: int               # 行数 (方位向)
    n_samples: int             # 列数 (距离向)
    data_type: str             # "complex64" | "float32" 等
    byte_order: str = "little" # "little" | "big"


@dataclass
class SARMetadata:
    """
    统一 SAR 元数据模型 — 所有 sensor adapter 输出此结构。

    对应 ISCE3 的 Product/RadarGridParameters 概念，但更轻量。
    """
    # 标识
    satellite: str                     # "Sentinel-1A" | "LuTan-1" | "DJ-1" 等
    sensor_mode: str                   # "IW" | "SM" | "Stripmap" | "TOPS" 等
    polarization: str                  # "VV" | "HH" | "VV+VH" 等
    product_type: str                  # "SLC" | "RAW" 等
    orbit_direction: str               # "ascending" | "descending"

    # 时间
    first_line_utc: datetime
    last_line_utc: datetime

    # 雷达参数
    radar: RadarParameters

    # 影像参数
    image: ImageParameters

    # 轨道
    orbit: OrbitData

    # 地理范围
    bbox: BoundingBox

    # Sentinel-1 TOPS 特有（可选）
    burst_info: Optional[list[BurstInfo]] = None
    swath_id: Optional[str] = None      # "IW1" | "IW2" | "IW3"

    # 扩展字段（传感器特有参数，不在核心 schema 中）
    extra: dict = field(default_factory=dict)

    # ---- 兼容性方法 ----
    def to_yaml_dict(self) -> dict:
        """导出为与现有 YAML 格式兼容的 dict。"""
        ...

    @classmethod
    def from_yaml_dict(cls, d: dict) -> SARMetadata:
        """从现有 YAML dict 导入（兼容旧格式字段名）。"""
        ...


@dataclass(frozen=True)
class BurstInfo:
    """Sentinel-1 TOPS burst 描述。"""
    burst_index: int
    first_line: int
    last_line: int
    first_sample: int
    last_sample: int
    azimuth_time_start: datetime
    azimuth_time_end: datetime
    doppler_centroid: Optional[float] = None
    azimuth_fm_rate: Optional[float] = None


@dataclass
class SLCProduct:
    """
    一个完整的 SLC 产品引用。

    类比 ISCE3 的 RSLC reader：包含元数据 + 数据访问路径。
    """
    metadata: SARMetadata
    data_path: str             # SLC 数据文件路径 (.bin / .tif / .h5)
    yaml_path: Optional[str] = None  # 元数据 YAML 路径
    orbit_file: Optional[str] = None # 外部精密轨道文件路径

    def load_data(self, backend: str = "numpy") -> np.ndarray:
        """加载 SLC 数据到内存。"""
        ...

    def load_data_block(self, line_start: int, line_end: int,
                        sample_start: int, sample_end: int) -> np.ndarray:
        """按块加载 SLC 数据（大场景分块处理）。"""
        ...
```

### 3.2 RadarGridParameters — 雷达网格

```python
# c2sar/core/radar_grid.py
@dataclass(frozen=True)
class RadarGridParameters:
    """
    雷达影像网格参数。

    对应 ISCE3 的 isce3::product::RadarGridParameters。
    定义了 SAR 影像中每个像素与雷达时间/距离的映射关系。
    """
    sensing_start: float       # 首行方位时间 (秒, 相对 reference_epoch)
    wavelength: float          # 雷达波长 (米)
    prf: float                 # 脉冲重复频率 (Hz)
    starting_range: float      # 首列斜距 (米)
    range_pixel_spacing: float # 距离向像素间距 (米)
    n_lines: int               # 方位向行数
    n_samples: int             # 距离向列数
    look_side: str             # "left" | "right"

    @property
    def azimuth_time_interval(self) -> float:
        return 1.0 / self.prf

    @property
    def end_range(self) -> float:
        return self.starting_range + (self.n_samples - 1) * self.range_pixel_spacing

    @property
    def mid_range(self) -> float:
        return self.starting_range + (self.n_samples / 2) * self.range_pixel_spacing

    def slant_range(self, sample: int) -> float:
        """返回第 sample 列的斜距。"""
        return self.starting_range + sample * self.range_pixel_spacing

    def azimuth_time(self, line: int) -> float:
        """返回第 line 行的方位时间。"""
        return self.sensing_start + line * self.azimuth_time_interval
```

---

## 4. Sensor Adapter 层

### 4.1 设计思路

**参考 ISCE3**：ISCE3 用 `Base → GenericProduct → SLCBase → RSLC` 的层次来读取 NISAR HDF5 产品。但 ISCE3 是单卫星（NISAR）设计，不存在真正的"多卫星 adapter"。

**C2SAR 差异**：C2SAR 需要支持多种卫星，每种卫星的原始数据格式完全不同（Sentinel-1 = SAFE/ZIP + TIFF，LuTan-1 = meta.xml + HDF5，DJ-1 = XML + TIFF）。因此采用 **Adapter 模式**，而非 ISCE3 的继承层次。

### 4.2 SensorAdapter ABC

```python
# c2sar/sensors/base.py
from abc import ABC, abstractmethod
from c2sar.core.types import SARMetadata, SLCProduct


class SensorAdapter(ABC):
    """
    传感器适配器抽象基类。

    每个卫星实现一个子类，负责：
    1. 解析原始数据格式 → 统一的 SARMetadata
    2. 提供 SLC 数据访问路径
    3. 处理传感器特有的预处理（如 S1 轨道下载、burst 拆分）

    新增卫星只需继承此类并实现抽象方法。
    """

    @abstractmethod
    def parse_product(self, input_path: str, **kwargs) -> SLCProduct:
        """
        解析输入数据，返回统一的 SLCProduct。

        Parameters
        ----------
        input_path : str
            输入数据路径（目录 or 文件，取决于卫星格式）

        Returns
        -------
        SLCProduct
            包含统一 SARMetadata + 数据访问路径的产品对象
        """
        ...

    @abstractmethod
    def sensor_name(self) -> str:
        """返回传感器标识，如 'sentinel1', 'lutan1', 'dj1'。"""
        ...

    @abstractmethod
    def supported_modes(self) -> list[str]:
        """返回支持的工作模式，如 ['IW', 'EW', 'SM'] for Sentinel-1。"""
        ...

    def requires_external_orbit(self) -> bool:
        """是否需要外部精密轨道文件（默认 False）。"""
        return False

    def download_orbit(self, product: SLCProduct, output_dir: str) -> str:
        """下载精密轨道文件（仅 requires_external_orbit=True 时有效）。"""
        raise NotImplementedError(
            f"{self.sensor_name()} does not support orbit download"
        )

    def preprocess(self, product: SLCProduct, **kwargs) -> SLCProduct:
        """
        传感器特有的预处理步骤。

        默认实现为 no-op。子类可覆盖以执行：
        - Sentinel-1: burst 拆分、deramping
        - LuTan-1: 特定的辐射校正
        """
        return product
```

### 4.3 Sentinel-1 Adapter 示例

```python
# c2sar/sensors/sentinel1/adapter.py
from c2sar.sensors.base import SensorAdapter
from c2sar.core.types import SARMetadata, SLCProduct, BurstInfo

class Sentinel1Adapter(SensorAdapter):
    """Sentinel-1 IW/SM SLC 数据适配器。"""

    def sensor_name(self) -> str:
        return "sentinel1"

    def supported_modes(self) -> list[str]:
        return ["IW", "EW", "SM"]

    def requires_external_orbit(self) -> bool:
        return True  # S1 需要精密轨道

    def parse_product(self, input_path: str, **kwargs) -> SLCProduct:
        """
        解析 Sentinel-1 SAFE 目录或 ZIP 文件。

        从 manifest.safe + annotation XML 中提取元数据，
        输出统一的 SARMetadata。
        """
        # 1. 解析 manifest.safe → 基本卫星参数
        # 2. 解析 annotation XML → 雷达参数、burst 信息
        # 3. 解析 calibration XML → 校准参数（放入 extra）
        # 4. 读取 noise XML → 噪声参数（放入 extra）
        # 5. 构建 SARMetadata（含 burst_info 和 swath_id）
        # 6. 返回 SLCProduct
        ...

    def download_orbit(self, product: SLCProduct, output_dir: str) -> str:
        """从 ESA GNSS Hub 下载精密轨道文件。"""
        from c2sar.sensors.sentinel1.orbit_download import fetch_precise_orbit
        return fetch_precise_orbit(
            satellite=product.metadata.satellite,
            sensing_start=product.metadata.first_line_utc,
            output_dir=output_dir,
        )

    def preprocess(self, product: SLCProduct, **kwargs) -> SLCProduct:
        """Sentinel-1 TOPS 预处理：burst 拆分 + deramping。"""
        if product.metadata.sensor_mode in ("IW", "EW"):
            from c2sar.sensors.sentinel1.tops import deramp_bursts
            return deramp_bursts(product, **kwargs)
        return product
```

### 4.4 传感器注册机制

```python
# c2sar/sensors/registry.py
from typing import Type
from c2sar.sensors.base import SensorAdapter

_REGISTRY: dict[str, Type[SensorAdapter]] = {}


def register_sensor(name: str):
    """装饰器：注册传感器适配器。"""
    def decorator(cls: Type[SensorAdapter]):
        _REGISTRY[name] = cls
        return cls
    return decorator


def get_adapter(name: str) -> SensorAdapter:
    """按名称获取传感器适配器实例。"""
    if name not in _REGISTRY:
        available = ", ".join(_REGISTRY.keys())
        raise ValueError(f"Unknown sensor '{name}'. Available: {available}")
    return _REGISTRY[name]()


def list_sensors() -> list[str]:
    """列出所有已注册的传感器。"""
    return list(_REGISTRY.keys())


# 各 adapter 模块中使用装饰器注册：
# @register_sensor("sentinel1")
# class Sentinel1Adapter(SensorAdapter): ...
```

---

## 5. 计算后端抽象层

### 5.1 设计思路

#### 5.1.1 ISCE3 的实际 CPU/GPU 架构（源码分析）

ISCE3 的 geo2rdr 并非 CPU/GPU 两套独立实现，而是一套 **共享核心算法 + 双壳调度** 的架构：

```
ISCE3 实际文件结构：
├── geometry/detail/Geo2Rdr.h       ← 声明，带 CUDA_HOSTDEV 宏
├── geometry/detail/Geo2Rdr.icc     ← ★ 核心算法（C++ 模板），CPU/CUDA 共用
├── geometry/Geo2rdr.cpp            ← CPU 外壳：分块 + #pragma omp parallel
├── cuda/geometry/gpuGeo2rdr.cu     ← CUDA 外壳：分块 + kernel launch
└── core/detail/InterpolateOrbit.icc ← Hermite/Legendre 插值（同样 CPU/CUDA 共用）
```

关键发现：`Geo2Rdr.icc` 中的核心函数都标记为 `CUDA_HOSTDEV`（即 `__host__ __device__`），CPU 和 CUDA 编译同一份代码。CUDA kernel（`gpuGeo2rdr.cu`）只是一个薄调度层：

```c
// gpuGeo2rdr.cu 中的 kernel 实际只做两件事：
// 1. 计算像素索引
size_t index_flat = blockDim.x * blockIdx.x + threadIdx.x;
// 2. 调用与 CPU 完全相同的 geo2rdr() 函数
int geostat = isce3::cuda::geometry::geo2rdr(llh, ellps, orbit, doppler, ...);
```

#### 5.1.2 ISCE3 Python 层的 GPU 切换模式

```python
# ISCE3 geo2rdr.py 中的模式：
use_gpu = isce3.core.gpu_check.use_gpu(cfg['worker']['gpu_enabled'],
                                       cfg['worker']['gpu_id'])
if use_gpu:
    Geo2Rdr = isce3.cuda.geometry.Geo2Rdr   # GPU 版本（pybind11 → CUDA kernel）
else:
    Geo2Rdr = isce3.geometry.Geo2Rdr         # CPU 版本（pybind11 → OMP 并行）

geo2rdr_obj = Geo2Rdr(radar_grid, orbit, ellipsoid, doppler_grid, ...)
geo2rdr_obj.geo2rdr(topo_raster, str(geo2rdr_scratch_path))
```

#### 5.1.3 C2SAR 的移植策略

**核心思路**：ISCE3 的 `.icc` 核心代码已经是设备无关的纯算术代码（无动态内存分配、无虚函数、无系统调用），可以 **机械翻译** 为 OpenCL C99 kernel。

C2SAR 不照搬 ISCE3 的 pybind11 + 双壳模式，而是：

1. **Backend Protocol**：定义计算后端接口（NumPy 风格 API）
2. **算法层只调用 Backend API**：不直接使用 numpy 或 pyopencl
3. **运行时切换**：通过 `select_backend()` 返回合适的后端实例
4. **OpenCL kernel 直接从 ISCE3 `.icc` 翻译**：保持算法一致性，避免从头实现

### 5.2 Backend Protocol

```python
# c2sar/backend/protocol.py
from typing import Protocol, runtime_checkable
import numpy as np


@runtime_checkable
class ArrayLike(Protocol):
    """抽象数组接口（NumPy ndarray 或 OpenCL buffer 的公共协议）。"""
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype: ...


@runtime_checkable
class ComputeBackend(Protocol):
    """
    计算后端协议。

    所有计算密集型操作通过此接口调用，
    使得算法代码与具体实现（CPU/GPU）解耦。
    """

    @property
    def name(self) -> str:
        """后端名称："numpy" | "opencl"。"""
        ...

    # ---- 数组创建 ----
    def zeros(self, shape: tuple, dtype=np.float64) -> np.ndarray: ...
    def empty(self, shape: tuple, dtype=np.float64) -> np.ndarray: ...
    def array(self, data, dtype=None) -> np.ndarray: ...

    # ---- FFT ----
    def fft2(self, data: np.ndarray) -> np.ndarray: ...
    def ifft2(self, data: np.ndarray) -> np.ndarray: ...
    def fftshift(self, data: np.ndarray) -> np.ndarray: ...

    # ---- 逐像素运算 ----
    def multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray: ...
    def conjugate(self, a: np.ndarray) -> np.ndarray: ...
    def abs(self, a: np.ndarray) -> np.ndarray: ...
    def angle(self, a: np.ndarray) -> np.ndarray: ...
    def exp(self, a: np.ndarray) -> np.ndarray: ...

    # ---- 窗口/卷积 ----
    def correlate2d(self, a: np.ndarray, b: np.ndarray, mode: str = "same") -> np.ndarray: ...
    def convolve2d(self, a: np.ndarray, kernel: np.ndarray) -> np.ndarray: ...

    # ---- 插值/重采样 ----
    def resample_sinc(self, data: np.ndarray, az_offsets: np.ndarray,
                      rg_offsets: np.ndarray, kernel_size: int = 8) -> np.ndarray: ...

    # ---- 几何计算 ----
    def geo2rdr_batch(self, xyz: np.ndarray, orbit_positions: np.ndarray,
                      orbit_velocities: np.ndarray, near_range: float,
                      range_spacing: float, wavelength: float) -> tuple[np.ndarray, np.ndarray]: ...

    # ---- 相干性 ----
    def coherence(self, master: np.ndarray, slave: np.ndarray,
                  window_size: int) -> np.ndarray: ...

    # ---- 内存管理 ----
    def to_device(self, data: np.ndarray) -> np.ndarray:
        """将 NumPy 数组传输到计算设备（CPU 后端为 no-op）。"""
        ...

    def to_host(self, data) -> np.ndarray:
        """将计算设备数据传回 NumPy 数组（CPU 后端为 no-op）。"""
        ...

    def synchronize(self) -> None:
        """等待所有异步操作完成（CPU 后端为 no-op）。"""
        ...
```

### 5.3 CPU 后端（NumPy + Numba）

```python
# c2sar/backend/numpy_backend.py
import numpy as np
from scipy import signal
from c2sar.backend.protocol import ComputeBackend

# 可选 Numba 加速
try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


class NumpyBackend:
    """CPU 计算后端：NumPy + 可选 Numba JIT。"""

    @property
    def name(self) -> str:
        return "numpy"

    # ---- 数组创建（直接委托 numpy）----
    def zeros(self, shape, dtype=np.float64):
        return np.zeros(shape, dtype=dtype)

    def empty(self, shape, dtype=np.float64):
        return np.empty(shape, dtype=dtype)

    def array(self, data, dtype=None):
        return np.asarray(data, dtype=dtype)

    # ---- FFT ----
    def fft2(self, data):
        return np.fft.fft2(data)

    def ifft2(self, data):
        return np.fft.ifft2(data)

    def fftshift(self, data):
        return np.fft.fftshift(data)

    # ---- 逐像素运算 ----
    def multiply(self, a, b):
        return a * b

    def conjugate(self, a):
        return np.conj(a)

    def abs(self, a):
        return np.abs(a)

    def angle(self, a):
        return np.angle(a)

    def exp(self, a):
        return np.exp(a)

    # ---- 窗口/卷积 ----
    def correlate2d(self, a, b, mode="same"):
        return signal.correlate2d(a, b, mode=mode)

    def convolve2d(self, a, kernel):
        return signal.convolve2d(a, kernel, mode="same", boundary="wrap")

    # ---- 插值/重采样 ----
    def resample_sinc(self, data, az_offsets, rg_offsets, kernel_size=8):
        if HAS_NUMBA:
            return _resample_sinc_numba(data, az_offsets, rg_offsets, kernel_size)
        else:
            return _resample_sinc_numpy(data, az_offsets, rg_offsets, kernel_size)

    # ---- 几何计算 ----
    def geo2rdr_batch(self, xyz, orbit_positions, orbit_velocities,
                      near_range, range_spacing, wavelength):
        if HAS_NUMBA:
            return _geo2rdr_batch_numba(xyz, orbit_positions, orbit_velocities,
                                        near_range, range_spacing, wavelength)
        else:
            return _geo2rdr_batch_numpy(xyz, orbit_positions, orbit_velocities,
                                        near_range, range_spacing, wavelength)

    # ---- 相干性 ----
    def coherence(self, master, slave, window_size):
        if HAS_NUMBA:
            return _coherence_numba(master, slave, window_size)
        else:
            return _coherence_numpy(master, slave, window_size)

    # ---- 内存管理（CPU = no-op）----
    def to_device(self, data):
        return data

    def to_host(self, data):
        return np.asarray(data)

    def synchronize(self):
        pass


# ---- Numba 加速的内部函数 ----
if HAS_NUMBA:
    @njit(parallel=True, fastmath=True, cache=True)
    def _geo2rdr_batch_numba(xyz, S, V, near_range, range_spacing, wavelength):
        """Numba 加速的批量 geo2rdr（从现有 geosar.py 整合）。"""
        n = xyz.shape[0]
        range_pix = np.empty(n, dtype=np.float64)
        az_time = np.empty(n, dtype=np.float64)
        for i in prange(n):
            # Newton-Raphson 迭代求解零多普勒时间
            # ... (移植自现有 geo2rdr_core_numba)
            pass
        return range_pix, az_time
```

### 5.4 GPU 后端（PyOpenCL）

```python
# c2sar/backend/opencl_backend.py
import numpy as np
from c2sar.backend.protocol import ComputeBackend

try:
    import pyopencl as cl
    import pyopencl.array as cl_array
    HAS_OPENCL = True
except ImportError:
    HAS_OPENCL = False


class OpenCLBackend:
    """
    GPU 计算后端：PyOpenCL。

    设计参考：
    - hightower8083/axiprop 的 BACKEND_CL 模式
    - KernelTuner/kernel_tuner 的 OpenCLFunctions 模式
    - ISCE3 的 CUDA dispatch 思路（但用 OpenCL 替代 CUDA）

    关键设计决策：
    1. 上下文和队列在初始化时创建，复用整个生命周期
    2. OpenCL kernel 源码以字符串形式嵌入 Python 模块
    3. 大数组采用 pinned memory + 异步传输
    4. 小数组（< 阈值）回退到 NumPy 避免传输开销
    """

    # 小于此阈值（元素数）的数组不值得传输到 GPU
    GPU_THRESHOLD = 256 * 256

    def __init__(self, platform_id: int = 0, device_id: int = 0):
        if not HAS_OPENCL:
            raise RuntimeError("PyOpenCL not installed. Install via: pip install pyopencl")

        # 创建 OpenCL 上下文和命令队列
        platforms = cl.get_platforms()
        if not platforms:
            raise RuntimeError("No OpenCL platforms found")

        devices = platforms[platform_id].get_devices()
        if not devices:
            raise RuntimeError(f"No devices on platform {platform_id}")

        self.ctx = cl.Context([devices[device_id]])
        self.queue = cl.CommandQueue(self.ctx,
                                     properties=cl.command_queue_properties.PROFILING_ENABLE)
        self.device = devices[device_id]

        # 编译 OpenCL kernels
        self._build_kernels()

        # 用于 FFT 的 gpyfft 或 reikna（按优先级检测）
        self._init_fft_engine()

    @property
    def name(self) -> str:
        return "opencl"

    def _build_kernels(self):
        """编译 OpenCL kernel 源码。"""
        kernel_source = _load_kernel_source("kernels/sar_ops.cl")
        self.program = cl.Program(self.ctx, kernel_source).build()

    def _init_fft_engine(self):
        """初始化 FFT 引擎（gpyfft > reikna > fallback to numpy）。"""
        try:
            from gpyfft import FFT as gpyFFT
            self._fft_engine = "gpyfft"
        except ImportError:
            try:
                from reikna.cluda import ocl_api
                from reikna.fft import FFT
                self._fft_engine = "reikna"
            except ImportError:
                self._fft_engine = "numpy_fallback"

    def _should_use_gpu(self, *arrays) -> bool:
        """判断数据量是否值得传输到 GPU。"""
        total_elements = sum(a.size for a in arrays if isinstance(a, np.ndarray))
        return total_elements >= self.GPU_THRESHOLD

    # ---- FFT ----
    def fft2(self, data):
        if not self._should_use_gpu(data):
            return np.fft.fft2(data)
        # GPU FFT 实现
        d_data = cl_array.to_device(self.queue, data.astype(np.complex64))
        # ... 调用 gpyfft 或 reikna
        return result.get()

    # ---- 几何计算（GPU 加速的核心优势）----
    def geo2rdr_batch(self, xyz, orbit_positions, orbit_velocities,
                      near_range, range_spacing, wavelength):
        """
        GPU 加速的批量 geo2rdr。

        每个 DEM 像素的 Newton-Raphson 迭代完全独立，
        是 GPU 并行的理想场景。
        """
        n = xyz.shape[0]
        if not self._should_use_gpu(xyz):
            # 回退到 CPU
            from c2sar.backend.numpy_backend import _geo2rdr_batch_numpy
            return _geo2rdr_batch_numpy(xyz, orbit_positions, orbit_velocities,
                                         near_range, range_spacing, wavelength)

        # 传输到 GPU
        d_xyz = cl_array.to_device(self.queue, xyz.astype(np.float64))
        d_S = cl_array.to_device(self.queue, orbit_positions.astype(np.float64))
        d_V = cl_array.to_device(self.queue, orbit_velocities.astype(np.float64))
        d_range_pix = cl_array.empty(self.queue, n, dtype=np.float64)
        d_az_time = cl_array.empty(self.queue, n, dtype=np.float64)

        # 执行 kernel
        self.program.geo2rdr_kernel(
            self.queue, (n,), None,
            d_xyz.data, d_S.data, d_V.data,
            np.float64(near_range), np.float64(range_spacing),
            np.float64(wavelength), np.int32(n),
            d_range_pix.data, d_az_time.data,
        )

        return d_range_pix.get(), d_az_time.get()

    # ---- 相干性（滑动窗口，GPU 高度并行）----
    def coherence(self, master, slave, window_size):
        if not self._should_use_gpu(master, slave):
            from c2sar.backend.numpy_backend import _coherence_numpy
            return _coherence_numpy(master, slave, window_size)

        d_master = cl_array.to_device(self.queue, master.astype(np.complex64))
        d_slave = cl_array.to_device(self.queue, slave.astype(np.complex64))
        d_result = cl_array.empty(self.queue, master.shape, dtype=np.float32)

        self.program.coherence_kernel(
            self.queue, master.shape, None,
            d_master.data, d_slave.data, d_result.data,
            np.int32(window_size),
            np.int32(master.shape[0]), np.int32(master.shape[1]),
        )

        return d_result.get()

    # ---- 内存管理 ----
    def to_device(self, data):
        return cl_array.to_device(self.queue, data)

    def to_host(self, data):
        if isinstance(data, cl_array.Array):
            return data.get()
        return np.asarray(data)

    def synchronize(self):
        self.queue.finish()
```

### 5.5 后端选择机制

```python
# c2sar/backend/__init__.py
from c2sar.backend.numpy_backend import NumpyBackend
from c2sar.backend.protocol import ComputeBackend

_current_backend: ComputeBackend | None = None


def select_backend(backend: str = "auto",
                   platform_id: int = 0,
                   device_id: int = 0) -> ComputeBackend:
    """
    选择计算后端。

    参考 ISCE3 的 gpu_check.use_gpu() 模式，但更灵活：
    - "auto": 检测 PyOpenCL 是否可用，可用则用 GPU，否则用 CPU
    - "numpy": 强制 CPU（NumPy + Numba）
    - "opencl": 强制 GPU（PyOpenCL，不可用则报错）

    Parameters
    ----------
    backend : str
        "auto" | "numpy" | "opencl"

    Returns
    -------
    ComputeBackend
        计算后端实例
    """
    global _current_backend

    if backend == "numpy":
        _current_backend = NumpyBackend()
    elif backend == "opencl":
        from c2sar.backend.opencl_backend import OpenCLBackend
        _current_backend = OpenCLBackend(platform_id=platform_id,
                                          device_id=device_id)
    elif backend == "auto":
        try:
            from c2sar.backend.opencl_backend import OpenCLBackend
            _current_backend = OpenCLBackend(platform_id=platform_id,
                                              device_id=device_id)
        except (ImportError, RuntimeError):
            _current_backend = NumpyBackend()
    else:
        raise ValueError(f"Unknown backend: {backend}. Use 'auto', 'numpy', or 'opencl'.")

    return _current_backend


def get_backend() -> ComputeBackend:
    """获取当前活跃的计算后端（惰性初始化）。"""
    global _current_backend
    if _current_backend is None:
        _current_backend = select_backend("auto")
    return _current_backend
```

### 5.6 OpenCL Kernel 源码管理

```
c2sar/backend/kernels/
├── sar_ops.cl          # 核心 SAR 运算 kernel（geo2rdr, coherence, resample）
├── fft_utils.cl        # FFT 辅助 kernel
└── filter.cl           # Goldstein 滤波 kernel
```

```c
// c2sar/backend/kernels/sar_ops.cl

/**
 * GPU geo2rdr kernel — Newton-Raphson 迭代求零多普勒时间
 *
 * 参考 ISCE3 的 gpuGeo2rdr.cu，但用 OpenCL 实现。
 * 每个 work item 处理一个 DEM 像素。
 */
__kernel void geo2rdr_kernel(
    __global const double* xyz,        // [N, 3] DEM 点 ECEF 坐标
    __global const double* sat_pos,    // [M, 3] 轨道位置
    __global const double* sat_vel,    // [M, 3] 轨道速度
    const double near_range,
    const double range_spacing,
    const double wavelength,
    const int n_points,
    __global double* range_pix,        // [N] 输出距离像素
    __global double* az_time           // [N] 输出方位时间
) {
    int idx = get_global_id(0);
    if (idx >= n_points) return;

    double px = xyz[idx * 3 + 0];
    double py = xyz[idx * 3 + 1];
    double pz = xyz[idx * 3 + 2];

    // Newton-Raphson 迭代求解零多普勒方程
    // f(t) = dot(R(t), V(t)) = 0
    // 其中 R(t) = P - S(t), V(t) = satellite velocity at t
    // ... 迭代实现 ...
}

/**
 * GPU 相干性计算 kernel — 滑动窗口
 *
 * 每个 work item 处理一个像素的相干性估计。
 */
__kernel void coherence_kernel(
    __global const float2* master,     // 复数 SLC
    __global const float2* slave,      // 复数 SLC
    __global float* coherence,         // 输出相干性
    const int window_size,
    const int height,
    const int width
) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    if (row >= height || col >= width) return;

    int half_win = window_size / 2;
    // 滑动窗口内计算 |sum(m * conj(s))| / sqrt(sum(|m|^2) * sum(|s|^2))
    // ...
}
```

### 5.7 各操作 GPU 加速收益分析

| 操作 | 数据规模 | CPU 瓶颈 | GPU 加速预期 | 推荐后端 |
|------|----------|----------|-------------|---------|
| **geo2rdr**（几何映射） | DEM 网格，百万像素级 | Newton-Raphson 迭代，像素间完全独立 | **10-50x** | OpenCL 优先 |
| **相干性计算** | SLC 尺寸，千万像素 | 滑动窗口累加 | **10-30x** | OpenCL 优先 |
| **FFT（粗配准）** | 窗口级 (512x512 ~ 2048x2048) | FFT 本身 | **5-20x** | 取决于 FFT 库 |
| **Goldstein 滤波** | 逐 patch (32x32 ~ 64x64) | FFT + 谱乘法 | **5-15x** | OpenCL |
| **sinc 重采样** | SLC 尺寸 | Lanczos 插值核 | **10-30x** | OpenCL 优先 |
| **干涉图生成** | SLC 尺寸 | 逐像素复数乘法 | **3-5x**（简单 elementwise） | NumPy 足够 |
| **轨道插值** | 少量点 (< 1000) | Hermite 插值 | **无收益** | NumPy/Numba |
| **DEM 下载/重投影** | I/O 密集 | 网络/磁盘 | **无收益** | CPU |

### 5.8 ISCE3→OpenCL 具体移植方案

#### 5.8.1 移植总览

ISCE3 的 geo2rdr 核心算法位于 `.icc` 模板文件中，标记 `CUDA_HOSTDEV` 使其同时编译为 CPU 和 CUDA 代码。这些代码本质上是 **纯算术运算**（无动态内存分配、无虚函数调用、无系统调用），可以机械翻译为 OpenCL C99 kernel。

**移植路径**：

```
ISCE3 C++ (.icc / .h)          编译方式              C2SAR 对应
──────────────────────────────────────────────────────────────────
geometry/detail/Geo2Rdr.icc    C++ template          → OpenCL C99 kernel
core/Ellipsoid.h               inline function       → OpenCL inline function
core/detail/InterpolateOrbit.icc  C++ template       → OpenCL inline function
geometry/Geo2rdr.cpp           #pragma omp parallel   → Python 分块 + enqueue_nd_range_kernel
cuda/geometry/gpuGeo2rdr.cu    CUDA kernel launch     → 参考并行度设计（1 work-item = 1 像素）
```

#### 5.8.2 ISCE3 函数 → OpenCL 函数映射表

| ISCE3 C++ 函数 | 源文件 | 代码行数 | OpenCL C99 函数 | 移植难度 | 备注 |
|---|---|---|---|---|---|
| `Ellipsoid::rEast(lat)` | `core/Ellipsoid.h:155-158` | 3 | `inline double r_east(double lat, double a, double e2)` | ⭐ 极简 | 1 行公式 |
| `Ellipsoid::lonLatToXyz(llh, xyz)` | `core/Ellipsoid.h:196-208` | 12 | `inline void llh_to_xyz(double lon, double lat, double h, double a, double e2, double* xyz)` | ⭐ 极简 | 调用 `r_east()`，纯三角函数 |
| `Ellipsoid::xyzToLonLat(xyz, llh)` | `core/Ellipsoid.h:210-238` | 28 | `inline void xyz_to_llh(double* xyz, double a, double e2, double* llh)` | ⭐ 简单 | Vermeille 方法，纯算术 |
| `interpolateOrbitHermite(pos, vel, orbit, t)` | `core/detail/InterpolateOrbit.icc:15-109` | ~95 | `inline void hermite_orbit_interp(...)` | ⭐⭐ 中等 | 4 点 Hermite，需传递轨道数组指针 |
| `computeDopplerAztimeDiff(&dt, t, r, rvec, vel, doppler, wvl, dr)` | `geometry/detail/Geo2Rdr.icc:14-48` | ~35 | `inline double doppler_aztime_diff(...)` | ⭐ 简单 | 零多普勒时 `fdop=0`，大幅简化 |
| `updateAztime(&t, orbit, xyz, side, rmin, rmax)` | `geometry/detail/Geo2Rdr.icc:53-112` | ~60 | `inline double update_aztime(...)` | ⭐ 简单 | 15 点粗搜索，独立循环 |
| `geo2rdr(&t, &r, llh, ellipsoid, orbit, doppler, wvl, side, t0, params)` | `geometry/detail/Geo2Rdr.icc:117-179` | ~60 | `__kernel void geo2rdr_kernel(...)` | ⭐ 简单 | 主入口，调用上述所有函数 |

**总计**：~300 行 C++ 纯算术代码 → 预计 ~350-400 行 OpenCL C99 代码。

#### 5.8.3 CUDA → OpenCL 语义映射

| CUDA 概念 | CUDA 语法 | OpenCL 等价 | 说明 |
|---|---|---|---|
| 全局线程 ID | `blockDim.x * blockIdx.x + threadIdx.x` | `get_global_id(0)` | 1:1 映射 |
| 线程块大小 | `dim3 block(96)` | `local_size=(96,)` | ISCE3 用 `THRD_PER_BLOCK=96` |
| 网格大小 | `dim3 grid(nBlocks)` | `global_size=(N_padded,)` | N_padded 需对齐到 local_size |
| 设备函数 | `__device__` / `CUDA_HOSTDEV` | 无需标记（kernel 文件中所有函数可互调用）| OpenCL kernel 文件中的非 `__kernel` 函数即为"设备函数" |
| 原子操作 | `atomicAdd(totalconv, 1)` | `atomic_add(totalconv, 1)` | OpenCL 内置原子 |
| 设备内存 | `cudaMalloc` / `cudaMemcpy` | `cl.Buffer` / `enqueue_copy` | PyOpenCL 封装 |
| Kernel 启动 | `kernel<<<grid, block>>>(...)` | `program.kernel(queue, global_size, local_size, ...)` | PyOpenCL 调用 |
| NULL 值标记 | `#define NULL_VALUE -1000000.0` | `#define NULL_VALUE -1000000.0` | 直接复用 |

#### 5.8.4 数据传输与内存布局设计

```
Python Host 端                              OpenCL Device 端
────────────────────────────────────────────────────────────────────
DEM xyz[N,3] float64  ──→ cl.Buffer ──→    __global double* xyz    (N×3)
orbit_pos[M,3] float64 ──→ cl.Buffer ──→   __global double* orb_pos (M×3)
orbit_vel[M,3] float64 ──→ cl.Buffer ──→   __global double* orb_vel (M×3)
orbit_time[M] float64  ──→ cl.Buffer ──→   __global double* orb_t   (M)
                                             const int n_orbit_pts   (标量)
                                             const double t_start    (标量)
                                             const double t_end      (标量)
                                             const double wavelength  (标量)
                                             const double threshold   (标量)
                                             const int max_iter       (标量)
                                             const double near_range  (标量)
                                             const double range_spacing (标量)
                                             const double prf         (标量)
                                             const double sensing_start (标量)
                                             const double a           (标量, WGS84 半长轴)
                                             const double e2          (标量, WGS84 第一偏心率²)
az_offset[N] float64   ←── cl.Buffer ←──   __global double* az_off  (N)
rg_offset[N] float64   ←── cl.Buffer ←──   __global double* rg_off  (N)
converged[1] uint32    ←── cl.Buffer ←──   __global uint* n_conv    (1, atomic)
```

**分块策略**（参考 ISCE3 `Geo2rdr.cpp` 的 `linesPerBlock` 模式）：
- Python 端按 `lines_per_block` 分块读取 DEM
- 每块内所有像素展平为 1D 数组，一次 `enqueue_nd_range_kernel` 处理
- 轨道数据只传输一次（整条轨道数组复用于所有块）

#### 5.8.5 零多普勒简化

ISCE3 支持任意多普勒模型（`LUT2d` 查表），但 C2SAR 主要使用 **零多普勒几何**（与大多数 InSAR 处理一致）。零多普勒条件下：

```
fdop = 0,  fdopder = 0
→ fn = dot(R, V)
→ fnprime = -dot(V, V)
→ dt = -dot(R, V) / dot(V, V)
```

这将 `computeDopplerAztimeDiff()` 简化为 2 行代码，**消除了 LUT2d 查表**，避免了在 kernel 中传递复杂 LUT 数据结构。

**设计选择**：
1. 首先实现零多普勒 kernel（覆盖 >95% 使用场景）
2. 后续版本支持非零多普勒（通过传递 Doppler 系数数组）

#### 5.8.6 移植风险与应对

| 风险 | 影响 | 概率 | 应对措施 |
|------|------|------|---------|
| **双精度性能** — 消费级 GPU（GeForce）的 FP64 吞吐量仅为 FP32 的 1/32 | geo2rdr 需 FP64（1e-8 秒 ≈ 毫米级精度），性能可能不如预期 | 中 | ① 在 AMD/专业卡上测试（FP64:FP32 = 1:2）；② 探索混合精度：粗搜索用 FP32，Newton 精修用 FP64；③ 即使 FP64 慢，百万级像素仍优于 CPU 单核串行 |
| **双精度不支持** — 部分集成 GPU（Intel HD/UHD）不支持 `cl_khr_fp64` | kernel 编译失败 | 低 | 运行时检测 `cl_khr_fp64` 扩展，不支持则回退到 CPU Numba 后端 |
| **轨道数组访问模式** — Hermite 插值需随机访问 4 个连续状态向量 | global memory 随机访问延迟高 | 低 | ① 轨道通常只有 20-60 个点，全量放入 `__local` shared memory；② 或用 `__constant` memory（只读、有缓存） |
| **分支发散** — Newton 迭代次数因像素位置不同 | warp/wavefront 内线程等待最慢的线程 | 极低 | ISCE3 统计：>95% 像素在 5 次内收敛，最大 50 次。实际发散极小 |
| **Vermeille xyz→llh 的数值稳定性** — 极地或赤道附近可能除零 | 个别像素 NaN | 极低 | ISCE3 的 Vermeille 实现已处理边界条件，直接复用 |

### 5.9 Apple Silicon 支持与后端灵活切换

#### 5.9.1 Apple Silicon OpenCL 现状

Apple 已于 **2018 年弃用 OpenCL**（macOS 10.14），官方全面转向 Metal。Apple Silicon (M1/M2/M3/M4) 上的 OpenCL 处于**事实冻结状态**：

| 平台 | GPU 类型 | OpenCL 状态 | cl_khr_fp64 | 对我们的影响 |
|------|---------|------------|--------------|------------|
| Intel Mac | AMD/NVIDIA 独立显卡 | ✅ 官方支持 | ✅ 可用 | 正常用 OpenCL GPU |
| Apple Silicon | Apple M1/M2/M3/M4 GPU | ⚠️ 技术上存在但驱动质量差 | ❌ 不支持 | OpenCL GPU **不可用**（fp64 缺失） |
| Apple Silicon | CPU 模拟（Rosetta 2） | ✅ 可用 | ✅ 可用（通过 x86_64 翻译） | OpenCL CPU 可用（慢但正确） |

**核心问题**：`geo2rdr` 等几何算法需要 `cl_khr_fp64` 双精度支持，而 Apple Silicon GPU **原生不支持**。即使 PyOpenCL 能在 Apple Silicon 上找到 GPU 设备，kernel 编译也会在遇到 `double` 类型时报错。

**社区佐证**（GitHub Issues, Apple Developer Forums）：
- Apple 官方文档标注 OpenCL 为 deprecated
- Apple 从标准路径移除了 `openclc`，GPUCompiler 框架配置复杂
- PyTorch/JAX/Numpy 等所有主流 ML 框架在 Apple Silicon 上的 GPU 加速全部走 **Metal Performance Shaders (MPS)** 路线，无一例外
- Geemak 基准测试显示 Apple Silicon 上 OpenCL  GPU 性能远低于 Metal

#### 5.9.2 后端自动切换策略

我们的 `select_backend()` 在 `auto` 模式下实现三级自动切换：

```python
# c2sar/backend/__init__.py（增强版）

def select_backend(backend: str = "auto",
                   platform_id: int = 0,
                   device_id: int = 0,
                   require_fp64: bool = True) -> ComputeBackend:
    """
    选择计算后端，支持无缝切换。

    Parameters
    ----------
    backend : str
        "auto" | "numpy" | "opencl" | "opencl_cpu"
        - "auto":       自动选择（见下述优先级）
        - "numpy":      强制 NumPy + Numba JIT（CPU）
        - "opencl":     强制 OpenCL GPU（不支持时抛出异常）
        - "opencl_cpu": 强制 OpenCL CPU 后端（Rosetta 2）
    require_fp64 : bool
        是否需要双精度支持（geo2rdr 等几何算法需要，设为 True）。
        图像类统计计算可设为 False 以启用更广泛的 GPU。

    Auto 模式选择逻辑（优先级从高到低）:
    1. OpenCL GPU（NVIDIA/AMD） → fp64 可用 → 最高性能
    2. OpenCL GPU（Intel/其他） → fp64 可用 → 正常性能
    3. OpenCL GPU（Apple Silicon）→ fp64 不可用 → 跳过，继续检查
    4. OpenCL CPU（Rosetta 2）  → fp64 可用 → 性能一般，精度正确
    5. NumPy + Numba CPU        → fp64 可用，JIT 加速 → 基准性能
    """
    global _current_backend

    if backend == "numpy":
        _current_backend = NumpyBackend()
        return _current_backend

    elif backend in ("opencl", "opencl_cpu"):
        from c2sar.backend.opencl_backend import OpenCLBackend
        try:
            be = OpenCLBackend(
                platform_id=platform_id,
                device_id=device_id,
                allow_cpu=(backend == "opencl_cpu"),
            )
            # 显式检查 fp64 支持
            if require_fp64 and not be.has_fp64_support():
                raise RuntimeError(
                    f"Device '{be.device_name}' does not support cl_khr_fp64. "
                    "Use backend='numpy' or backend='opencl_cpu' instead."
                )
            _current_backend = be
        except (ImportError, RuntimeError) as e:
            if backend == "opencl":
                raise  # 用户明确要求 GPU，报错
            _current_backend = NumpyBackend()  # opencl_cpu 回退
        return _current_backend

    elif backend == "auto":
        # 优先级 1: OpenCL GPU (NVIDIA/AMD)
        try:
            from c2sar.backend.opencl_backend import OpenCLBackend
            for candidate_platform in range(get_platform_count()):
                for candidate_device in range(get_device_count(candidate_platform)):
                    be = OpenCLBackend(
                        platform_id=candidate_platform,
                        device_id=candidate_device,
                        allow_cpu=False,
                    )
                    if be.is_gpu() and be.has_fp64_support():
                        _current_backend = be
                        return _current_backend
        except (ImportError, RuntimeError):
            pass

        # 优先级 2: OpenCL CPU (Rosetta 2 / Intel OpenCL CPU)
        try:
            be = OpenCLBackend(platform_id=0, device_id=0, allow_cpu=True)
            if be.has_fp64_support():
                _current_backend = be
                return _current_backend
        except (ImportError, RuntimeError):
            pass

        # 优先级 3: NumPy + Numba CPU（最终兜底）
        _current_backend = NumpyBackend()
        return _current_backend

    else:
        raise ValueError(f"Unknown backend: {backend}")


def get_backend(require_fp64: bool = True) -> ComputeBackend:
    """获取当前活跃的计算后端，自动检查 fp64 兼容性。"""
    global _current_backend
    if _current_backend is None:
        _current_backend = select_backend("auto", require_fp64=require_fp64)
    # 运行时检查：如果当前后端不支持 fp64 但现在需要，强制切换
    if require_fp64 and _current_backend == "numpy":
        _current_backend = select_backend("auto", require_fp64=True)
    elif require_fp64 and not _current_backend.has_fp64_support():
        _current_backend = select_backend("auto", require_fp64=True)
    return _current_backend
```

#### 5.9.3 后端状态检测接口

每个 `ComputeBackend` 实现必须提供以下接口：

```python
# c2sar/backend/protocol.py

class ComputeBackend(Protocol):
    """计算后端协议。"""

    @property
    def name(self) -> str:
        """后端名称: 'numpy', 'opencl_gpu', 'opencl_cpu'."""

    @property
    def device_name(self) -> str:
        """设备名称（如 'NVIDIA GeForce RTX 3090'）。"""

    def has_fp64_support(self) -> bool:
        """是否支持双精度浮点。"""

    def is_gpu(self) -> bool:
        """是否为 GPU 设备（而非 CPU）。"""

    def reset(self) -> None:
        """重置设备状态（释放临时缓存等）。"""


class NumpyBackend(ComputeBackend):
    name = "numpy"
    device_name = "CPU (NumPy + Numba JIT)"
    has_fp64_support = property(lambda self: True)  # NumPy/Numba 始终支持 FP64
    is_gpu = property(lambda self: False)


class OpenCLBackend(ComputeBackend):
    def __init__(self, platform_id: int = 0, device_id: int = 0, allow_cpu: bool = False):
        import pyopencl as cl
        platforms = cl.get_platforms()
        self.ctx = cl.Context(
            devices=[platforms[platform_id].get_devices()[device_id]],
            properties=[(cl.CONTEXT_PLATFORM, platforms[platform_id].ido)],
        )
        self.queue = cl.CommandQueue(self.ctx)
        self._device = self.ctx.devices[0]

    @property
    def name(self) -> str:
        if self._device.type & cl.device_type.CPU:
            return "opencl_cpu"
        return "opencl_gpu"

    @property
    def device_name(self) -> str:
        return self._device.name

    def has_fp64_support(self) -> bool:
        """检查 cl_khr_fp64 扩展。"""
        return "cl_khr_fp64" in self._device.extensions

    def is_gpu(self) -> bool:
        return not (self._device.type & cl.device_type.CPU)
```

#### 5.9.4 各平台推荐后端

| 平台 | 推荐后端 | 原因 |
|------|---------|------|
| **Linux + NVIDIA GPU** | `auto` → OpenCL GPU | CUDA 级别的完整加速，fp64 正常 |
| **Linux + AMD GPU** | `auto` → OpenCL GPU | ROCm 支持，fp64 正常（专业卡） |
| **Linux + AMD RADEON** | `auto` → OpenCL GPU |消费级卡 fp64 慢（1:4），但仍比 CPU 快 |
| **Windows + NVIDIA/AMD** | `auto` → OpenCL GPU | 同 Linux |
| **Intel 集成显卡 (Linux/Win)** | `auto` → Numba CPU | Intel OpenCL fp64 弱，Numba JIT 更快 |
| **macOS Intel** | `auto` → OpenCL GPU（独立显卡）或 Numba CPU | 有独立显卡则用，无则 Numba |
| **macOS Apple Silicon** | `auto` → Numba CPU | OpenCL GPU fp64 缺失 → 跳过 → Numba CPU |
| **任何平台（调试）** | `numpy` | 确定性行为，方便问题排查 |
| **任何平台（最终用户）** | `auto` | 自动选最优，零配置 |

#### 5.9.5 跨平台开发的调试建议

当用户报告问题时的排查顺序：

```bash
# 查看自动检测结果
python -c "from c2sar.backend import select_backend; be = select_backend('auto'); print(be.name, be.device_name, be.has_fp64_support())"

# 强制指定后端定位问题
c2sar process --backend numpy ...   # 问题在 OpenCL
c2sar process --backend opencl_cpu ...  # 问题在 GPU 路径
c2sar process --backend opencl ...  # 强制 GPU（Apple Silicon 会报错）
```

**Apple Silicon 用户特殊说明**：

Apple Silicon 用户使用 `auto` 模式时，系统会检测到 OpenCL GPU 设备，但因缺少 `cl_khr_fp64` 而跳过，最终使用 **Numba CPU 后端**。这是**设计预期行为**，不是错误。

- 精度：与 NVIDIA GPU 路径**完全一致**（Numba 完整支持 FP64）
- 性能：Apple Silicon M 系列芯片的 CPU 性能很强（尤其统一内存架构），Numba JIT 向量化在多核上能达到相当不错的吞吐量
- 如需极致性能：Apple Silicon 用户应等待 Apple 提供 cl_khr_fp64 支持，或通过 Metal MPS 路径（需要独立移植 kernel 到 Metal）

---

## 6. 几何模块设计

### 6.1 Geo2Rdr 类（含 OpenCL Kernel 调度）

**架构对照**：

```
ISCE3 C++ 设计                              C2SAR Python 设计
─────────────────────────────────────────────────────────────────
Geo2rdr.cpp (CPU shell)                     Geo2Rdr.run() — Python 分块 + 后端调度
  ├─ #pragma omp parallel for                 ├─ if backend == "opencl":
  │    └─ geo2rdr() from .icc                 │    └─ _run_opencl_block() → enqueue kernel
  └─ block processing loop                    └─ elif backend == "numpy":
                                                   └─ _run_numba_block() → Numba JIT
gpuGeo2rdr.cu (CUDA shell)
  ├─ runGeo2rdrBlock<<<grid,block>>>          _run_opencl_block():
  │    └─ geo2rdr() from .icc (same code!)      └─ program.geo2rdr_kernel(queue, ...)
  └─ cudaMemcpy host↔device                      └─ calls same algorithm in geo2rdr.cl
```

```python
# c2sar/geometry/geo2rdr.py
import numpy as np
from pathlib import Path
from c2sar.core.orbit import Orbit
from c2sar.core.ellipsoid import Ellipsoid, WGS84
from c2sar.core.radar_grid import RadarGridParameters
from c2sar.core.lut import LUT2d
from c2sar.backend import get_backend
from c2sar.io.raster import Raster
from c2sar.exceptions import GeometryError
import logging

logger = logging.getLogger(__name__)

# 参考 ISCE3 Geo2RdrParams 默认值
DEFAULT_THRESHOLD = 1e-8   # 秒 (对应 ~mm 级精度)
DEFAULT_MAXITER = 50
DEFAULT_DELTA_RANGE = 10.0  # 米 (Doppler 数值梯度步长)
NULL_VALUE = -1e6           # 参考 ISCE3 gpuGeo2rdr.cu


class Geo2Rdr:
    """
    地理坐标 → 雷达坐标转换 (LLH → azimuth_time, slant_range)。

    参考 ISCE3 的 isce3::geometry::Geo2rdr 设计：
    - 输入：RadarGridParameters + Orbit + Ellipsoid + DEM + Doppler LUT
    - 输出：方位偏移 + 距离偏移 栅格
    - 核心算法：Newton-Raphson 迭代求解零多普勒方程

    与 ISCE3 的关键区别：
    - 不依赖 C++/pybind11
    - CPU 路径：Numba JIT 编译的 Newton-Raphson（移植自 ISCE3 Geo2Rdr.icc）
    - GPU 路径：OpenCL kernel（从 ISCE3 Geo2Rdr.icc 翻译为 C99）
    - 分块调度逻辑在 Python 端（参考 ISCE3 Geo2rdr.cpp 的 linesPerBlock）
    """

    def __init__(
        self,
        radar_grid: RadarGridParameters,
        orbit: Orbit,
        ellipsoid: Ellipsoid = WGS84,
        doppler: LUT2d | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        max_iter: int = DEFAULT_MAXITER,
        delta_range: float = DEFAULT_DELTA_RANGE,
        lines_per_block: int = 1000,
    ):
        self.radar_grid = radar_grid
        self.orbit = orbit
        self.ellipsoid = ellipsoid
        self.doppler = doppler  # None = 零多普勒
        self.threshold = threshold
        self.max_iter = max_iter
        self.delta_range = delta_range
        self.lines_per_block = lines_per_block
        self._backend = get_backend()

    def run(self, topo_raster: Raster, output_dir: str,
            az_shift: float = 0.0, rg_shift: float = 0.0) -> tuple[str, str]:
        """
        执行 geo2rdr 转换。

        **分块处理流程**（参考 ISCE3 Geo2rdr.cpp）：
        1. 准备轨道数据（传输一次到设备，所有块复用）
        2. 按 lines_per_block 分块读取 DEM → ECEF xyz
        3. 每块调用 backend 的 geo2rdr 核心计算
        4. 将返回的 (azimuth_time, slant_range) 转换为偏移量
        5. 写出偏移栅格

        Parameters
        ----------
        topo_raster : Raster
            rdr2geo 输出的地形栅格（3 个波段：x, y, z 或 lon, lat, h）
        output_dir : str
            输出目录
        az_shift, rg_shift : float
            额外方位/距离偏移

        Returns
        -------
        (az_offset_path, rg_offset_path) : tuple[str, str]
        """
        logger.info(f"geo2rdr: backend={self._backend.name}, "
                     f"lines_per_block={self.lines_per_block}, "
                     f"threshold={self.threshold}, max_iter={self.max_iter}")

        n_lines = topo_raster.n_lines
        n_samples = topo_raster.n_samples

        # ---- 准备轨道数据（传输一次到设备，所有块复用）----
        orbit_pos = self.orbit.get_positions_array()     # [M, 3] float64
        orbit_vel = self.orbit.get_velocities_array()    # [M, 3] float64
        orbit_time = self.orbit.get_times_array()        # [M]    float64
        n_orbit = len(orbit_time)

        # 如果是 OpenCL 后端，预先分配设备缓冲区
        if self._backend.name == "opencl":
            dev_buffers = self._prepare_opencl_buffers(
                orbit_pos, orbit_vel, orbit_time
            )

        # ---- 按块处理 ----
        az_offset = np.zeros((n_lines, n_samples), dtype=np.float64)
        rg_offset = np.zeros((n_lines, n_samples), dtype=np.float64)
        total_converged = 0
        total_pixels = 0

        for block_start in range(0, n_lines, self.lines_per_block):
            block_end = min(block_start + self.lines_per_block, n_lines)
            block_h = block_end - block_start
            npixels = block_h * n_samples
            total_pixels += npixels

            logger.debug(f"  block lines [{block_start}, {block_end}), "
                         f"{npixels} pixels")

            # 读取 DEM 块 → ECEF xyz
            xyz_block = self._read_topo_block(topo_raster, block_start, block_end)
            xyz_flat = xyz_block.reshape(-1, 3).astype(np.float64)

            # 核心计算：分发到 CPU 或 GPU
            if self._backend.name == "opencl":
                az_time_flat, slant_range_flat, n_conv = self._run_opencl_block(
                    xyz_flat, dev_buffers, n_orbit, npixels
                )
            else:
                az_time_flat, slant_range_flat, n_conv = self._run_numba_block(
                    xyz_flat, orbit_pos, orbit_vel, orbit_time
                )
            total_converged += n_conv

            # 转换为偏移量（参考 ISCE3 gpuGeo2rdr.cu:64-85）
            az_time_2d = az_time_flat.reshape(block_h, n_samples)
            slant_range_2d = slant_range_flat.reshape(block_h, n_samples)

            for line_local in range(block_h):
                line_global = block_start + line_local
                ref_az = (self.radar_grid.sensing_start
                          + line_global * self.radar_grid.azimuth_time_interval)
                for col in range(n_samples):
                    if az_time_2d[line_local, col] <= NULL_VALUE + 1:
                        az_offset[line_global, col] = NULL_VALUE
                        rg_offset[line_global, col] = NULL_VALUE
                    else:
                        ref_rg = self.radar_grid.slant_range(col)
                        az_offset[line_global, col] = (
                            (az_time_2d[line_local, col] - self.radar_grid.sensing_start)
                            / self.radar_grid.azimuth_time_interval
                            - line_global + az_shift
                        )
                        rg_offset[line_global, col] = (
                            (slant_range_2d[line_local, col] - self.radar_grid.starting_range)
                            / self.radar_grid.range_pixel_spacing
                            - col + rg_shift
                        )

        # 统计收敛率
        pct = 100.0 * total_converged / max(total_pixels, 1)
        logger.info(f"geo2rdr complete: {total_converged}/{total_pixels} "
                     f"converged ({pct:.1f}%)")
        if pct < 90.0:
            logger.warning(f"Low convergence rate ({pct:.1f}%). Check orbit/DEM coverage.")

        # 写出结果
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        az_path = str(out / "azimuth.off")
        rg_path = str(out / "range.off")
        Raster.write(az_path, az_offset)
        Raster.write(rg_path, rg_offset)

        return az_path, rg_path

    # ================================================================
    #  OpenCL 路径（参考 ISCE3 gpuGeo2rdr.cu 的 kernel 调度模式）
    # ================================================================

    def _prepare_opencl_buffers(self, orbit_pos, orbit_vel, orbit_time):
        """
        预分配 OpenCL 设备缓冲区（轨道数据只传输一次）。

        对应 ISCE3 gpuGeo2rdr.cu 中的 cudaMalloc + cudaMemcpy 阶段。
        """
        import pyopencl as cl
        ctx = self._backend.ctx
        queue = self._backend.queue
        mf = cl.mem_flags

        d_orb_pos = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                              hostbuf=orbit_pos.astype(np.float64))
        d_orb_vel = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                              hostbuf=orbit_vel.astype(np.float64))
        d_orb_t = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                            hostbuf=orbit_time.astype(np.float64))
        return {"orb_pos": d_orb_pos, "orb_vel": d_orb_vel, "orb_t": d_orb_t}

    def _run_opencl_block(self, xyz_flat, dev_buffers, n_orbit, npixels):
        """
        单块 OpenCL kernel 调度。

        对应 ISCE3 gpuGeo2rdr.cu 的 runGeo2rdrBlock<<<grid, block>>>() 启动。
        """
        import pyopencl as cl
        ctx = self._backend.ctx
        queue = self._backend.queue
        mf = cl.mem_flags

        # 传输 DEM xyz 到设备
        d_xyz = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR,
                          hostbuf=xyz_flat.astype(np.float64))

        # 分配输出缓冲区
        d_az_time = cl.Buffer(ctx, mf.WRITE_ONLY, size=npixels * 8)
        d_slant_range = cl.Buffer(ctx, mf.WRITE_ONLY, size=npixels * 8)
        d_n_conv = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR,
                             hostbuf=np.zeros(1, dtype=np.uint32))

        # 启动 kernel（1 work-item = 1 DEM 像素，参考 ISCE3 THRD_PER_BLOCK=96）
        local_size = 96
        global_size = ((npixels + local_size - 1) // local_size) * local_size

        self._backend.program.geo2rdr_kernel(
            queue, (global_size,), (local_size,),
            d_xyz,
            dev_buffers["orb_pos"], dev_buffers["orb_vel"], dev_buffers["orb_t"],
            np.int32(n_orbit),
            np.float64(self.orbit.time_range[0]),   # t_start
            np.float64(self.orbit.time_range[1]),   # t_end
            np.float64(self.radar_grid.wavelength),
            np.float64(self.threshold),
            np.int32(self.max_iter),
            np.float64(self.radar_grid.starting_range),
            np.float64(self.radar_grid.range_pixel_spacing),
            np.float64(self.radar_grid.prf),
            np.float64(self.radar_grid.sensing_start),
            np.float64(self.ellipsoid.a),
            np.float64(self.ellipsoid.e2),
            np.int32(npixels),
            d_az_time, d_slant_range, d_n_conv,
        )

        # 读回结果
        az_time = np.empty(npixels, dtype=np.float64)
        slant_range = np.empty(npixels, dtype=np.float64)
        n_conv = np.zeros(1, dtype=np.uint32)
        cl.enqueue_copy(queue, az_time, d_az_time)
        cl.enqueue_copy(queue, slant_range, d_slant_range)
        cl.enqueue_copy(queue, n_conv, d_n_conv)
        queue.finish()

        return az_time, slant_range, int(n_conv[0])

    # ================================================================
    #  CPU/Numba 路径（参考 ISCE3 Geo2rdr.cpp 的 OMP 并行模式）
    # ================================================================

    def _run_numba_block(self, xyz_flat, orbit_pos, orbit_vel, orbit_time):
        """
        单块 CPU 计算（Numba JIT 并行）。

        对应 ISCE3 Geo2rdr.cpp 的 #pragma omp parallel for 循环。
        算法逻辑与 OpenCL kernel 完全一致（同源 ISCE3 Geo2Rdr.icc）。
        """
        from c2sar.geometry._geo2rdr_cpu import geo2rdr_batch_numba
        return geo2rdr_batch_numba(
            xyz_flat, orbit_pos, orbit_vel, orbit_time,
            self.ellipsoid.a, self.ellipsoid.e2,
            self.radar_grid.wavelength,
            self.threshold, self.max_iter,
        )

    # ================================================================
    #  辅助方法
    # ================================================================

    def _read_topo_block(self, topo_raster: Raster,
                         line_start: int, line_end: int) -> np.ndarray:
        """读取 topo 栅格中一个块的 xyz 数据，返回 [H, W, 3]。"""
        x = topo_raster.read_block(line_start, line_end, band=1)
        y = topo_raster.read_block(line_start, line_end, band=2)
        z = topo_raster.read_block(line_start, line_end, band=3)
        return np.stack([x, y, z], axis=-1)
```

### 6.2 Orbit 类（唯一来源）

```python
# c2sar/core/orbit.py
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from c2sar.core.types import StateVector, OrbitData
import logging

logger = logging.getLogger(__name__)


class OrbitInterpMethod:
    HERMITE = "hermite"
    LEGENDRE = "legendre"


class Orbit:
    """
    轨道插值器 — 全项目唯一来源。

    整合自现有 geosar.py 和 baseline.py 中重复的 OrbitInterpolator 类。
    参考 ISCE3 的 isce3::core::Orbit 设计。
    """

    def __init__(self, orbit_data: OrbitData,
                 interp_method: str = OrbitInterpMethod.HERMITE):
        self.orbit_data = orbit_data
        self.interp_method = interp_method

        # 将状态向量转换为数组形式（提高插值性能）
        self._times = np.array([
            (sv.time - orbit_data.reference_epoch).total_seconds()
            for sv in orbit_data.state_vectors
        ])
        self._positions = np.array([sv.position for sv in orbit_data.state_vectors])  # [M, 3]
        self._velocities = np.array([sv.velocity for sv in orbit_data.state_vectors]) # [M, 3]

    def interpolate(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """
        在给定时间 t 处插值轨道状态。

        Parameters
        ----------
        t : float
            相对于 reference_epoch 的秒数

        Returns
        -------
        (position, velocity) : tuple[ndarray, ndarray]
            ECEF 坐标系下的位置 [x,y,z] (米) 和速度 [vx,vy,vz] (米/秒)
        """
        if self.interp_method == OrbitInterpMethod.HERMITE:
            return self._hermite_interpolate(t)
        elif self.interp_method == OrbitInterpMethod.LEGENDRE:
            return self._legendre_interpolate(t)
        else:
            raise ValueError(f"Unknown interpolation method: {self.interp_method}")

    def interpolate_batch(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """批量轨道插值（用于 geo2rdr 等批量计算）。"""
        positions = np.empty((len(times), 3), dtype=np.float64)
        velocities = np.empty((len(times), 3), dtype=np.float64)
        for i, t in enumerate(times):
            positions[i], velocities[i] = self.interpolate(t)
        return positions, velocities

    def get_positions_array(self) -> np.ndarray:
        """返回所有状态向量的位置数组 [M, 3]。"""
        return self._positions.copy()

    def get_velocities_array(self) -> np.ndarray:
        """返回所有状态向量的速度数组 [M, 3]。"""
        return self._velocities.copy()

    def get_times_array(self) -> np.ndarray:
        """返回所有状态向量的时间数组 [M]（秒）。"""
        return self._times.copy()

    @property
    def time_range(self) -> tuple[float, float]:
        return (self._times[0], self._times[-1])

    def crop(self, t_start: float, t_end: float, npad: int = 0) -> Orbit:
        """
        裁剪轨道到指定时间范围（参考 ISCE3 Orbit::crop）。
        """
        mask = (self._times >= t_start) & (self._times <= t_end)
        # 扩展 npad 个状态向量
        indices = np.where(mask)[0]
        if len(indices) == 0:
            raise ValueError(f"No state vectors in range [{t_start}, {t_end}]")
        i_start = max(0, indices[0] - npad)
        i_end = min(len(self._times), indices[-1] + npad + 1)

        cropped_svs = self.orbit_data.state_vectors[i_start:i_end]
        cropped_orbit_data = OrbitData(
            state_vectors=cropped_svs,
            reference_epoch=self.orbit_data.reference_epoch,
            interp_method=self.orbit_data.interp_method,
            orbit_type=self.orbit_data.orbit_type,
        )
        return Orbit(cropped_orbit_data, self.interp_method)

    def _hermite_interpolate(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """三阶 Hermite 插值（从现有代码整合）。"""
        # 找到包含 t 的区间
        idx = np.searchsorted(self._times, t) - 1
        idx = max(0, min(idx, len(self._times) - 2))

        t0 = self._times[idx]
        t1 = self._times[idx + 1]
        dt = t1 - t0
        tau = (t - t0) / dt

        # Hermite 基函数
        h00 = (1 + 2 * tau) * (1 - tau) ** 2
        h10 = tau * (1 - tau) ** 2
        h01 = tau ** 2 * (3 - 2 * tau)
        h11 = tau ** 2 * (tau - 1)

        p0 = self._positions[idx]
        p1 = self._positions[idx + 1]
        v0 = self._velocities[idx] * dt
        v1 = self._velocities[idx + 1] * dt

        position = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1

        # 速度 = d(position)/dt
        dh00 = 6 * tau * (tau - 1) / dt
        dh10 = (1 - 4 * tau + 3 * tau ** 2)
        dh01 = -6 * tau * (tau - 1) / dt
        dh11 = tau * (3 * tau - 2)

        velocity = dh00 * p0 + dh10 * self._velocities[idx] + dh01 * p1 + dh11 * self._velocities[idx + 1]

        return position, velocity

    def _legendre_interpolate(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """八阶 Legendre 多项式插值（参考 ISCE3 OrbitInterpMethod::Legendre）。"""
        # TODO: 实现
        raise NotImplementedError("Legendre interpolation not yet implemented")
```

### 6.3 OpenCL Kernel 完整设计（geo2rdr.cl）

以下是从 ISCE3 `.icc` 和 `.h` 源码逐函数翻译的 OpenCL C99 kernel 完整设计。
每个函数注释标注了对应的 ISCE3 源文件和行号。

```c
// c2sar/backend/kernels/geo2rdr.cl
//
// geo2rdr OpenCL kernel — 从 ISCE3 C++ 源码翻译
//
// 源文件映射:
//   r_east()                ← core/Ellipsoid.h:155-158
//   llh_to_xyz()            ← core/Ellipsoid.h:196-208
//   xyz_to_llh()            ← core/Ellipsoid.h:210-238
//   hermite_orbit_interp()  ← core/detail/InterpolateOrbit.icc:15-109
//   update_aztime()         ← geometry/detail/Geo2Rdr.icc:53-112
//   doppler_aztime_diff()   ← geometry/detail/Geo2Rdr.icc:14-48
//   geo2rdr_kernel()        ← geometry/detail/Geo2Rdr.icc:117-179

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#define NULL_VALUE -1000000.0
#define NUM_AZTIME_TEST 15     // 参考 ISCE3 Geo2Rdr.icc:62


// ================================================================
//  1. 椭球体函数 (from core/Ellipsoid.h)
// ================================================================

/**
 * 东向曲率半径。
 * 原型: Ellipsoid::rEast(double lat) → Ellipsoid.h:155-158
 */
inline double r_east(double lat, double a, double e2) {
    double sinlat = sin(lat);
    return a / sqrt(1.0 - e2 * sinlat * sinlat);
}

/**
 * 大地坐标 → ECEF 直角坐标。
 * 原型: Ellipsoid::lonLatToXyz(llh, xyz) → Ellipsoid.h:196-208
 *
 * llh = {经度(rad), 纬度(rad), 高程(m)}
 * xyz = {x, y, z} ECEF (m)
 */
inline void llh_to_xyz(double lon, double lat, double h,
                       double a, double e2,
                       double* x, double* y, double* z) {
    double re = r_east(lat, a, e2);
    double coslat = cos(lat);
    *x = (re + h) * coslat * cos(lon);
    *y = (re + h) * coslat * sin(lon);
    *z = (re * (1.0 - e2) + h) * sin(lat);
}

/**
 * ECEF 直角坐标 → 大地坐标（Vermeille 方法）。
 * 原型: Ellipsoid::xyzToLonLat(xyz, llh) → Ellipsoid.h:210-238
 */
inline void xyz_to_llh(double px, double py, double pz,
                       double a, double e2,
                       double* lon, double* lat, double* h) {
    double e4 = e2 * e2;
    double a2 = a * a;
    double p = (px * px + py * py) / a2;
    double q = ((1.0 - e2) * pz * pz) / a2;
    double r = (p + q - e4) / 6.0;
    double s = (e4 * p * q) / (4.0 * r * r * r);
    double t = pow(1.0 + s + sqrt(s * (2.0 + s)), 1.0 / 3.0);
    double u = r * (1.0 + t + 1.0 / t);
    double rv = sqrt(u * u + e4 * q);
    double w = e2 * (u + rv - q) / (2.0 * rv);
    double k = sqrt(u + rv + w * w) - w;
    double d = k * sqrt(px * px + py * py) / (k + e2);

    *lat = atan2(pz, d);
    *lon = atan2(py, px);
    *h = (k + e2 - 1.0) * sqrt(d * d + pz * pz) / k;
}


// ================================================================
//  2. 轨道 Hermite 插值 (from core/detail/InterpolateOrbit.icc:15-109)
// ================================================================

/**
 * 4 点 Hermite 轨道插值。
 * 原型: interpolateOrbitHermite(pos, vel, orbit, t)
 *
 * 输入:
 *   orb_t[M]:       轨道状态向量时刻数组 (秒, 相对 reference_epoch)
 *   orb_pos[M*3]:   轨道位置 {x,y,z} 数组 (米, ECEF)
 *   orb_vel[M*3]:   轨道速度 {vx,vy,vz} 数组 (米/秒)
 *   n_orbit:        状态向量数量 M
 *   t:              目标插值时刻 (秒)
 *
 * 输出:
 *   pos[3], vel[3]: 插值后的位置与速度
 */
inline void hermite_orbit_interp(
    __global const double* orb_t,
    __global const double* orb_pos,
    __global const double* orb_vel,
    int n_orbit, double t,
    double* pos, double* vel)
{
    // 二分搜索找到包含 t 的区间（参考 ISCE3 orbit.time().search(t) - 2）
    int idx = 0;
    for (int i = 0; i < n_orbit; i++) {
        if (orb_t[i] <= t) idx = i;
    }
    idx = idx - 1;  // search(t) - 2 等价
    if (idx < 0) idx = 0;
    if (idx > n_orbit - 4) idx = n_orbit - 4;

    // f1[i] = t - orb_t[idx+i]  (InterpolateOrbit.icc:23-25)
    double f1[4];
    for (int i = 0; i < 4; i++) {
        f1[i] = t - orb_t[idx + i];
    }

    // f0[i] = 1 - 2*sum*(t - orb_t[idx+i])  (InterpolateOrbit.icc:28-37)
    double f0[4];
    for (int i = 0; i < 4; i++) {
        double s = 0.0;
        for (int j = 0; j < 4; j++) {
            if (j == i) continue;
            s += 1.0 / (orb_t[idx + i] - orb_t[idx + j]);
        }
        f0[i] = 1.0 - 2.0 * s * (t - orb_t[idx + i]);
    }

    // h[i] = Lagrange 基函数  (InterpolateOrbit.icc:39-48)
    double h[4];
    for (int i = 0; i < 4; i++) {
        h[i] = 1.0;
        for (int j = 0; j < 4; j++) {
            if (j == i) continue;
            h[i] *= (t - orb_t[idx + j]) / (orb_t[idx + i] - orb_t[idx + j]);
        }
    }

    // 插值位置  (InterpolateOrbit.icc:51-58)
    pos[0] = 0.0; pos[1] = 0.0; pos[2] = 0.0;
    for (int i = 0; i < 4; i++) {
        double w = h[i] * h[i];
        int k = (idx + i) * 3;
        for (int c = 0; c < 3; c++) {
            pos[c] += w * (orb_pos[k + c] * f0[i] + orb_vel[k + c] * f1[i]);
        }
    }

    // hdot[i] = dh/dt  (InterpolateOrbit.icc:66-80)
    double hdot[4];
    for (int i = 0; i < 4; i++) {
        hdot[i] = 0.0;
        for (int j = 0; j < 4; j++) {
            if (j == i) continue;
            double prod = 1.0 / (orb_t[idx + i] - orb_t[idx + j]);
            for (int kk = 0; kk < 4; kk++) {
                if (kk == i || kk == j) continue;
                prod *= (t - orb_t[idx + kk]) / (orb_t[idx + i] - orb_t[idx + kk]);
            }
            hdot[i] += prod;
        }
    }

    // g1, g0 系数  (InterpolateOrbit.icc:82-98)
    double g1[4], g0[4];
    for (int i = 0; i < 4; i++) {
        g1[i] = h[i] + 2.0 * hdot[i] * (t - orb_t[idx + i]);
        double s = 0.0;
        for (int j = 0; j < 4; j++) {
            if (j == i) continue;
            s += 1.0 / (orb_t[idx + i] - orb_t[idx + j]);
        }
        g0[i] = 2.0 * (f0[i] * hdot[i] - s * h[i]);
    }

    // 插值速度  (InterpolateOrbit.icc:101-106)
    vel[0] = 0.0; vel[1] = 0.0; vel[2] = 0.0;
    for (int i = 0; i < 4; i++) {
        int k = (idx + i) * 3;
        for (int c = 0; c < 3; c++) {
            vel[c] += h[i] * (orb_pos[k + c] * g0[i] + orb_vel[k + c] * g1[i]);
        }
    }
}


// ================================================================
//  3. 粗搜索初始方位时间 (from geometry/detail/Geo2Rdr.icc:53-112)
// ================================================================

/**
 * 在轨道时间跨度内搜索使斜距最小的方位时刻作为初始猜测。
 * 原型: updateAztime(&t, orbit, xyz, side, rmin, rmax)
 *
 * 简化说明:
 * - 省略了 look side 检查（Python 端预检查）
 * - 省略了 rmin/rmax 范围检查（假设 DEM 在有效观测范围内）
 */
inline double update_aztime(
    __global const double* orb_t,
    __global const double* orb_pos,
    __global const double* orb_vel,
    int n_orbit,
    double t_start, double t_end,
    double target_x, double target_y, double target_z)
{
    double dt = (t_end - t_start) / (double)(NUM_AZTIME_TEST - 1);
    double r_closest = 1.0e16;
    double t_closest = -1000.0;

    for (int k = 0; k < NUM_AZTIME_TEST; k++) {
        double tt = t_start + k * dt;
        if (tt < t_start || tt > t_end) continue;

        // 插值轨道
        double sat_pos[3], sat_vel[3];
        hermite_orbit_interp(orb_t, orb_pos, orb_vel, n_orbit, tt,
                             sat_pos, sat_vel);

        // 计算斜距
        double dx = target_x - sat_pos[0];
        double dy = target_y - sat_pos[1];
        double dz = target_z - sat_pos[2];
        double r = sqrt(dx * dx + dy * dy + dz * dz);

        if (r < r_closest) {
            r_closest = r;
            t_closest = tt;
        }
    }

    // 没找到则用中间时刻
    if (t_closest < 0.0) {
        t_closest = (t_start + t_end) * 0.5;
    }
    return t_closest;
}


// ================================================================
//  4. 零多普勒 Newton 步长 (from geometry/detail/Geo2Rdr.icc:14-48)
// ================================================================

/**
 * 计算零多普勒条件下的 Newton-Raphson 步长。
 * 原型: computeDopplerAztimeDiff(&dt, t, r, rvec, vel, doppler, wvl, dr)
 *
 * 零多普勒简化:
 *   fdop = 0,  fdopder = 0
 *   → fn = dot(R, V)
 *   → fnprime = -dot(V, V)
 *   → dt = -dot(R, V) / dot(V, V)
 *
 * 非零多普勒版本可通过传入 doppler 系数数组扩展。
 */
inline double doppler_aztime_diff_zero(
    double rx, double ry, double rz,
    double vx, double vy, double vz)
{
    double dopfact = rx * vx + ry * vy + rz * vz;  // dot(R, V)
    double v2 = vx * vx + vy * vy + vz * vz;       // dot(V, V)
    return dopfact / (-v2);                         // fn / fnprime
}


// ================================================================
//  5. 主 Kernel (from geometry/detail/Geo2Rdr.icc:117-179
//                + cuda/geometry/gpuGeo2rdr.cu:28-90)
// ================================================================

/**
 * geo2rdr 主 kernel — 每个 work-item 处理一个 DEM 像素。
 *
 * 算法流程 (与 ISCE3 Geo2Rdr.icc:117-179 完全一致):
 * 1. LLH → ECEF (lonLatToXyz)
 * 2. 粗搜索初始方位时间 (updateAztime)
 * 3. Newton-Raphson 迭代:
 *    a. t -= dt
 *    b. 插值轨道位置/速度
 *    c. 计算斜距 R = xyz - sat_pos
 *    d. 计算 Newton 步长 dt
 *    e. |dt| < threshold → 收敛
 *
 * 输入 xyz 可以是 LLH (lon/lat/h) 或 ECEF，通过 is_llh 标志控制。
 * 当前版本假设输入为 LLH (弧度)。
 */
__kernel void geo2rdr_kernel(
    __global const double* xyz,          // [N*3] DEM 点 (lon,lat,h rad/rad/m)
    __global const double* orb_pos,      // [M*3] 轨道位置
    __global const double* orb_vel,      // [M*3] 轨道速度
    __global const double* orb_t,        // [M]   轨道时刻
    const int n_orbit,                   // M
    const double t_start,                // 轨道起始时刻
    const double t_end,                  // 轨道终止时刻
    const double wavelength,             // 雷达波长 (m)
    const double threshold,              // 收敛阈值 (s), 默认 1e-8
    const int max_iter,                  // 最大迭代次数, 默认 50
    const double near_range,             // 首列斜距 (m)
    const double range_spacing,          // 距离像素间距 (m)
    const double prf,                    // 脉冲重复频率 (Hz)
    const double sensing_start,          // 首行方位时间 (s)
    const double a,                      // WGS84 半长轴 (m)
    const double e2,                     // WGS84 第一偏心率^2
    const int n_points,                  // N (总像素数)
    __global double* out_aztime,         // [N] 输出方位时间
    __global double* out_slant_range,    // [N] 输出斜距
    __global unsigned int* n_converged   // [1]  原子收敛计数
) {
    int idx = get_global_id(0);
    if (idx >= n_points) return;

    // ---- Step 1: 读取 LLH，转换为 ECEF ----
    double lon = xyz[idx * 3 + 0];
    double lat = xyz[idx * 3 + 1];
    double h   = xyz[idx * 3 + 2];

    double target_x, target_y, target_z;
    llh_to_xyz(lon, lat, h, a, e2, &target_x, &target_y, &target_z);

    // ---- Step 2: 粗搜索初始方位时间 (参考 Geo2Rdr.icc:132-137) ----
    double t = update_aztime(orb_t, orb_pos, orb_vel, n_orbit,
                             t_start, t_end,
                             target_x, target_y, target_z);

    // ---- Step 3: Newton-Raphson 迭代 (参考 Geo2Rdr.icc:140-175) ----
    double dt_step = 0.0;
    int converged = 0;

    for (int iter = 0; iter < max_iter; iter++) {
        // 3a. 应用 Newton 步长 (Geo2Rdr.icc:146)
        t -= dt_step;

        // 3b. 插值轨道 (Geo2Rdr.icc:149-150)
        double sat_pos[3], sat_vel[3];
        hermite_orbit_interp(orb_t, orb_pos, orb_vel, n_orbit, t,
                             sat_pos, sat_vel);

        // 3c. 计算斜距向量 R = target - sat (Geo2Rdr.icc:153-154)
        double rx = target_x - sat_pos[0];
        double ry = target_y - sat_pos[1];
        double rz = target_z - sat_pos[2];
        double slant_r = sqrt(rx * rx + ry * ry + rz * rz);

        // 3d. 计算 Newton 步长 (零多普勒) (Geo2Rdr.icc:165-166)
        dt_step = doppler_aztime_diff_zero(rx, ry, rz,
                                            sat_vel[0], sat_vel[1], sat_vel[2]);

        // 3e. 收敛判定 (Geo2Rdr.icc:172-174)
        if (fabs(dt_step) < threshold) {
            out_aztime[idx] = t;
            out_slant_range[idx] = slant_r;
            converged = 1;
            break;
        }
    }

    // 未收敛则标记 NULL (参考 gpuGeo2rdr.cu:79-85)
    if (!converged) {
        out_aztime[idx] = NULL_VALUE;
        out_slant_range[idx] = NULL_VALUE;
    }

    // 原子更新收敛计数 (参考 gpuGeo2rdr.cu:88)
    atomic_add(n_converged, (unsigned int)converged);
}
```

**kernel 代码行数统计**：

| 函数 | 行数 | ISCE3 对应 |
|------|------|-----------|
| `r_east()` | 4 | `Ellipsoid.h:155-158` |
| `llh_to_xyz()` | 7 | `Ellipsoid.h:196-208` |
| `xyz_to_llh()` | 18 | `Ellipsoid.h:210-238` (备用，kernel 内未直接使用) |
| `hermite_orbit_interp()` | 80 | `InterpolateOrbit.icc:15-109` |
| `update_aztime()` | 30 | `Geo2Rdr.icc:53-112` |
| `doppler_aztime_diff_zero()` | 5 | `Geo2Rdr.icc:14-48` (零多普勒简化) |
| `geo2rdr_kernel()` | 55 | `Geo2Rdr.icc:117-179` + `gpuGeo2rdr.cu:28-90` |
| **总计** | **~200** | 含注释 ~350 行 |

### 6.4 CPU Numba 对应实现（_geo2rdr_cpu.py）

Numba JIT 实现与 OpenCL kernel 使用 **同一算法**（都翻译自 ISCE3 Geo2Rdr.icc），确保 CPU/GPU 结果一致。

```python
# c2sar/geometry/_geo2rdr_cpu.py
"""
CPU geo2rdr 核心算法 — Numba JIT 加速。

与 OpenCL kernel (geo2rdr.cl) 算法完全一致，均翻译自 ISCE3 Geo2Rdr.icc。
差异仅在并行化方式：
- CPU: Numba @njit(parallel=True) + prange
- GPU: OpenCL get_global_id(0) 一维并行
"""
from numba import njit, prange
import numpy as np

NUM_AZTIME_TEST = 15
NULL_VALUE = -1e6


@njit(cache=True)
def _hermite_interp(orb_t, orb_pos, orb_vel, n_orbit, t):
    """4 点 Hermite 轨道插值（对应 geo2rdr.cl::hermite_orbit_interp）。"""
    # 找包含 t 的区间
    idx = 0
    for i in range(n_orbit):
        if orb_t[i] <= t:
            idx = i
    idx = idx - 1
    if idx < 0:
        idx = 0
    if idx > n_orbit - 4:
        idx = n_orbit - 4

    # f1, f0, h 系数 — 与 OpenCL kernel 完全一致
    f1 = np.empty(4)
    for i in range(4):
        f1[i] = t - orb_t[idx + i]

    f0 = np.empty(4)
    for i in range(4):
        s = 0.0
        for j in range(4):
            if j != i:
                s += 1.0 / (orb_t[idx + i] - orb_t[idx + j])
        f0[i] = 1.0 - 2.0 * s * f1[i]

    h = np.empty(4)
    for i in range(4):
        h[i] = 1.0
        for j in range(4):
            if j != i:
                h[i] *= (t - orb_t[idx + j]) / (orb_t[idx + i] - orb_t[idx + j])

    pos = np.zeros(3)
    for i in range(4):
        w = h[i] * h[i]
        for c in range(3):
            pos[c] += w * (orb_pos[idx + i, c] * f0[i] + orb_vel[idx + i, c] * f1[i])

    # velocity 部分
    hdot = np.zeros(4)
    for i in range(4):
        for j in range(4):
            if j == i:
                continue
            prod = 1.0 / (orb_t[idx + i] - orb_t[idx + j])
            for k in range(4):
                if k == i or k == j:
                    continue
                prod *= (t - orb_t[idx + k]) / (orb_t[idx + i] - orb_t[idx + k])
            hdot[i] += prod

    vel = np.zeros(3)
    for i in range(4):
        g1 = h[i] + 2.0 * hdot[i] * f1[i]
        s = 0.0
        for j in range(4):
            if j != i:
                s += 1.0 / (orb_t[idx + i] - orb_t[idx + j])
        g0 = 2.0 * (f0[i] * hdot[i] - s * h[i])
        for c in range(3):
            vel[c] += h[i] * (orb_pos[idx + i, c] * g0 + orb_vel[idx + i, c] * g1)

    return pos, vel


@njit(parallel=True, cache=True)
def geo2rdr_batch_numba(xyz_flat, orbit_pos, orbit_vel, orbit_time,
                        a, e2, wavelength, threshold, max_iter):
    """
    批量 geo2rdr — Numba JIT 并行。

    对应 ISCE3 Geo2rdr.cpp 的 #pragma omp parallel for 循环。
    算法与 geo2rdr.cl kernel 完全一致。

    Returns: (az_time[N], slant_range[N], n_converged)
    """
    n = xyz_flat.shape[0]
    n_orbit = len(orbit_time)
    t_start = orbit_time[0]
    t_end = orbit_time[-1]

    az_time = np.empty(n, dtype=np.float64)
    slant_range = np.empty(n, dtype=np.float64)
    converged_count = 0

    for i in prange(n):
        lon = xyz_flat[i, 0]
        lat = xyz_flat[i, 1]
        h = xyz_flat[i, 2]

        # LLH → ECEF
        re = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        tx = (re + h) * np.cos(lat) * np.cos(lon)
        ty = (re + h) * np.cos(lat) * np.sin(lon)
        tz = (re * (1.0 - e2) + h) * np.sin(lat)

        # 粗搜索
        dt_search = (t_end - t_start) / (NUM_AZTIME_TEST - 1)
        r_closest = 1.0e16
        t_closest = -1000.0
        for k in range(NUM_AZTIME_TEST):
            tt = t_start + k * dt_search
            sp, sv = _hermite_interp(orbit_time, orbit_pos, orbit_vel, n_orbit, tt)
            dx, dy, dz = tx - sp[0], ty - sp[1], tz - sp[2]
            r = np.sqrt(dx * dx + dy * dy + dz * dz)
            if r < r_closest:
                r_closest = r
                t_closest = tt
        if t_closest < 0.0:
            t_closest = (t_start + t_end) * 0.5
        t = t_closest

        # Newton-Raphson
        dt_step = 0.0
        conv = False
        for _iter in range(max_iter):
            t -= dt_step
            sp, sv = _hermite_interp(orbit_time, orbit_pos, orbit_vel, n_orbit, t)
            rx, ry, rz = tx - sp[0], ty - sp[1], tz - sp[2]
            sr = np.sqrt(rx * rx + ry * ry + rz * rz)
            dopfact = rx * sv[0] + ry * sv[1] + rz * sv[2]
            v2 = sv[0] * sv[0] + sv[1] * sv[1] + sv[2] * sv[2]
            dt_step = dopfact / (-v2)
            if abs(dt_step) < threshold:
                az_time[i] = t
                slant_range[i] = sr
                conv = True
                break

        if not conv:
            az_time[i] = NULL_VALUE
            slant_range[i] = NULL_VALUE

        if conv:
            converged_count += 1

    return az_time, slant_range, converged_count
```

---

## 7. Pipeline 编排层

### 7.1 设计思路

**参考 ISCE3 的 `insar.py`**：ISCE3 用一个 `run(cfg, out_paths, run_steps)` 函数，通过 `run_steps` dict 控制每个步骤是否执行。简单直接，但不够灵活（步骤不可组合、不易扩展）。

**C2SAR 改进**：采用 Step 注册 + Pipeline runner 模式，保持简单的同时增加灵活性。

### 7.2 Pipeline 配置

```python
# c2sar/pipeline/config.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
import yaml
import logging

logger = logging.getLogger(__name__)


@dataclass
class ProcessingConfig:
    """处理参数配置。"""
    # 多视参数
    range_looks: int = 4
    azimuth_looks: int = 1

    # 配准参数
    coarse_window_size: int = 64
    fine_window_size: int = 32
    fine_grid_step: int = 100
    resample_method: str = "sinc"  # "sinc" | "bilinear"

    # 干涉参数
    filter_type: str = "goldstein"  # "goldstein" | "none"
    filter_alpha: float = 0.5
    coherence_window: int = 5

    # 解缠参数
    unwrap_method: str = "snaphu"   # "snaphu" | "icu"
    snaphu_cost_mode: str = "smooth"

    # 地理编码参数
    geocode_method: str = "sinc"
    output_epsg: int = 4326

    # geo2rdr 参数
    geo2rdr_threshold: float = 1e-8
    geo2rdr_max_iter: int = 50
    geo2rdr_lines_per_block: int = 1000


@dataclass
class WorkerConfig:
    """计算资源配置。"""
    backend: str = "auto"        # "auto" | "numpy" | "opencl"
    gpu_platform_id: int = 0
    gpu_device_id: int = 0
    num_workers: int = 4         # CPU 并行工作进程数
    max_memory_gb: float = 8.0   # 最大内存使用量


@dataclass
class IOConfig:
    """I/O 路径配置。"""
    master_slc: str = ""
    slave_slc: str = ""
    sensor: str = ""              # "sentinel1" | "lutan1" | "dj1"
    dem_file: Optional[str] = None
    master_orbit: Optional[str] = None
    slave_orbit: Optional[str] = None
    output_dir: str = "./output"
    scratch_dir: str = "./scratch"


@dataclass
class PipelineConfig:
    """
    完整的 Pipeline 配置。

    对应 ISCE3 的 RunConfig，但更轻量。
    支持 YAML 加载和 schema 校验。
    """
    io: IOConfig = field(default_factory=IOConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)

    # 步骤开关（对应 ISCE3 的 run_steps）
    steps: dict[str, bool] = field(default_factory=lambda: {
        "multilook": True,
        "dem_prep": True,
        "registration": True,
        "geometry": True,
        "baseline": True,
        "interferometry": True,
        "unwrap": True,
        "geocode": True,
    })

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        """从 YAML 文件加载配置。"""
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        # TODO: schema 校验
        return cls(
            io=IOConfig(**raw.get("io", {})),
            processing=ProcessingConfig(**raw.get("processing", {})),
            worker=WorkerConfig(**raw.get("worker", {})),
            steps=raw.get("steps", cls.__dataclass_fields__["steps"].default_factory()),
        )

    def to_yaml(self, path: str | Path) -> None:
        """导出配置到 YAML 文件。"""
        from dataclasses import asdict
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False, allow_unicode=True)
```

### 7.3 Pipeline Runner

```python
# c2sar/pipeline/runner.py
from __future__ import annotations
from typing import Callable
from pathlib import Path
from c2sar.pipeline.config import PipelineConfig
from c2sar.backend import select_backend
import logging
import time

logger = logging.getLogger(__name__)


# 步骤类型：接收 cfg + context dict，返回更新后的 context
StepFunc = Callable[[PipelineConfig, dict], dict]

# 步骤注册表
_STEPS: dict[str, StepFunc] = {}


def register_step(name: str):
    """装饰器：注册处理步骤。"""
    def decorator(func: StepFunc):
        _STEPS[name] = func
        return func
    return decorator


# 默认步骤执行顺序
DEFAULT_STEP_ORDER = [
    "multilook",
    "dem_prep",
    "registration",
    "geometry",    # rdr2geo + geo2rdr
    "baseline",
    "interferometry",
    "unwrap",
    "geocode",
]


class Pipeline:
    """
    DInSAR 处理 Pipeline。

    参考 ISCE3 insar.py 的 run() 函数，但增加：
    - 步骤注册机制（可扩展）
    - 断点续处理（通过 context 状态持久化）
    - 后端自动选择
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.context: dict = {}  # 步骤间传递的上下文

    def run(self, start_from: str | None = None) -> dict:
        """
        执行 pipeline。

        Parameters
        ----------
        start_from : str, optional
            从指定步骤开始执行（用于断点续处理）
        """
        # 初始化计算后端
        backend = select_backend(
            self.config.worker.backend,
            platform_id=self.config.worker.gpu_platform_id,
            device_id=self.config.worker.gpu_device_id,
        )
        logger.info(f"Using compute backend: {backend.name}")

        # 初始化 context
        self.context = {
            "config": self.config,
            "scratch_dir": Path(self.config.io.scratch_dir),
            "output_dir": Path(self.config.io.output_dir),
        }

        # 确定执行步骤
        step_order = DEFAULT_STEP_ORDER
        if start_from:
            try:
                idx = step_order.index(start_from)
                step_order = step_order[idx:]
            except ValueError:
                raise ValueError(f"Unknown step: {start_from}")

        # 执行各步骤
        t_total = time.time()
        for step_name in step_order:
            if not self.config.steps.get(step_name, True):
                logger.info(f"Skipping step: {step_name} (disabled)")
                continue

            if step_name not in _STEPS:
                logger.warning(f"Step '{step_name}' not registered, skipping")
                continue

            logger.info(f"{'='*60}")
            logger.info(f"Starting step: {step_name}")
            t_step = time.time()

            try:
                self.context = _STEPS[step_name](self.config, self.context)
            except Exception as e:
                logger.error(f"Step '{step_name}' failed: {e}")
                # 保存 context 用于断点续处理
                self._save_context()
                raise

            elapsed = time.time() - t_step
            logger.info(f"Completed step: {step_name} in {elapsed:.1f}s")

        total_elapsed = time.time() - t_total
        logger.info(f"Pipeline complete in {total_elapsed:.1f}s")
        return self.context

    def _save_context(self):
        """保存 pipeline 上下文（用于断点续处理）。"""
        import json
        ctx_path = Path(self.config.io.scratch_dir) / ".pipeline_context.json"
        # 只保存可序列化的部分
        serializable = {k: str(v) for k, v in self.context.items()
                        if isinstance(v, (str, int, float, bool, Path))}
        with open(ctx_path, "w") as f:
            json.dump(serializable, f, indent=2)
```

### 7.4 步骤实现示例

```python
# c2sar/pipeline/steps.py
from c2sar.pipeline.runner import register_step
from c2sar.pipeline.config import PipelineConfig


@register_step("geometry")
def run_geometry(config: PipelineConfig, context: dict) -> dict:
    """几何建模步骤（rdr2geo + geo2rdr）。"""
    from c2sar.geometry.rdr2geo import Rdr2Geo
    from c2sar.geometry.geo2rdr import Geo2Rdr
    from c2sar.core.orbit import Orbit
    from c2sar.core.ellipsoid import WGS84
    from c2sar.io.raster import Raster

    # 从 context 获取上游产品
    master_product = context["master_product"]
    slave_product = context["slave_product"]

    # 构建 RadarGridParameters
    radar_grid = master_product.metadata.to_radar_grid()

    # 构建轨道
    master_orbit = Orbit(master_product.metadata.orbit)
    slave_orbit = Orbit(slave_product.metadata.orbit)

    # Step 1: rdr2geo (master)
    scratch = context["scratch_dir"] / "geometry"
    scratch.mkdir(parents=True, exist_ok=True)

    rdr2geo = Rdr2Geo(radar_grid, master_orbit, WGS84, context["dem_raster"])
    topo_path = rdr2geo.run(str(scratch / "rdr2geo"))

    # Step 2: geo2rdr (slave)
    slave_radar_grid = slave_product.metadata.to_radar_grid()
    geo2rdr = Geo2Rdr(
        slave_radar_grid, slave_orbit, WGS84,
        threshold=config.processing.geo2rdr_threshold,
        max_iter=config.processing.geo2rdr_max_iter,
        lines_per_block=config.processing.geo2rdr_lines_per_block,
    )
    topo_raster = Raster(topo_path)
    az_off_path, rg_off_path = geo2rdr.run(topo_raster, str(scratch / "geo2rdr"))

    # 更新 context
    context["topo_path"] = topo_path
    context["az_offset_path"] = az_off_path
    context["rg_offset_path"] = rg_off_path
    return context


@register_step("interferometry")
def run_interferometry(config: PipelineConfig, context: dict) -> dict:
    """干涉处理步骤。"""
    from c2sar.interferometry.interferogram import InterferogramGenerator
    from c2sar.interferometry.coherence import CoherenceCalculator
    from c2sar.interferometry.filter import GoldsteinFilter
    from c2sar.backend import get_backend

    backend = get_backend()
    master_slc = context["master_slc_resampled"]
    slave_slc = context["slave_slc_resampled"]

    # 生成干涉图
    ifg_gen = InterferogramGenerator(backend=backend)
    interferogram = ifg_gen.generate(master_slc, slave_slc)

    # 计算相干性
    coh_calc = CoherenceCalculator(
        window_size=config.processing.coherence_window,
        backend=backend,
    )
    coherence = coh_calc.calculate(master_slc, slave_slc)

    # 滤波
    if config.processing.filter_type == "goldstein":
        filt = GoldsteinFilter(alpha=config.processing.filter_alpha, backend=backend)
        interferogram_filtered = filt.filter(interferogram, coherence)
    else:
        interferogram_filtered = interferogram

    context["interferogram"] = interferogram_filtered
    context["coherence"] = coherence
    return context
```

---

## 8. TOPS 处理设计

### 8.1 TOPS 与 Stripmap 的差异处理

**参考 ISCE3**：ISCE3 在 `focus.py` 中处理 TOPS burst focusing/ESD/deramping，在 `resample_slc.py` 中处理 burst stitching。

**C2SAR 设计**：TOPS 特有逻辑封装在 `sensors/sentinel1/tops.py` 中，通过 sensor adapter 的 `preprocess()` 方法注入 pipeline。

```python
# c2sar/sensors/sentinel1/tops.py
"""
Sentinel-1 TOPS 特有处理。

包含：
- burst 拆分与匹配
- deramping（去除方位向调频斜率）
- ESD 配准（增强谱分集）
- burst 拼接/swath 合并
"""
import numpy as np
from c2sar.core.types import SLCProduct, BurstInfo
from c2sar.backend import get_backend
import logging

logger = logging.getLogger(__name__)


def match_bursts(master: SLCProduct, slave: SLCProduct,
                 overlap_threshold: float = 0.5) -> list[tuple[int, int]]:
    """
    匹配主从影像的 burst 对。

    根据方位时间重叠度匹配，返回 (master_burst_idx, slave_burst_idx) 列表。
    """
    ...


def deramp_burst(slc_data: np.ndarray, burst_info: BurstInfo,
                 radar_params) -> np.ndarray:
    """
    单个 burst 的 deramping。

    去除 TOPS 模式的方位向线性调频，使 burst 可以像 Stripmap 一样配准。
    """
    backend = get_backend()
    n_lines, n_samples = slc_data.shape

    # 计算 deramping 相位
    az_time = np.linspace(0, n_lines / radar_params.prf, n_lines)
    deramp_phase = np.exp(-1j * np.pi * burst_info.azimuth_fm_rate
                          * az_time[:, np.newaxis] ** 2)

    return backend.multiply(slc_data, deramp_phase)


def esd_estimate(master_burst: np.ndarray, slave_burst: np.ndarray,
                 overlap_region: tuple[int, int]) -> float:
    """
    ESD（Enhanced Spectral Diversity）偏移估计。

    利用 burst 重叠区域的相位差异估计亚像素方位偏移。
    参考 ISCE3 focus.py 中的 ESD 实现。
    """
    ...


def stitch_bursts(bursts: list[np.ndarray],
                  burst_infos: list[BurstInfo]) -> np.ndarray:
    """
    拼接多个 burst 为连续的 SLC 条带。

    处理 burst 间的相位不连续性。
    """
    ...


def merge_swaths(swaths: list[np.ndarray],
                 swath_ids: list[str]) -> np.ndarray:
    """
    合并多个 swath（IW1 + IW2 + IW3）。
    """
    ...
```

### 8.2 TOPS Pipeline 与 Stripmap 的分支点

```python
# 在 registration pipeline 步骤中：
@register_step("registration")
def run_registration(config: PipelineConfig, context: dict) -> dict:
    master_product: SLCProduct = context["master_product"]

    if master_product.metadata.sensor_mode in ("IW", "EW"):
        # TOPS 模式：需要 burst-level 配准 + ESD
        return _run_tops_registration(config, context)
    else:
        # Stripmap 模式：标准粗配准 + 精配准
        return _run_stripmap_registration(config, context)
```

---

## 9. I/O 抽象层

### 9.1 Raster 类

```python
# c2sar/io/raster.py
"""
轻量 GDAL Raster 封装。

参考 ISCE3 的 isce3::io::Raster（C++ GDAL wrapper），
但用纯 Python 实现，保持轻量。
"""
import numpy as np
from osgeo import gdal
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class Raster:
    """
    栅格数据访问类。

    支持：
    - 多波段读取/写入
    - 分块读取（大文件不全部加载到内存）
    - GeoTIFF、VRT、ENVI 等格式
    - 地理参考信息
    """

    def __init__(self, path: str, mode: str = "r"):
        self.path = str(path)
        self.mode = mode
        self._ds: Optional[gdal.Dataset] = None
        self._open()

    def _open(self):
        if self.mode == "r":
            self._ds = gdal.Open(self.path, gdal.GA_ReadOnly)
        else:
            self._ds = gdal.Open(self.path, gdal.GA_Update)
        if self._ds is None:
            raise FileNotFoundError(f"Cannot open raster: {self.path}")

    @property
    def n_lines(self) -> int:
        return self._ds.RasterYSize

    @property
    def n_samples(self) -> int:
        return self._ds.RasterXSize

    @property
    def n_bands(self) -> int:
        return self._ds.RasterCount

    @property
    def epsg(self) -> int:
        from osgeo import osr
        srs = osr.SpatialReference(wkt=self._ds.GetProjection())
        return int(srs.GetAuthorityCode(None) or 0)

    def read(self, band: int = 1) -> np.ndarray:
        """读取整个波段。"""
        return self._ds.GetRasterBand(band).ReadAsArray()

    def read_block(self, line_start: int, line_end: int,
                   sample_start: int = 0, sample_end: int = -1,
                   band: int = 1) -> np.ndarray:
        """分块读取。"""
        if sample_end == -1:
            sample_end = self.n_samples
        width = sample_end - sample_start
        height = line_end - line_start
        return self._ds.GetRasterBand(band).ReadAsArray(
            sample_start, line_start, width, height
        )

    @staticmethod
    def write(path: str, data: np.ndarray,
              geo_transform: Optional[tuple] = None,
              epsg: Optional[int] = None,
              driver: str = "GTiff") -> None:
        """写入栅格数据。"""
        if data.ndim == 2:
            data = data[np.newaxis, ...]  # [1, H, W]
        n_bands, height, width = data.shape

        dtype_map = {
            np.float32: gdal.GDT_Float32,
            np.float64: gdal.GDT_Float64,
            np.complex64: gdal.GDT_CFloat32,
            np.complex128: gdal.GDT_CFloat64,
            np.int16: gdal.GDT_Int16,
            np.int32: gdal.GDT_Int32,
        }
        gdal_dtype = dtype_map.get(data.dtype.type, gdal.GDT_Float64)

        drv = gdal.GetDriverByName(driver)
        ds = drv.Create(path, width, height, n_bands, gdal_dtype)
        if geo_transform:
            ds.SetGeoTransform(geo_transform)
        if epsg:
            from osgeo import osr
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(epsg)
            ds.SetProjection(srs.ExportToWkt())

        for i in range(n_bands):
            ds.GetRasterBand(i + 1).WriteArray(data[i])
        ds.FlushCache()
        ds = None

    def close(self):
        self._ds = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
```

---

## 10. 异常层次与日志

### 10.1 自定义异常

```python
# c2sar/exceptions.py

class C2SARError(Exception):
    """C2SAR 基础异常。"""
    pass


class SensorError(C2SARError):
    """传感器数据解析错误。"""
    pass


class RegistrationError(C2SARError):
    """配准处理错误。"""
    pass


class GeometryError(C2SARError):
    """几何计算错误（geo2rdr, rdr2geo 等）。"""
    pass


class InterferometryError(C2SARError):
    """干涉处理错误。"""
    pass


class UnwrapError(C2SARError):
    """解缠错误。"""
    pass


class BackendError(C2SARError):
    """计算后端错误（OpenCL 编译失败、设备不可用等）。"""
    pass


class ConfigError(C2SARError):
    """配置校验错误。"""
    pass
```

### 10.2 统一日志

```python
# c2sar/log.py
import logging
import sys

def setup_logging(level: str = "INFO", log_file: str | None = None):
    """
    配置统一日志系统，替换所有 print() 输出。

    参考 ISCE3 使用 journal 模块的模式，但用标准库 logging。
    """
    fmt = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=fmt,
        datefmt=datefmt,
        handlers=handlers,
    )
```

---

## 11. 轨道质量与多普勒一致性模块

### 11.1 问题背景

当前 C2SAR 对轨道和多普勒参数采用**零验证策略**——从 YAML 读取后直接传入处理链，不做任何质量检查。这对 Sentinel-1（提供高精度精密轨道 + 成熟的 DC 估计）问题不大，但对以下场景会导致严重错误：

| 卫星 | 问题 | 影响 |
|------|------|------|
| **LuTan-1** | `lt1_l1_processor.py` 将 DC 硬编码为 0（`fd1=0.0`），忽略了实际非零多普勒 | 配准偏差、geo2rdr 精度下降 |
| **LuTan-1** | 预报轨道精度远低于精密轨道（精密轨道 ~mm 级，预报轨道 ~m 级） | geo2rdr 定位误差可达数十米 |
| **DJ-1（天仪）** | 轨道状态向量可能含噪声/异常值 | 插值结果不稳定 |
| **通用** | PRF 与 DC 不一致（`|DC| > PRF/2`）无检测 | 方位向别名错误 |
| **通用** | 轨道数据缺失点/重复点无检测 | 插值器可能崩溃或给出错误结果 |

### 11.2 轨道质量检查模块 `core/orbit_qc.py`

```python
# c2sar/core/orbit_qc.py
"""轨道数据质量检查与平滑。"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class OrbitSource(Enum):
    """轨道来源等级（精度从高到低）。"""
    PRECISE = "precise"         # 精密轨道（事后处理，延迟 2-3 周）
    RESTITUTED = "restituted"   # 快速轨道（延迟数小时至数天）
    PREDICTED = "predicted"     # 预报轨道（实时可用，精度最低）
    ONBOARD = "onboard"         # 星载导航解（精度未知）
    UNKNOWN = "unknown"


class OrbitQuality(Enum):
    """轨道质量评级。"""
    GOOD = "good"
    DEGRADED = "degraded"       # 可用但需注意
    POOR = "poor"               # 建议获取更高精度轨道
    UNUSABLE = "unusable"       # 不应使用


@dataclass
class OrbitQCReport:
    """轨道质量检查报告。"""
    quality: OrbitQuality
    source: OrbitSource
    n_points: int
    time_span_s: float
    mean_interval_s: float
    n_outliers_removed: int
    max_position_residual_m: float
    max_velocity_residual_ms: float
    warnings: list[str]
    smoothed: bool = False


def check_orbit_quality(
    times: np.ndarray,       # (N,) 秒
    positions: np.ndarray,   # (N, 3) ECEF 米
    velocities: np.ndarray,  # (N, 3) ECEF m/s
    source: OrbitSource = OrbitSource.UNKNOWN,
) -> OrbitQCReport:
    """
    轨道质量综合检查。
    
    检查项:
    1. 时间间隔一致性（检测缺失/重复点）
    2. 位置速度范围合理性（LEO 卫星约束）
    3. 位置-速度一致性（数值微分对比）
    4. 异常值检测（3σ 准则）
    """
    warnings = []
    n = len(times)
    
    # --- 1. 时间间隔检查 ---
    dt = np.diff(times)
    median_dt = np.median(dt)
    
    # 重复点
    dup_mask = dt < 1e-6
    if np.any(dup_mask):
        warnings.append(f"发现 {dup_mask.sum()} 个重复时间点")
    
    # 缺失点（间隔 > 2倍中位数）
    gap_mask = dt > 2.0 * median_dt
    if np.any(gap_mask):
        warnings.append(
            f"发现 {gap_mask.sum()} 个时间间隔异常"
            f"（中位数 {median_dt:.1f}s，最大 {dt.max():.1f}s）"
        )
    
    # --- 2. LEO 范围检查 ---
    r = np.linalg.norm(positions, axis=1)
    v = np.linalg.norm(velocities, axis=1)
    
    # LEO 轨道半径约 6600-7200 km，速度约 7.0-7.8 km/s
    if np.any(r < 6.4e6) or np.any(r > 7.5e6):
        warnings.append(
            f"轨道半径超出 LEO 范围 [{r.min()/1e6:.1f}, {r.max()/1e6:.1f}] km"
        )
    if np.any(v < 6.5e3) or np.any(v > 8.0e3):
        warnings.append(
            f"轨道速度超出 LEO 范围 [{v.min()/1e3:.2f}, {v.max()/1e3:.2f}] km/s"
        )
    
    # --- 3. 位置-速度一致性 ---
    # 中心差分 vs 给定速度
    if n >= 3:
        v_numerical = np.zeros_like(velocities)
        v_numerical[1:-1] = (positions[2:] - positions[:-2]) / (2 * dt[:-1, None])
        v_diff = np.linalg.norm(
            velocities[1:-1] - v_numerical[1:-1], axis=1
        )
        max_v_residual = float(v_diff.max())
        if max_v_residual > 1.0:  # > 1 m/s
            warnings.append(
                f"位置/速度不一致：最大残差 {max_v_residual:.2f} m/s"
            )
    else:
        max_v_residual = 0.0
    
    # --- 4. 异常值检测 ---
    n_outliers = 0
    if n >= 5:
        # 对位置各分量做多项式拟合残差检测
        t_norm = (times - times[0]) / (times[-1] - times[0])  # 归一化
        for i in range(3):
            coeffs = np.polyfit(t_norm, positions[:, i], deg=min(7, n - 1))
            fitted = np.polyval(coeffs, t_norm)
            residual = np.abs(positions[:, i] - fitted)
            sigma = np.std(residual)
            outlier_mask = residual > 3 * sigma
            n_outliers += int(outlier_mask.sum())
    
    max_pos_residual = 0.0
    if n >= 5:
        # 7阶 Chebyshev 拟合残差作为质量指标
        t_norm = (times - times[0]) / (times[-1] - times[0])
        pos_residuals = []
        for i in range(3):
            coeffs = np.polynomial.chebyshev.chebfit(
                t_norm, positions[:, i], deg=min(7, n - 1)
            )
            fitted = np.polynomial.chebyshev.chebval(t_norm, coeffs)
            pos_residuals.append(np.max(np.abs(positions[:, i] - fitted)))
        max_pos_residual = float(max(pos_residuals))
    
    # --- 质量评级 ---
    if n_outliers > n * 0.1 or max_pos_residual > 10.0:
        quality = OrbitQuality.POOR
    elif warnings and source in (OrbitSource.PREDICTED, OrbitSource.ONBOARD):
        quality = OrbitQuality.DEGRADED
    elif not warnings:
        quality = OrbitQuality.GOOD
    else:
        quality = OrbitQuality.DEGRADED
    
    return OrbitQCReport(
        quality=quality,
        source=source,
        n_points=n,
        time_span_s=float(times[-1] - times[0]) if n > 1 else 0.0,
        mean_interval_s=float(median_dt) if n > 1 else 0.0,
        n_outliers_removed=n_outliers,
        max_position_residual_m=max_pos_residual,
        max_velocity_residual_ms=max_v_residual,
        warnings=warnings,
    )
```

### 11.3 轨道平滑 `core/orbit_smooth.py`

**算法选择**：Chebyshev 多项式拟合（ISCE2 使用的方法，适合 LEO 短弧段）。

```python
# c2sar/core/orbit_smooth.py
"""轨道平滑：Chebyshev 多项式拟合 + 异常值剔除。"""
import numpy as np
import logging

logger = logging.getLogger(__name__)


def smooth_orbit_chebyshev(
    times: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
    degree: int = 7,
    outlier_sigma: float = 3.0,
    max_iterations: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Chebyshev 多项式拟合轨道 + 迭代异常值剔除。
    
    流程:
    1. 对位置 x/y/z 各分量拟合 Chebyshev 多项式
    2. 计算残差，剔除 > outlier_sigma*σ 的点
    3. 重复拟合直到无新异常值或达到 max_iterations
    4. 用拟合多项式生成平滑轨道（位置 + 解析导数得到速度）
    
    适用场景:
    - 预报轨道 / 星载导航解的去噪
    - 不适用于精密轨道（已足够精确，平滑反而降低精度）
    
    Returns:
        (smoothed_times, smoothed_positions, smoothed_velocities)
        times 不变，positions/velocities 为拟合值
    """
    n = len(times)
    if n < degree + 1:
        logger.warning(
            f"轨道点数 ({n}) 不足以进行 {degree} 阶拟合，跳过平滑"
        )
        return times, positions, velocities
    
    # 归一化时间到 [-1, 1]（Chebyshev 要求）
    t0 = times[0]
    t_span = times[-1] - times[0]
    t_norm = 2.0 * (times - t0) / t_span - 1.0
    
    mask = np.ones(n, dtype=bool)  # True = 使用
    
    smoothed_pos = np.empty_like(positions)
    smoothed_vel = np.empty_like(velocities)
    
    for comp in range(3):  # x, y, z
        current_mask = mask.copy()
        
        for iteration in range(max_iterations):
            t_sel = t_norm[current_mask]
            p_sel = positions[current_mask, comp]
            
            # Chebyshev 拟合
            coeffs = np.polynomial.chebyshev.chebfit(t_sel, p_sel, deg=degree)
            fitted_all = np.polynomial.chebyshev.chebval(t_norm, coeffs)
            
            residual = np.abs(positions[:, comp] - fitted_all)
            sigma = np.std(residual[current_mask])
            
            new_mask = residual <= outlier_sigma * sigma
            n_removed = current_mask.sum() - new_mask.sum()
            
            if n_removed == 0:
                break
            
            logger.info(
                f"轨道平滑 comp={comp} iter={iteration}: "
                f"剔除 {n_removed} 个异常值（σ={sigma:.3f} m）"
            )
            current_mask = new_mask
        
        # 最终拟合
        coeffs = np.polynomial.chebyshev.chebfit(
            t_norm[current_mask], positions[current_mask, comp], deg=degree
        )
        smoothed_pos[:, comp] = np.polynomial.chebyshev.chebval(t_norm, coeffs)
        
        # 解析导数得速度（Chebyshev 导数）
        dcoeffs = np.polynomial.chebyshev.chebder(coeffs)
        # 链式法则：dt_norm/dt = 2/t_span
        smoothed_vel[:, comp] = (
            np.polynomial.chebyshev.chebval(t_norm, dcoeffs) * 2.0 / t_span
        )
        
        mask &= current_mask
    
    n_total_removed = n - mask.sum()
    if n_total_removed > 0:
        logger.info(f"轨道平滑完成：共剔除 {n_total_removed}/{n} 个异常点")
    
    return times, smoothed_pos, smoothed_vel
```

### 11.4 多普勒/PRF 一致性检查 `core/doppler_qc.py`

```python
# c2sar/core/doppler_qc.py
"""多普勒中心频率与 PRF 一致性校验。"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DopplerQCReport:
    """多普勒质量检查报告。"""
    dc_at_midrange_hz: float
    prf_hz: float
    dc_prf_ratio: float          # |DC/PRF|，应 < 0.5
    aliased: bool                 # DC 是否发生别名
    dc_corrected_hz: float        # 折叠到主瓣后的 DC
    source: str                   # "metadata" / "estimated" / "zero_assumed"
    warnings: list[str]


def check_doppler_consistency(
    dc_poly: list[float],
    prf: float,
    n_range_pixels: int,
    range_sampling_rate: float,
    satellite: str = "",
    source: str = "metadata",
) -> DopplerQCReport:
    """
    多普勒中心频率一致性检查。
    
    检查项:
    1. DC 别名检测：|DC(mid_range)| > PRF/2
    2. DC 量级合理性（卫星相关阈值）
    3. DC 多项式稳定性（距离跨度内 DC 变化量）
    4. PRF > 0 合法性
    """
    warnings = []
    
    if prf <= 0:
        warnings.append(f"PRF 无效: {prf} Hz")
        return DopplerQCReport(
            dc_at_midrange_hz=0.0, prf_hz=prf, dc_prf_ratio=0.0,
            aliased=False, dc_corrected_hz=0.0,
            source=source, warnings=warnings,
        )
    
    # 计算距离中点处的 DC
    mid_pixel = n_range_pixels / 2.0
    # DC 多项式以距离采样时间为自变量（秒）
    mid_time = mid_pixel / range_sampling_rate if range_sampling_rate > 0 else 0.0
    
    dc_mid = 0.0
    for i, c in enumerate(dc_poly):
        dc_mid += c * (mid_time ** i)
    
    dc_prf_ratio = abs(dc_mid) / prf
    
    # --- 别名检测 ---
    aliased = dc_prf_ratio > 0.5
    if aliased:
        warnings.append(
            f"DC 别名警告: |DC({dc_mid:.1f} Hz)| > PRF/2({prf/2:.1f} Hz)"
        )
    
    # 折叠到主瓣
    dc_corrected = dc_mid
    if aliased:
        dc_corrected = dc_mid - round(dc_mid / prf) * prf
        warnings.append(f"DC 已折叠到主瓣: {dc_mid:.1f} → {dc_corrected:.1f} Hz")
    
    # --- 量级合理性 ---
    sat_upper = satellite.upper()
    typical_limits = {
        "S1": prf * 0.15,    # S1 IW 模式 DC 通常很小
        "LT1": prf * 0.25,   # LT-1 条带模式
        "DJ1": prf * 0.25,   # 天仪
    }
    limit = typical_limits.get(
        sat_upper[:2] if len(sat_upper) >= 2 else "",
        prf * 0.3,
    )
    if abs(dc_corrected) > limit:
        warnings.append(
            f"DC 量级偏大: |{dc_corrected:.1f}| > 典型上限 {limit:.1f} Hz "
            f"(卫星={satellite})"
        )
    
    # --- 零多普勒硬编码检测 ---
    if all(c == 0.0 for c in dc_poly) and source == "metadata":
        warnings.append(
            "DC 多项式全零 — 可能为硬编码默认值而非实际测量。"
            "建议从 SLC 数据频谱重新估计 DC。"
        )
    
    # --- DC 跨距离变化量 ---
    if len(dc_poly) >= 2 and n_range_pixels > 0:
        t_near = 0.0
        t_far = n_range_pixels / range_sampling_rate if range_sampling_rate > 0 else 0.0
        dc_near = sum(c * t_near**i for i, c in enumerate(dc_poly))
        dc_far = sum(c * t_far**i for i, c in enumerate(dc_poly))
        dc_variation = abs(dc_far - dc_near)
        if dc_variation > prf * 0.1:
            warnings.append(
                f"DC 距离向变化量偏大: {dc_variation:.1f} Hz "
                f"(近距 {dc_near:.1f} → 远距 {dc_far:.1f})"
            )
    
    return DopplerQCReport(
        dc_at_midrange_hz=dc_mid,
        prf_hz=prf,
        dc_prf_ratio=dc_prf_ratio,
        aliased=aliased,
        dc_corrected_hz=dc_corrected,
        source=source,
        warnings=warnings,
    )
```

### 11.5 DC 自估计模块（备选）

当元数据 DC 不可信（全零或别名）时，从 SLC 数据频谱自动估计 DC：

```python
# c2sar/core/doppler_estimate.py（概要设计）
def estimate_dc_from_slc(
    slc_data: np.ndarray,       # (n_azimuth, n_range) complex
    prf: float,
    n_blocks: int = 8,          # 距离向分块数
) -> list[float]:
    """
    从 SLC 数据频谱估计多普勒中心频率。
    
    算法:
    1. 将距离向分成 n_blocks 块
    2. 每块：方位向 FFT → 功率谱 → 加权质心 → DC(range_block)
    3. 对 DC vs range 拟合多项式
    
    这是 GAMMA/ISCE2 常用的 covariance-based DC estimator 的简化版。
    """
    ...
```

### 11.6 轨道优选策略

```
轨道自动选择流水线:

1. Sentinel-1:
   EOF Precise (.EOF, 延迟~3周) > EOF Restituted (.EOF, 延迟~3小时) > Header orbits
   → 使用 sentineleof 库自动下载

2. LuTan-1:
   精密轨道 (双频GPS解, ~mm级) > 快速轨道 > 星载导航解
   → 需要实现 LT-1 轨道文件解析器（格式 TBD，待用户提供样本）

3. DJ-1 (天仪):
   精密轨道（如有）> 产品元数据轨道
   → 当前仅支持元数据轨道

4. 通用回退:
   如果只有低精度轨道 → 自动触发 Chebyshev 平滑 → 警告用户
```

### 11.7 在处理流水线中的集成位置

```
┌─────────────────────────────────────────────────────────┐
│ SensorAdapter.load()                                     │
│   ├─ 读取原始元数据                                       │
│   ├─ 【新增】orbit_qc.check_orbit_quality() → 质量报告    │
│   ├─ 【新增】if quality == POOR: orbit_smooth() → 平滑    │
│   ├─ 【新增】doppler_qc.check_consistency() → DC 报告     │
│   ├─ 【新增】if dc_all_zero: doppler_estimate() → 自估计  │
│   └─ 构建 SARMetadata（已验证+修正的参数）                 │
└─────────────────────────────────────────────────────────┘
```

---

## 12. YAML Schema v2 统一参数格式

### 12.1 当前问题诊断

| 问题类型 | 具体表现 | 影响 |
|---------|---------|------|
| **字段重复** | `sensor_start`/`sensor_end` ↔ `first_line_sensing_time`/`last_line_sensing_time`；根级别 `range_pixel_spacing` ↔ `radar_parameters.range_pixel_spacing` | 维护困难，不一致时无法判断哪个为准 |
| **命名不一致** | LT-1 用 `fd1/fdd1/fddd1`，DJ-1 用 `doppler_polynomial` 列表 | 处理链需要针对不同卫星做特殊处理 |
| **缺少关键字段** | 无 `schema_version`、无 `orbit.source`、无 TOPS burst 参数、无校准信息 | 无法做前向兼容，无法区分轨道质量 |
| **无验证** | `yaml.safe_dump()` 直接写出，无类型/范围校验 | 错误参数静默传递到处理链 |

### 12.2 Schema v2 完整定义

```yaml
# ============================================================
# C2SAR 统一卫星参数格式 v2.0
# ============================================================
schema_version: "2.0"

# ─── 基本信息 ───
satellite: "LT1A"             # 枚举: LT1A|LT1B|S1A|S1B|DJ1|...
sensor_mode: "SM"             # 枚举: SM|IW|EW|StripMap|SpotLight
product_type: "SLC"           # 枚举: SLC|GRD|RAW
polarization: "HH"            # 枚举: HH|VV|HV|VH|HH+HV|VV+VH
orbit_number: 12345
orbit_direction: "ASCENDING"  # 枚举: ASCENDING|DESCENDING
look_direction: "RIGHT"       # 枚举: LEFT|RIGHT

# ─── 时间 ───（消除重复，只保留一组）
sensing_start: "2024-01-15T12:00:00.000000Z"   # ISO 8601 UTC
sensing_stop:  "2024-01-15T12:00:03.500000Z"

# ─── 影像几何 ───
image:
  rows: 15000
  cols: 25000
  dtype: "complex64"          # NumPy dtype 标准名
  byte_order: "little"        # little|big

# ─── 雷达参数 ───（消除 range_spacing/range_pixel_spacing 重复）
radar:
  wavelength_m: 0.238
  center_frequency_hz: 1.26e9    # 与 wavelength 互为校验
  prf_hz: 1500.0
  effective_prf_hz: 1500.0       # TOPS 模式可能不同于 PRF
  pulse_duration_s: 2.5e-5
  chirp_bandwidth_hz: 80.0e6     # 【新增】
  chirp_slope_hz_per_s: 3.2e12
  range_sampling_rate_hz: 1.2e8
  near_range_m: 850000.0         # 单向斜距
  far_range_m: 880000.0
  range_pixel_spacing_m: 2.3
  azimuth_pixel_spacing_m: 14.0

# ─── 多普勒参数 ───（统一格式，消除 fd1/fdd1 vs doppler_polynomial 分歧）
doppler:
  source: "metadata"             # metadata|estimated|zero_assumed|hardcoded
  centroid_poly_hz: [12.5, -0.003, 1.2e-7]   # DC 多项式 [a0, a1, a2, ...]
  centroid_reference: "slant_range_time"       # 多项式自变量说明
  fm_rate_poly_hz_per_s: [-2000.0, 0.5, 0.0]  # 调频斜率多项式（TOPS 去斜坡需要）

# ─── 轨道数据 ───（新增 source + quality_flag）
orbit:
  source: "precise"              # precise|restituted|predicted|onboard|unknown
  reference_frame: "ITRF2014"    # 【新增】参考框架
  quality_flag: "good"           # good|degraded|poor|unknown（由 orbit_qc 填写）
  state_vectors:                 # 时间为 UTC 秒（相对 sensing_start）
    - {t: 0.0, x: 1.0e6, y: 2.0e6, z: 3.0e6, vx: 100.0, vy: 200.0, vz: 300.0}
    - {t: 10.0, x: 1.001e6, y: 2.001e6, z: 3.001e6, vx: 100.1, vy: 200.1, vz: 300.1}

# ─── TOPS/Burst 参数 ───（S1 必需，其他可选）
tops:
  num_swaths: 3                  # IW 模式为 3
  swaths:
    - name: "IW1"
      num_bursts: 9
      bursts:
        - index: 0
          sensing_start: "2024-01-15T12:00:00.100Z"
          sensing_stop:  "2024-01-15T12:00:00.350Z"
          first_line: 0
          last_line: 1500
          first_valid_line: 20
          last_valid_line: 1480
          first_valid_pixel: 0
          last_valid_pixel: 22000
          azimuth_fm_rate_poly: [-2261.0, 0.46, -7.0e-8]
          doppler_centroid_poly: [15.3, -0.002, 1.0e-8]

# ─── 地理定位网格 ───
geolocation_grid:
  - {line: 0, pixel: 0, lat: 35.1, lon: 108.5, height: 500.0,
     incidence_angle_deg: 33.0, slant_range_time_s: 5.6e-3}

# ─── 角点坐标 ───
corners:
  top_left:     {lat: 35.2, lon: 108.4}
  top_right:    {lat: 35.2, lon: 109.1}
  bottom_left:  {lat: 34.8, lon: 108.4}
  bottom_right: {lat: 34.8, lon: 109.1}

# ─── 处理参数 ───
processing:
  range_looks: 1
  azimuth_looks: 1

# ─── 校准信息 ───（【新增】整节）
calibration:
  absolute_calibration_constant_db: null
  noise_equivalent_sigma_zero_poly: null   # NESZ 多项式
  antenna_pattern_file: null

# ─── 质量信息 ───（【新增】由 QC 模块填写）
quality:
  orbit_qc_passed: true
  doppler_qc_passed: true
  qc_warnings: []
```

### 12.3 Pydantic 验证模型

```python
# c2sar/core/schema.py
"""YAML Schema v2 Pydantic 验证模型。"""
from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, field_validator, model_validator
import math

SPEED_OF_LIGHT = 299792458.0


class Satellite(str, Enum):
    LT1A = "LT1A"; LT1B = "LT1B"
    S1A = "S1A"; S1B = "S1B"
    DJ1 = "DJ1"


class SensorMode(str, Enum):
    SM = "SM"; IW = "IW"; EW = "EW"
    STRIPMAP = "StripMap"; SPOTLIGHT = "SpotLight"


class OrbitDirection(str, Enum):
    ASCENDING = "ASCENDING"; DESCENDING = "DESCENDING"


class OrbitSourceEnum(str, Enum):
    PRECISE = "precise"; RESTITUTED = "restituted"
    PREDICTED = "predicted"; ONBOARD = "onboard"; UNKNOWN = "unknown"


class DopplerSource(str, Enum):
    METADATA = "metadata"; ESTIMATED = "estimated"
    ZERO_ASSUMED = "zero_assumed"; HARDCODED = "hardcoded"


class ImageParams(BaseModel):
    rows: int
    cols: int
    dtype: str = "complex64"
    byte_order: str = "little"

    @field_validator("rows", "cols")
    @classmethod
    def positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError(f"必须 > 0，得到 {v}")
        return v


class RadarParams(BaseModel):
    wavelength_m: float
    center_frequency_hz: float
    prf_hz: float
    effective_prf_hz: Optional[float] = None
    pulse_duration_s: float
    chirp_bandwidth_hz: Optional[float] = None
    chirp_slope_hz_per_s: Optional[float] = None
    range_sampling_rate_hz: float
    near_range_m: float
    far_range_m: float
    range_pixel_spacing_m: float
    azimuth_pixel_spacing_m: float

    @model_validator(mode="after")
    def check_wavelength_frequency(self) -> "RadarParams":
        expected_wl = SPEED_OF_LIGHT / self.center_frequency_hz
        if abs(self.wavelength_m - expected_wl) / expected_wl > 0.01:
            raise ValueError(
                f"wavelength ({self.wavelength_m}) 与 frequency "
                f"({self.center_frequency_hz}) 不一致"
            )
        return self

    @field_validator("prf_hz", "range_sampling_rate_hz")
    @classmethod
    def positive_float(cls, v: float) -> float:
        if v <= 0:
            raise ValueError(f"必须 > 0，得到 {v}")
        return v


class DopplerParams(BaseModel):
    source: DopplerSource = DopplerSource.METADATA
    centroid_poly_hz: list[float] = [0.0]
    centroid_reference: str = "slant_range_time"
    fm_rate_poly_hz_per_s: Optional[list[float]] = None


class StateVector(BaseModel):
    t: float; x: float; y: float; z: float
    vx: float; vy: float; vz: float


class OrbitParams(BaseModel):
    source: OrbitSourceEnum = OrbitSourceEnum.UNKNOWN
    reference_frame: str = "ITRF2014"
    quality_flag: str = "unknown"
    state_vectors: list[StateVector]

    @field_validator("state_vectors")
    @classmethod
    def at_least_4(cls, v: list) -> list:
        if len(v) < 4:
            raise ValueError(f"至少需要 4 个状态向量，得到 {len(v)}")
        return v


class SARProductSchema(BaseModel):
    """C2SAR YAML Schema v2 顶层模型。"""
    schema_version: str = "2.0"
    satellite: str
    sensor_mode: str
    product_type: str = "SLC"
    polarization: str
    orbit_number: int
    orbit_direction: OrbitDirection
    look_direction: str
    sensing_start: str
    sensing_stop: str
    image: ImageParams
    radar: RadarParams
    doppler: DopplerParams
    orbit: OrbitParams
    tops: Optional[dict] = None      # TOPS 参数（S1 必需）
    geolocation_grid: Optional[list] = None
    corners: Optional[dict] = None
    processing: Optional[dict] = None
    calibration: Optional[dict] = None
    quality: Optional[dict] = None
```

### 12.4 向后兼容迁移

```python
# c2sar/core/schema_compat.py
"""v1 → v2 YAML 格式迁移工具。"""

def migrate_v1_to_v2(v1_data: dict) -> dict:
    """
    将旧版 YAML（无 schema_version）转换为 v2 格式。
    
    映射规则:
    - metadata.first_line_sensing_time → sensing_start
    - metadata.last_line_sensing_time → sensing_stop
    - radar_parameters.fd1/fdd1/fddd1 → doppler.centroid_poly_hz
    - radar_parameters → radar（字段重命名）
    - orbit_data.orbit_points → orbit.state_vectors
    - 新增 schema_version = "2.0"
    """
    ...
```

---

## 13. 时序 InSAR 与缺失功能模块

### 13.1 当前缺失模块清单

| 功能领域 | 当前状态 | 需要新增的模块 | 优先级 |
|---------|---------|--------------|--------|
| **时序 InSAR** | ❌ 完全没有 | `timeseries/` 子包 | P1 |
| **大气校正** | ❌ 没有 | `atmosphere/` 子包 | P1 |
| **电离层校正** | ❌ 没有 | `ionosphere/` 子包（L 波段必需） | P1 |
| **形变分解** | ❌ 没有 | `decomposition/` 子包 | P2 |
| **结果导出** | ⚠️ 仅基本 GeoTIFF | `export/` 子包 | P2 |
| **轨道下载** | ⚠️ S1 部分支持 | `orbit_download/` 统一下载器 | P1 |
| **DEM 管理** | ✅ `mkdem.py` | 需扩展支持 Copernicus 30m, AW3D30 | P2 |

### 13.2 时序 InSAR 处理流程（详细设计）

时序 InSAR 是现有代码最大的空白。参考 MintPy smallbaselineApp、LiCSBAS、StaMPS 和 FRInGE 的成熟流程，设计如下完整处理链。

#### 13.2.1 标准 SBAS 处理流程（c2sar timeseries pipeline）

```
输入: 堆叠解缠干涉图 (ifgramStack) + 几何文件 (DEM, LUT, inc angle)
      ↓
Step 1: load_data        ← 统一数据加载（HDF5/GeoTIFF/VRT）
Step 2: reference_point   ← 自动选择最优参考点（最大相干性）
Step 3: generate_network  ← 构建干涉对网络（时空基线过滤 + MST）
Step 4: invert_network    ← SBAS/NSBAS 网络反演（逐像素 SVD/WLS）
Step 5: temporal_coh      ← 计算时间相干性（评价反演质量）
Step 6: phase_closure     ← 相位闭合检测（识别解缠误差）
Step 7: correct_tropo    ← 大气延迟校正（ERA5/GACOS/滤波）
Step 8: correct_dem_error← DEM 误差校正
Step 9: correct_ramp      ← 轨道相位斜坡校正
Step 10: correct_iono    ← 电离层校正（L 波段，频谱分离法）
Step 11: velocity         ← 形变速率估计（线性/STD-MST）
Step 12: export           ← 导出 COG/GeoJSON/KMZ
```

**与 MintPy smallbaselineApp 的关键差异**：
- MintPy 假设所有干涉图在同一网格（地理或雷达坐标），我们同样要求
- MintPy 在网络反演后做大气校正（时序域），我们也采用此策略
- MintPy 使用 pyaps3 (PyAPS) 做 ERA5 校正，我们复用同一方法
- LiCSBAS 在反演前做 loop closure，我们将其作为可选 QC 步骤

#### 13.2.2 数据加载 `timeseries/load_data.py`

MintPy 通过 prep_*.py 将各软件输出转为统一 HDF5（ifgramStack.h5）。我们设计自己的加载器：

```python
# c2sar/timeseries/load_data.py（详细设计）
"""将各传感器处理器的输出转为统一时序格式。"""

SUPPORTED_FORMATS = {
    "ISCE2": "isce2",
    "FRINGE": "fringe", 
    "ARIA": "aria",
    "GAMMA": "gamma",
    "SNAP": "snap",
    "GMTSAR": "gmtsar",
    "C2SAR": "c2sar",
}

@dataclass
class IfgramStackInfo:
    """干涉图堆叠的元数据。"""
    stack_dir: Path
    processor: str
    reference_date: str          # YYYYMMDD
    dates: list[str]
    n_ifg: int
    n_lks: int                  # 多视数
    unw_file_pattern: str        # 如 "{ref}_{sec}/filt_fine.unw"
    coh_file_pattern: str
    geometry_files: dict        # {type: path}


def load_isce2_stack(info: IfgramStackInfo) -> "TimeseriesDataset":
    """
    解析 ISCE2 topsStack/stripmapStack 输出的 SLC 堆叠。
    
    ISCE2topsStack 目录结构:
        master/SLC/         ← 参考 SLC
        slaves/             ← 配准后的 SLC 堆叠 (*.rdr_sc)
        geom_master/        ← 几何文件 (hgt, lat, lon, los, inc)
        baselines/          ← 基线文件
    
    输出 HDF5:
        /ifgramStack
            /date          (n_ifg, )    str  "YYYYMMDD_YYYYMMDD"
            /unwrapPhase    (n_ifg, l, w)  float32 [radians]
            /coherence      (n_ifg, l, w)  float32 [0-1]
            /connComp       (n_ifg, l, w)  int32   [SNAPHU连通分量]
        /bperp             (n_ifg, )    float32 [m]
        /timeseries        (n_dates, l, w) float32 [cumulative m]
    """
    ...


def load_fringe_stack(info: IfgramStackInfo) -> "TimeseriesDataset":
    """
    解析 FRInGE EVD/EMI/MLE 相位链接输出。
    
    FRInGE 输出:
        - EVD: phaseLink/EVD/*.snaphu.unw
        - EMI: phaseLink/EMI/*.snaphu.unw
        - 每个时间层的解缠相位 + coherence estimates
    """
    ...


@dataclass 
class TimeseriesDataset:
    """统一时序数据集。"""
    ifgram_stack: "h5py.Dataset"   # (n_ifg, l, w)
    coherence: "h5py.Dataset"       # (n_ifg, l, w)
    conn_comp: "h5py.Dataset"       # (n_ifg, l, w) [optional]
    bperp: np.ndarray               # (n_ifg,) 垂直基线
    dates: list[str]                # YYYYMMDD
    geometry: "GeometryData"        # DEM, lat, lon, inc, los
    ref_point: tuple[int, int]      # 参考点 (y, x)
```

**与 MintPy 的关键兼容性**：
- 输出 HDF5 结构尽量与 MintPy ifgramStack.h5 兼容（方便后续使用 MintPy 工具）
- MintPy 文件命名约定: `{type}_{date1}_{date2}.unw`，我们统一用 `date1_date2` 顺序

#### 13.2.3 参考点选择 `timeseries/reference.py`

参考点选择是时序质量的关键。MintPy 默认选择最大相干性点，但不同参考点会产生不同结果（尤其是大气相位未校正时）。

```python
# c2sar/timeseries/reference.py（详细设计）
"""自动参考点选择与敏感性分析。"""

@dataclass
class ReferencePointResult:
    y: int
    x: int
    mean_coherence: float
    n_valid_pixels: int          # 网络中有效像素数


def find_optimal_reference_point(
    coherence_stack: np.ndarray,   # (n_ifg, l, w)
    network: list[IFGPair],
    candidate_method: str = "max_coherence",  # max_coherence | min_rmses
    max_candidates: int = 20,
) -> ReferencePointResult:
    """
    自动最优参考点选择。
    
    方法:
    1. 在相干性均值图上选取 Top-N 候选点（空间均匀采样避免聚集）
    2. 对每个候选点:
       a. 计算参考后的相位标准差
       b. 模拟网络反演残差
    3. 选择综合得分最高的候选点
    
    敏感性分析:
    - 提供 --ref_sensitivity 选项：在多个参考点反演，比较结果差异
    - 记录参考点不确定性传播到最终形变估计的分量
    """
    ...


def select_reference_area(
    coherence_map: np.ndarray,    # (l, w) 平均相干性
    coherence_threshold: float = 0.85,
    min_area_km2: float = 0.1,
) -> list[tuple[int, int]]:
    """
    选择参考区域（面），而非单点。
    适用于: 大型城市区域（深圳/上海），单点易受局部噪声影响。
    
    LiCSBAS 方法: 对每个候选区域计算 loop phase RMS，选择 RMS 最小的区域。
    """
    ...
```

**参考点敏感性（MintPy 常见问题）**：
- 不同参考点会产生系统性偏移，尤其是大气延迟未校正时
- 我们在反演结果中记录参考点坐标，并计算参考点敏感性指数
- 提供 `--ref_sensitivity_report` 选项：自动在多个参考点反演并报告差异

#### 13.2.4 网络构建 `timeseries/network.py`

```python
# c2sar/timeseries/network.py（详细设计）
"""干涉对网络构建 — 参考 LiCSBAS + MintPy 策略。"""

@dataclass
class IFGPair:
    reference_date: datetime
    secondary_date: datetime
    temporal_baseline_days: int
    spatial_baseline_m: float
    bperp: float
    coherence_mean: float = 0.0


def build_sbas_network(
    dates: list[datetime],
    bperp: np.ndarray,            # (n_dates,) 垂直基线（相对于参考日期）
    config: NetworkConfig,
) -> list[IFGPair]:
    """
    SBAS 网络构建 — 完整算法。
    
    MintPy/LiCSBAS 策略:
    1. 时空基线过滤:
       - max_temp_baseline_days: 180天 (可调, Sentinel-1 典型值)
       - max_spatial_baseline_m: 300m (可调)
    2. 连接数检查: 每个日期最少 min_connections 个干涉对
    3. 连通性检查: 使用 Union-Find 检测所有日期是否连通
       - 不连通 → 放宽阈值 或 手动添加桥接对
    4. MST 优化: 在满足约束的候选对中，选使网络总权重最小的生成树
       - 权重 = 1 / coherence_mean（高相干对优先保留）
    """
    #时空过滤
    candidate_pairs = []
    for i, date_i in enumerate(dates):
        for j, date_j in enumerate(dates):
            if i >= j:
                continue
            dt = (date_j - date_i).days
            db = bperp[j] - bperp[i]
            if abs(dt) <= config.max_temporal_days and abs(db) <= config.max_spatial_baseline:
                candidate_pairs.append(IFGPair(date_i, date_j, dt, db, bperp[j] - bperp[i]))
    
    # 连接数过滤
    date_connection_count = {d: 0 for d in dates}
    for pair in candidate_pairs:
        date_connection_count[pair.reference_date] += 1
        date_connection_count[pair.secondary_date] += 1
    
    # Union-Find 检测连通分量
    uf = UnionFind(dates)
    for pair in candidate_pairs:
        uf.union(pair.reference_date, pair.secondary_date)
    
    n_components = uf.count_components()
    if n_components > 1:
        # 多分量 → 需要放宽阈值或添加桥接对
        # 算法: 找最大分量的中心日期，依次添加与其最接近的其它分量日期的干涉对
        ...
    
    # MST 优化（可选，对冗余网络剪枝）
    if config.use_mst_pruning:
        edges = [(1/coh_dict.get(pair, 0.5), pair) for pair in candidate_pairs]
        mst_edges = kruskal_mst(edges)
        return [e[1] for e in mst_edges]
    
    return candidate_pairs


def coherence_based_network_modification(
    pairs: list[IFGPair],
    coherence_map: np.ndarray,     # 平均相干性
    coherence_threshold: float = 0.3,
) -> list[IFGPair]:
    """
    LiCSBAS 策略: 基于相干性的网络修正。
    
    排除相干性过低的干涉对，避免解缠误差传播。
    MintPy 也使用此策略。
    """
    ...


def check_loop_closure(
    pairs: list[IFGPair],
    phase_stack: np.ndarray,       # (n_ifg, l, w)
    threshold_rad: float = 1.5,
) -> list[str]:
    """
    相位闭合检测 — LiCSBAS Step 1-2 核心算法。
    
    对每个 triad (i, j, k)，闭合条件:
        φ_ij + φ_jk - φ_ik = 0 (mod 2π)
    
    不满足此条件的 triad 标记为 bad，追溯到具体干涉对。
    返回: 需要剔除的干涉对 ID 列表
    """
    ...
```

#### 13.2.5 网络反演 `timeseries/inversion.py`

SBAS 核心 — 最小二乘 / 加权最小二乘 / SVD 反演：

```python
# c2sar/timeseries/inversion.py（详细设计）
"""SBAS/NSBAS 网络反演 — 核心算法。"""

def sbas_inversion(
    unwrap_phase: np.ndarray,     # (n_ifg, l, w) 解缠相位 [radians]
    design_matrix: np.ndarray,    # (n_ifg, n_dates-1) A 矩阵
    weight_matrix: np.ndarray | None,  # (n_ifg, l, w) 每像素可选权重
    method: str = "wls",          # ls | wls | svd
    quantile: float = 0.5,        # WLS 异常值抑制分位数
) -> tuple[np.ndarray, np.ndarray]:
    """
    SBAS 网络反演。
    
    A·dφ = Δφ  (设计矩阵 A, 增量相位 dφ, 观测值 Δφ)
    
    方法:
    - LS:  普通最小二乘 (Lagrange 乘子法, N >= M 时可用)
    - WLS: 加权最小二乘（逐像素，相干性作权重，异常值迭代抑制）
    - SVD: 截断奇异值分解（不适定问题的正则化）
    
    输出:
    - cumulative_disp: (n_dates-1, l, w) 累计形变 [radians → m via λ/4π]
    - temporal_coh:   (l, w) 时间相干性 [0-1]
    
    时间相干性定义 (Guarnieri et al. 2009):
        γ = | Σ dφ_i * exp(j·Δφ_i) | / Σ |dφ_i|
    其中 dφ_i 是设计矩阵的行，Δφ_i 是反演残差。
    高 γ 表示反演质量好（残差小），
    低 γ 表示存在解缠误差或解缠相位质量差。
    """
    n_ifg, l, w = unwrap_phase.shape
    n_dates_minus_1 = design_matrix.shape[1]
    
    # 预处理: 逐像素构建 A·x = b 系统
    # 对每个像素 (l, w): 
    #   A: (n_ifg, n_dates-1)
    #   b: (n_ifg,) 解缠相位
    #   x: (n_dates-1,) 增量形变
    ...


def nsbas_inversion(
    unwrap_phase: np.ndarray,
    design_matrix: np.ndarray,
    ref_date_idx: int,           # 参考日期索引（形变为 0 的日期）
) -> tuple[np.ndarray, np.ndarray]:
    """
    NSBAS (Network-Based SBAS) — Lopez-Quiroz et al. 2009。
    
    与 SBAS 的区别:
    - 参考日期不一定是第一个日期
    - 通过 SVD 求解 + Lagrange 乘子处理缺失日期
    - 可以处理不规则时间采样的数据
    """
    ...


def temporal_coherence(
    residual: np.ndarray,         # (n_ifg, l, w) 反演残差
    design_matrix: np.ndarray,
) -> np.ndarray:
    """
    计算时间相干性 γ。
    γ 接近 1 → 反演质量好
    γ 接近 0 → 存在系统误差（解缠错误、大气、噪声）
    
    MintPy 阈值参考:
    - γ > 0.9: 优秀
    - 0.7 < γ < 0.9: 良好
    - 0.5 < γ < 0.7: 一般
    - γ < 0.5: 差，建议 mask
    """
    ...
```

#### 13.2.6 解缠误差修正 `timeseries/unwrap_error.py`

MintPy 实现三种解缠误差修正方法，我们全部纳入：

```python
# c2sar/timeseries/unwrap_error.py（详细设计）

def bridging_method(
    ifgram_stack: np.ndarray,     # (n_ifg, l, w)
    coherence: np.ndarray,         # (n_ifg, l, w)
    threshold: float = 0.7,       # 相干性阈值
) -> np.ndarray:
    """
    桥接法 (MintPy bridging) — 适合岛屿等孤立低相干区。
    
    原理: 在低相干区域找到两个高相干"桥接点"，
    用最短路径（最小生成树）连接，然后插值填补空洞。
    """
    ...


def phase_closure_correction(
    ifgram_stack: np.ndarray,
    design_matrix: np.ndarray,
    coherence: np.ndarray,
    network: list[IFGPair],
    closure_threshold: float = 2.5,  # rad
) -> list[str]:
    """
    相位闭合法 (MintPy ph Closure) — 适合高冗余网络。
    
    原理: 对每个三元组 (i,j,k)，闭合残差:
        r = φ_ij + φ_jk - φ_ki
    如果 |r| > threshold，说明存在解缠误差，追溯来源并剔除。
    
    MintPy 实现细节:
    1. 计算所有 triad 的闭合残差
    2. 用统计方法识别含有解缠误差的干涉对
    3. 剔除 bad 干涉对，重新反演
    """
    ...


def coherence_network_modification(
    ifgram_stack: np.ndarray,
    coherence: np.ndarray,
    network: list[IFGPair],
    coherence_threshold: float = 0.3,
) -> list[IFGPair]:
    """
    基于相干性的网络修正 (LiCSBAS Step 1-5)。
    
    排除相干性均值 < threshold 的干涉对。
    这相当于在网络反演前做预处理，比反演后修正更稳定。
    """
    ...
```

### 13.3 相位链接方法（FRInGE EVD/EMI/STBAS）

对于分布散射体（DS），传统干涉图需要解缠。FRInGE 的相位链接方法直接估计相位时序，避免解缠误差传播。

```
#### 13.3.1 方法对比

| 方法 | 算法 | 优点 | 缺点 | 适用场景 |
|------|------|------|------|---------|
| **EVD** | 协方差矩阵最大特征值对应特征向量相位 | 计算快（解析解） | 估计有偏 | 高相干 DS，PS |
| **EMI** | 协方差矩阵最小特征值对应特征向量相位 | ML 最优，计算较快 | 需要特征分解 | 所有 DS |
| **STBAS** | 带限协方差矩阵 EVD | 抑制噪声相干 | 多一个参数（带宽） | 低相干区域 |
| **MLE** | 全协方差矩阵 ML 估计 | 统计最优 | O(n²) 内存，时间 O(n³) | 理论研究 |

#### 13.3.2 模块设计

```
c2sar/timeseries/phaselink/
├── covariance.py       # 协方差矩阵估计（时空邻域）
├── evd.py             # EVD 方法
├── emi.py             # EMI 方法 (推荐默认)
├── stbas.py           # STBAS 方法
├── mle.py             # 全 ML 方法
└── unwrap.py          # 链接后相位解缠（MST 网络）
```

```python
# c2sar/timeseries/phaselink/emi.py（概要设计）
"""EMI: Eigendecomposition-based Maximum-Likelihood Estimator。"""

def estimate_covariance(
    slc_stack: np.ndarray,        # (n_dates, l, w) 配准 SLC 堆叠
    half_window: tuple[int, int] = (16, 16),
    temporal_window: int = 5,      # 时间邻域大小
) -> np.ndarray:
    """
    估计协方差矩阵 C(i,j) = <S_i · S_j*> / sqrt(<|S_i|²><|S_j|²>)
    其中 S_i 是时间邻域内 SLC 复数值。
    输出: (n_dates, n_dates, l, w) 协方差矩阵
    """
    ...


def emi_phase_linking(
    cov_matrix: np.ndarray,        # (n_dates, n_dates, l, w)
) -> tuple[np.ndarray, np.ndarray]:
    """
    EMI 相位链接 — Ansari et al. 2019。
    
    算法:
    1. 协方差矩阵归一化 → 相干矩阵 γ(i,j)
    2. 找最小特征值对应的特征向量 v_min
    3. 相位链接结果: φ_linked = angle(v_min)
    
    输出: (phase_linked, coherence)
    - phase_linked: (n_dates, l, w) 解缠相位时序
    - coherence:     (l, w) 等效相干性估计
    """
    ...
```

### 13.4 大气校正子包设计

```
c2sar/atmosphere/
├── era5.py              # ERA5 数据下载（cdsapi）+ 延迟计算（PyAPS3）
├── gacos.py             # GACOS 接口（HTTP API）
├── spatial_filter.py    # 空间滤波法（无外部数据时备选）
├── phase_elevation.py   # 相位-高程比方法（经验方法）
└── models.py            # 大气延迟模型（干/湿分量）
```

```python
# c2sar/atmosphere/era5.py（概要设计）
"""
ERA5 大气校正 — 参考 MintPy tropo_pyaps3 实现。

MintPy 使用 PyAPS3 (https://github.com/yunjunz/pyaps3)，
我们可复用其算法，自己实现数据下载。

ERA5 校正流程:
1. 下载 ERA5 pressure levels (温度/比湿) + surface pressure
2. 沿 LOS 方向积分: δ_VTM = 10⁻⁶/cos(inc) · ∫ (k₁·P + k₂·e/T) dh
   其中 P=气压, e=水汽压, T=温度, k₁=0.062, k₂=0.804 (Pa·K)
3. 插值到 SAR 像素网格（考虑高程补偿）
4. 相位延迟 = (4π/λ) · δ_VTM
"""

class ERA5Corrector:
    def __init__(self, cds_api_key: str | None = None):
        """
        cdsapi 凭证: ~/.cdsapirc
        自动读取，不硬编码。
        """
    
    def download_era5(
        self,
        bounding_box: tuple[float, float, float, float],  # (S, W, N, E)
        start_date: datetime,
        end_date: datetime,
        output_dir: Path,
    ) -> list[Path]:
        """下载 ERA5 1h 产品到本地（NetCDF4）。"""
        ...
    
    def compute_delay(
        self,
        era5_dir: Path,
        dem: np.ndarray,
        incidence_angle: np.ndarray,
        wavelength_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:   # (wet_delay, hydrostatic_delay)
        """
        计算对流层延迟（湿延迟 + 静力学延迟）。
        输出单位: 相位 [radians] = (4π/λ) · delay_m
        """
        ...
```

### 13.5 电离层校正子包设计（L 波段必需）

```
c2sar/ionosphere/
├── split_spectrum.py    # 分裂频谱法（主要方法）
├── faraday_rotation.py  # 法拉第旋转（全极化）
└── range_offset.py      # 距离偏移法（备选）
```

```python
# c2sar/ionosphere/split_spectrum.py（概要设计）
"""
分裂频谱法电离层校正 — Jung et al. 2013, Liang et al. 2019。

L 波段（λ≈24cm）电离层影响比 C 波段（λ≈6cm）大约 16 倍！
对 LT-1 L 波段数据，电离层校正必须。

原理:
- 用两个频带（如 PALSAR-1 FBD≈1.26 GHz vs FBS≈1.27 GHz）的干涉图
- 电离层相位延迟 ∝ 1/f²
- 双频干涉图差分 → 估算电离层相位 → 校正

LUT-1 特殊性:
- L1 单频段数据，无法用分裂频谱法直接校正
- 替代方案:
  1. IONEX GIM TEC 地图 + 垂直映射函数 → 估算电离层延迟
  2. range offset (range-bending) 方法
  3. 经验方法：基于 InSAR 相位时间序列估算
"""
```

### 13.6 时序 InSAR 目标包结构（更新）

```
c2sar/timeseries/
├── __init__.py
├── load_data.py         # 数据加载（支持 ISCE2/FRInGE/ARIA/C2SAR）
├── reference.py          # 【增强】参考点选择 + 敏感性分析
├── network.py            # 【增强】网络构建 + loop closure
├── inversion.py          # 【增强】SBAS/NSBAS/WLS/SVD 反演
├── temporal_coherence.py # 时间相干性计算
├── unwrap_error.py      # 【增强】Bridging + Phase Closure + Coherence Network
├── phaselink/           # 【新增】相位链接（EVD/EMI/STBAS/MLE）
│   ├── __init__.py
│   ├── covariance.py
│   ├── evd.py
│   ├── emi.py
│   ├── stbas.py
│   └── unwrap.py
├── troposphere.py       # 大气延迟时序校正（接口层）
└── velocity.py           # 形变速率估计 + STL 时间函数分解
```

### 13.7 与 MintPy 的互操作性

MintPy 是时序 InSAR 的事实标准，我们的设计必须与之互操作：

1. **数据格式兼容**: 输出 HDF5 结构与 MintPy ifgramStack.h5 兼容
2. **支持 MintPy 作为后端**: 提供 `c2sar timeseries --backend mintpy` 选项，直接调用 MintPy 反演
3. **配置格式兼容**: MintPy 的 `smallbaselineApp.cfg` 模板格式作为参考，我们的 YAML 配置可映射到 MintPy 参数

### 13.3 大气校正子包设计

```
c2sar/atmosphere/
├── __init__.py
├── era5.py             # ERA5 再分析数据下载 + 延迟计算
├── gacos.py            # GACOS 通用大气校正服务
├── spatial_filter.py   # 空间低通滤波估计大气（无外部数据时的备选）
└── models.py           # 大气延迟模型（干/湿分量）
```

**ERA5 大气校正流程（概要）**：
```
1. 根据 SAR 场景时空范围，下载 ERA5 再分析数据（温度/湿度/气压的 3D 场）
2. 在每个 ERA5 网格点，沿视线方向积分计算对流层延迟
3. 插值到 SAR 分辨率网格
4. 从解缠相位中减去大气延迟相位
```

### 13.4 电离层校正子包设计（L 波段必需）

```
c2sar/ionosphere/
├── __init__.py
├── split_spectrum.py    # 分裂频谱法（主要方法）
├── range_offset.py      # 距离偏移法（备选）
└── tec_model.py         # TEC 模型（GIM/IRI 参考）
```

LuTan-1 工作在 L 波段 1.26 GHz，电离层延迟影响显著（比 C 波段 S1 大约 6 倍）。分裂频谱法是目前最成熟的 L 波段电离层校正方法。

### 13.5 更新后的目标包结构

```
c2sar/
├── core/                       # 核心数据模型 + 工具
│   ├── orbit.py                # 轨道插值
│   ├── orbit_qc.py             # 【新增】轨道质量检查
│   ├── orbit_smooth.py         # 【新增】轨道平滑
│   ├── doppler_qc.py           # 【新增】DC/PRF 一致性
│   ├── doppler_estimate.py     # 【新增】DC 自估计
│   ├── schema.py               # 【新增】Pydantic Schema v2
│   ├── schema_compat.py        # 【新增】v1→v2 迁移
│   ├── coordinates.py
│   ├── ellipsoid.py
│   └── types.py
├── sensors/                    # Sensor Adapter
├── geometry/                   # geo2rdr, rdr2geo
├── registration/               # 配准
├── interferometry/             # 干涉处理
├── geocoding/                  # 地理编码
├── backend/                    # 计算后端
│   ├── numpy_backend.py
│   └── opencl_backend.py
├── pipeline/                   # 处理流水线
├── timeseries/                 # 【新增】时序 InSAR
│   ├── network.py
│   ├── sbas.py
│   ├── psi.py
│   └── velocity.py
├── atmosphere/                 # 【新增】大气校正
│   ├── era5.py
│   └── spatial_filter.py
├── ionosphere/                 # 【新增】电离层校正
│   └── split_spectrum.py
├── decomposition/              # 【新增】形变分解
│   └── los2enu.py
├── export/                     # 【新增】结果导出
│   ├── cog.py                  # Cloud Optimized GeoTIFF
│   ├── kmz.py                  # Google Earth
│   └── geojson.py
├── orbit_download/             # 【新增】轨道下载器
│   ├── sentinel1.py            # S1 EOF
│   ├── lutan1.py               # LT-1 精密轨道
│   └── generic.py
├── web/                        # 【新增】Web 界面
│   ├── api.py                  # FastAPI REST
│   ├── tiles.py                # 瓦片服务
│   └── frontend/               # React 前端
├── io/                         # I/O 层
└── exceptions.py
```

---

## 14. GUI/Web 界面与 Docker 部署方案

### 14.1 技术方案对比

| 方案 | 技术栈 | 大数据显示能力 | 部署方式 | 开发成本 | 参考项目 |
|------|--------|-------------|---------|---------|---------|
| **A. FastAPI + React** | FastAPI 后端 + React 前端 + Leaflet/Deck.gl | ⭐⭐⭐⭐⭐ COG 瓦片 + WebGL | Docker 原生 | 中-高 | InSARHub |
| **B. Panel/HoloViews** | Python 原生, Bokeh 渲染 | ⭐⭐⭐ Datashader 支持大数据 | Docker 可行 | 中 | PyGMTSAR 部分 |
| **C. Qt Desktop** | PyQt6 + pyqtgraph/QGIS 嵌入 | ⭐⭐⭐⭐ 本地渲染快 | 本地安装 | 中-高 | SNAP(Java), InSAR Explorer(QGIS) |
| **D. Streamlit** | 纯 Python | ⭐⭐ 大数据吃力 | Docker 简单 | 低 | 小型演示 |

**推荐方案**：**A. FastAPI + React（Docker 部署）**

理由：
1. **大数据显示**：通过 COG（Cloud Optimized GeoTIFF）+ 瓦片服务，15000×25000 的数据按需加载，浏览器端零压力
2. **远程可访问**：服务器端处理 + 浏览器查看，天然适合"算力在服务器，查看在任何终端"
3. **GPU 透传**：Docker `--gpus` 参数直接透传 OpenCL 设备
4. **参考先例**：InSARHub 项目已验证 FastAPI+React 方案可行，可参考其架构

### 14.2 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                     Docker Compose                           │
│                                                              │
│  ┌──────────┐    ┌───────────┐    ┌──────────────────────┐  │
│  │  Nginx   │◄──►│  FastAPI  │◄──►│   Celery Worker(s)   │  │
│  │ (前端+   │    │  (REST    │    │  (处理引擎，可多实例) │  │
│  │  反向代理)│    │   API)    │    │  [GPU 透传可选]      │  │
│  └──────────┘    └─────┬─────┘    └──────────┬───────────┘  │
│       │                │                      │              │
│       │          ┌─────▼─────┐          ┌─────▼─────┐       │
│       │          │   Redis   │          │  /data    │       │
│       │          │  (任务队列)│          │  (数据卷) │       │
│       │          └───────────┘          └───────────┘       │
│       ▼                                                      │
│  ┌──────────────────────────────────┐                        │
│  │  React SPA                       │                        │
│  │  ├─ Leaflet 地图 (底图+结果叠加) │                        │
│  │  ├─ 处理配置面板                  │                        │
│  │  ├─ 任务管理 (WebSocket 实时)     │                        │
│  │  ├─ 时序曲线查看器               │                        │
│  │  └─ 导出下载                     │                        │
│  └──────────────────────────────────┘                        │
└─────────────────────────────────────────────────────────────┘
```

### 14.3 大数据显示方案

**核心策略：Cloud Optimized GeoTIFF (COG) + 动态瓦片**

```
处理结果 (.tif)
      │
      ▼ gdal_translate -of COG
COG 文件 (内置金字塔 + 分块)
      │
      ▼ FastAPI /api/tiles/{layer}/{z}/{x}/{y}.png
按需读取 COG 局部区域 → 渲染为 256×256 瓦片 PNG
      │
      ▼ Leaflet L.tileLayer()
浏览器按可视区域请求瓦片，缩放级别自动匹配金字塔层
```

**性能指标**（参考 TiTiler 项目）：
- 15000×25000 COG 浏览：首屏 < 1s，缩放/平移 < 200ms
- 内存占用：仅加载可视区域 + 缓存，通常 < 100MB

### 14.4 Docker 部署配置

```yaml
# docker-compose.yml
version: "3.8"

services:
  # --- 前端 + 反向代理 ---
  web:
    image: nginx:alpine
    ports: ["8080:80"]
    volumes:
      - ./frontend/build:/usr/share/nginx/html:ro
      - ./nginx.conf:/etc/nginx/conf.d/default.conf:ro
    depends_on: [api]

  # --- REST API ---
  api:
    build: .
    command: uvicorn c2sar.web.api:app --host 0.0.0.0 --port 8000
    volumes:
      - sar_data:/data        # SAR 数据挂载
      - results:/results      # 处理结果
    environment:
      - REDIS_URL=redis://redis:6379
      - DATA_DIR=/data
      - RESULTS_DIR=/results
    depends_on: [redis]

  # --- 处理 Worker ---
  worker:
    build: .
    command: celery -A c2sar.web.tasks worker --concurrency=2
    volumes:
      - sar_data:/data
      - results:/results
    environment:
      - REDIS_URL=redis://redis:6379
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia       # GPU 透传（可选）
              capabilities: [gpu, compute]

  # --- 任务队列 ---
  redis:
    image: redis:7-alpine
    volumes: [redis_data:/data]

volumes:
  sar_data:
    driver: local
    driver_opts:
      type: none
      o: bind
      device: /path/to/your/sar/data   # 宿主机数据目录
  results:
  redis_data:
```

### 14.5 Web 功能清单

| 功能模块 | 功能描述 | 优先级 |
|---------|---------|--------|
| **数据管理** | 浏览/上传 SAR 数据，查看元数据，自动识别卫星类型 | P0 |
| **处理配置** | 选择处理模式（InSAR/DInSAR/时序），配置参数，选择后端 | P0 |
| **任务管理** | 提交/排队/暂停/取消任务，WebSocket 实时日志流 | P0 |
| **地图浏览** | Leaflet 底图 + 结果叠加（干涉图/相干性/形变图），COG 瓦片 | P0 |
| **时序分析** | 点击像素查看时序曲线，区域统计，速度图 | P1 |
| **对比查看** | 左右分屏对比不同处理结果 | P1 |
| **导出** | 下载 COG GeoTIFF / KMZ / GeoJSON / PNG | P1 |
| **用户管理** | 多用户支持（Docker 多实例场景） | P2 |

---

## 15. 数据管理与文件 I/O

### 15.1 问题背景

现有软件常见问题：

| 问题 | ISCE2/ISCE3/GMTSAR 表现 | 影响 | 我们设计 |
|------|-------------------------|------|---------|
| 压缩包直接读取 | ISCE2 可读 .SAFE，但不处理子文件；GMTSAR 需要完整解压 | 浪费磁盘空间（每个场景数十 GB） | VRT + /vsizip/ 虚拟读取 |
| DEM 分块存储 | SRTM1/3 数据集以 tile 为单位下载，整景处理需 9+ tiles | 大量重复下载 / 存储碎片 | Copernicus DEM VRT 镶嵌，按需只读所需 tile |
| 轨道文件下载失败 | ISCE2 fetchOrbit.py 频繁因 URL 变更、credential 失效而失败 | 处理中断 | orbit_download/ 统一管理器，多源 fallback，LRU 缓存 |
| Orbit 时间跨度不足 | GMTSAR "hermite interpolation not in center interval" | 整个处理链失败 | orbit_qc.py 增加时间跨度检查（§11.2） |
| 临时文件占用空间 | ISCE2 大面积场景产生数百 GB 中间文件 | 磁盘耗尽 | VRT 虚拟中间结果 + 处理后自动清理 |
| AOI 裁剪时机 | 大多数软件先处理全图再裁剪，浪费计算资源 | 处理时间翻倍 | 在 Pipeline 早期（配准前）做 AOI 裁剪 |

### 15.2 VRT 虚拟镶嵌与压缩包读取

VRT（Virtual Dataset）是 GDAL 内置的零拷贝虚拟格式，非常适合 SAR 大数据场景：

```python
# c2sar/io/vrt.py（详细设计）
"""基于 GDAL VRT 的虚拟数据管理 — 零拷贝镶嵌、裁剪、压缩包读取。"""

import os
from pathlib import Path
from typing import Literal

# GDAL 虚拟文件协议: /vsizip/{zippath}/{internal_path}
# /vsitar/  同上，用于 .tar/.tar.gz


class VRTBuilder:
    """VRT 虚拟镶嵌构建器。"""
    
    def build_mosaic(
        self,
        source_tiles: list[str],  # GDAL 支持的文件路径列表
        output_vrt: str,
        src_nodata: float | None = None,
        merge_mode: Literal["first", "last", "mean"] = "first",
    ) -> None:
        """
        用 gdal.BuildVRT() 构建虚拟镶嵌。
        
        特点:
        - 生成的 .vrt 是纯 XML 小文件（几 KB）
        - 不复制数据，按需从源文件读取
        - 支持混合分辨率 / 混合投影（自动重采样）
        """
        from osgeo import gdal
        gdal.BuildVRT(
            output_vrt,
            source_tiles,
            srcNodata=src_nodata,
            resolution="highest",    # 用最高分辨率
            outputBounds=self._union_bounds(source_tiles),
        )
    
    def subset_by_aoi(
        self,
        source_vrt_or_file: str,
        output_vrt: str,
        aoi_bbox: tuple[float, float, float, float],  # (xmin, ymin, xmax, ymax)
        crop_to_cutline: bool = True,
    ) -> None:
        """
        对大图做 AOI 裁剪，输出仍为 VRT（零拷贝）。
        
        优势: 不实际读写像素，只改 VRT 元数据中的窗口参数。
        gdal.Warp() 时加 -cutline 可结合矢量边界裁剪。
        """
        from osgeo import gdal, gdalconst
    
    def add_band_functions(
        self,
        source_vrt: str,
        output_vrt: str,
        algorithm: Literal["median", "mean", "min", "max"],
        band_indices: list[int],
    ) -> None:
        """
        用 VRT Processed Dataset 添加波段函数。
        
        GDAL 3.9+ 支持 Built-in 函数:
        - Expression: "(B1+B2)/2"
        - LocalScaleOffset
        - BandAffineCombination
        - Trimming
        - LUT
        
        我们用它实现: 多景时间序列统计（年均值、变化检测）
        """
        ...


class CompressedFileHandler:
    """处理 .SAFE / .zip / .tar.gz 中的 SAR 数据 — 不解压直接读取。"""
    
    SAR_FORMATS = {
        ".SAFE": "SENTINEL1",
        ".zip": "GENERIC_ZIP",
        ".tar.gz": "GENERIC_TAR",
        ".tar": "GENERIC_TAR",
        ".h5": "HDF5",
    }
    
    def can_open_compressed(self, path: str) -> bool:
        """检测是否可以用 VSI 虚拟协议打开。"""
        ext = Path(path).suffix.upper()
        return ext in self.SAR_FORMATS
    
    def open_slc_safe(
        self,
        safe_path: str,
        band: int = 1,
        subswath: str | None = None,
    ) -> "gdal.Dataset":
        """
        直接读取 .SAFE 中的 SLC TIFF，不解压。
        
        GDAL VSI 协议示例:
        /vsizip/path/to/S1A_IW_SLC__1SDV_20230101.SAFE/manifest.safe
        /vsizip/path/to/S1A_IW_SLC__1SDV_20230101.SAFE/SIW/measurement/s1a-iw1-slcv-*.tiff
        
        返回 gdal.Dataset，可像本地文件一样使用。
        支持 GDAL 虚拟文件系统的所有操作（随机读写、子集读取）。
        """
        from osgeo import gdal
        import zipfile
        
        if not zipfile.is_zipfile(safe_path):
            raise ValueError(f"Not a valid ZIP file: {safe_path}")
        
        vsi_path = f"/vsizip/{os.path.abspath(safe_path)}"
        manifest_path = f"{vsi_path}/manifest.safe"
        
        # 读取 manifest 获取子带信息
        # 动态构建measurement文件路径
        ...
    
    def open_from_tar(
        self,
        tar_path: str,
        internal_path: str,
    ) -> "gdal.Dataset":
        """从 tar 文件中读取特定内部路径的文件。"""
        return gdal.Open(f"/vsitar/{os.path.abspath(tar_path)}/{internal_path}")
```

**关键技术：/vsizip 虚拟文件系统**：
- GDAL 内置，无需额外库
- 支持随机读写（Seekable）
- 支持大文件（>4GB ZIP）
- 多线程并发读取同一压缩包的不同部分

### 15.3 DEM 管理与缓存

```python
# c2sar/io/dem_manager.py（详细设计）
"""DEM 自动下载、缓存、VRT 镶嵌管理 — 解决 ISCE2 DEM 失败问题。"""

from dataclasses import dataclass, field
from enum import Enum
import hashlib


class DEMSource(Enum):
    COPERNICUS_30m = "copernicus_30m"    # 推荐: 全球覆盖，高精度
    SRTM_30m = "srtm_30m"                # SRTM 1 arc-sec
    SRTM_90m = "srtm_90m"                # SRTM 3 arc-sec
    AW3D30 = "aw3d30"                    # ALOS DEM 30m


@dataclass
class DEMTile:
    tile_id: str          # "N35E115" 格式
    source: DEMSource
    file_path: Path
    vrt_path: Path | None
    bytes_size: int
    md5_hash: str | None
    last_accessed: float  # timestamp


@dataclass
class DEMCacheDB:
    """SQLite 数据库跟踪本地 DEM 缓存。"""
    db_path: Path = field(default_factory=lambda: Path.home() / ".c2sar" / "dem_cache.db")
    
    def register_tile(self, tile: DEMTile) -> None:
        """注册新 tile 到缓存数据库。"""
        ...
    
    def find_tile(self, tile_id: str, source: DEMSource) -> DEMTile | None:
        """查找已缓存的 tile。"""
        ...
    
    def get_tiles_for_bbox(
        self,
        bbox: tuple[float, float, float, float],  # (S, W, N, E)
        source: DEMSource,
    ) -> list[DEMTile]:
        """返回覆盖指定 bbox 的所有缓存 tile。"""
        ...


class DEMManager:
    """
    DEM 管理器 — 自动下载 + VRT 镶嵌 + LRU 缓存。
    
    ISCE2 常见问题修复:
    1. SRTM 命名: "N35E115.hgt" vs "N35E115.SRTMGL1.hgt.zip" — 混乱
    2. 下载链接失效: 使用 Copernicus 替代
    3. 镶嵌时空洞: 海洋区域无数据 → 用 WGS84 椭球高度填充
    """
    
    DEFAULT_CACHE_DIR = Path.home() / ".c2sar" / "dem_cache"
    
    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or self.DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db = DEMCacheDB(self.cache_dir / "cache.db")
    
    def get_dem_for_bbox(
        self,
        bbox: tuple[float, float, float, float],
        source: DEMSource = DEMSource.COPERNICUS_30m,
        create_vrt: bool = True,
        use_cache: bool = True,
    ) -> tuple[Path, Path]:
        """
        获取指定 bbox 的 DEM 数据。
        
        流程:
        1. 查询 SQLite 缓存数据库
        2. 缺失的 tile → 从对应源下载（Copernicus OpenHub / AWS S3）
        3. 注册到缓存数据库（MD5 校验）
        4. 用 gdal.BuildVRT 镶嵌所有覆盖 bbox 的 tiles
        5. 返回: (dem_tiff_or_vrt, vrt_path)
        
        输出格式: VRT（零拷贝镶嵌）或 GeoTIFF（全量写入，>90% 覆盖时）
        """
        needed_tiles = self._tiles_for_bbox(bbox, source)
        cached = []
        missing = []
        
        for tile_id in needed_tiles:
            cached_tile = self.db.find_tile(tile_id, source)
            if cached and use_cache:
                cached.append(cached_tile)
            else:
                missing.append(tile_id)
        
        # 下载缺失 tiles
        for tile_id in missing:
            self._download_tile(tile_id, source)
        
        # 构建 VRT 镶嵌
        all_tiles = cached + [self._tile_path(t, source) for t in missing]
        vrt_path = self.cache_dir / f"mosaic_{hashlib.md5(str(bbox).encode()).hexdigest()[:8]}.vrt"
        
        vrt_builder = VRTBuilder()
        vrt_builder.build_mosaic(
            [str(t) for t in all_tiles],
            str(vrt_path),
            src_nodata=-32768,
        )
        
        return str(vrt_path), str(vrt_path)  # (data source, vrt path)
    
    def _download_tile(self, tile_id: str, source: DEMSource) -> Path:
        """从对应源下载单个 DEM tile。"""
        if source == DEMSource.COPERNICUS_30m:
            return self._download_copernicus(tile_id)
        elif source == DEMSource.SRTM_90m:
            return self._download_srtm_90(tile_id)
        ...
    
    def _download_copernicus(self, tile_id: str) -> Path:
        """
        从 Copernicus OpenHub 下载 30m DEM。
        
        Copernicus 公开访问 (无需认证):
        https://copernicus-dem-30m.s3.amazonaws.com/{tile_id}/...
        
        tile_id 格式: N35E115 (SRTM 兼容格式)
        """
        import boto3  # AWS SDK
        
        s3_client = boto3.client("s3", endpoint_url="https://s3.eu-central-1.amazonaws.com")
        bucket = "copernicus-dem-30m"
        
        key = f"{tile_id}/{tile_id}_DSM.tif"
        local_path = self.cache_dir / f"{tile_id}.tif"
        
        # 多部分下载，支持断点续传
        s3_client.download_file(bucket, key, str(local_path))
        
        # MD5 校验
        self._verify_md5(local_path, expected_md5=None)  # 可以记录预期值
        
        self.db.register_tile(DEMTile(
            tile_id=tile_id,
            source=DEMSource.COPERNICUS_30m,
            file_path=local_path,
            vrt_path=None,
            bytes_size=local_path.stat().st_size,
            md5_hash=None,
            last_accessed=0,
        ))
        
        return local_path
```

**Copernicus DEM vs SRTM**：
- Copernicus: 全球覆盖（含海洋→椭球高度），WGS84 椭球，1 arc-sec (~30m)，公开访问
- SRTM: 部分水域覆盖差，EGM96 大地高的，需要拼接，US 服务器常限速

### 15.4 轨道文件下载与管理

```python
# c2sar/orbit_download/s1_orbits.py（详细设计）
"""
Sentinel-1 轨道文件下载 — 解决 ISCE2 fetchOrbit 频繁失败问题。

常见失败原因:
1. URL 变更: ESA 从 scihub → Copernicus Data Space Ecosystem (2023)
2. 认证失效: gnssuser/gnsspass 凭证废弃
3. 文件名解析错误: POEORB 命名规则复杂（OPOD/PPOD/VPOD）

解决策略:
1. 多源 fallback: Copernicus Data Space → ASF → 手动指定路径
2. sentineleof 库 (scottstanie): 专门处理 EOF 下载，自动重试
3. LRU 文件缓存 + SHA256 校验
"""

class SentinelOrbitDownloader:
    """
    多源 Sentinel-1 轨道文件下载器。
    
    源优先级（从高到低）:
    1. 本地缓存（~/.c2sar/orbit_cache/）
    2. Copernicus Data Space (需要 CDS API 凭证)
    3. ASF (Alaska Satellite Facility) - 无需认证
    4. 用户手动指定路径
    """
    
    SOURCE_URLS = {
        "copernicus": "https://zipper.dataspace.copernicus.eu/odata/v1/",
        "asf_poeorb": "https://s1qc.asf.alaska.edu/aux_poeorb/",
        "asf_resorb": "https://s1qc.asf.alaska.edu/aux_resorb/",
    }
    
    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or Path.home() / ".c2sar" / "orbit_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._init_cache_db()
    
    def get_orbit(
        self,
        safe_path: str | datetime,
        orbit_type: Literal["POEORB", "RESORB", "auto"] = "auto",
        sources: list[str] | None = None,
    ) -> Path:
        """
        获取轨道文件，多源 fallback。
        
        流程:
        1. 从缓存查找（文件名/MD5）
        2. 根据 safe_name/slc_time 确定所需时间窗口
        3. 按优先级尝试下载
        4. 校验 SHA256，存储到缓存
        """
        ...
    
    def _fetch_from_copernicus(self, orbit_id: str) -> Path:
        """从 Copernicus Data Space 下载（需要 .cdsapirc 凭证）。"""
        import cdsapi
        c = cdsapi.Client()
        # CDS API 不直接提供 orbit，需要用 OData API
        ...
    
    def _fetch_from_asf(self, safe_or_time) -> Path:
        """
        从 ASF 下载（无需认证，推荐默认使用）。
        
        ASF 命名格式简单: S1A_OPER_AUX_POEORB_OPOD_*.EOF
        """
        url = f"{self.SOURCE_URLS['asf_poeorb']}{filename}"
        return self._download_and_cache(url)
    
    def _fetch_from_sentineleof(self, safe_path: str) -> Path:
        """
        使用 sentineleof 库（推荐）。
        
        sentineleof (https://github.com/scottstanie/sentineleof)
        自动处理 URL 更新、认证、时间窗口匹配。
        """
        import sentineleof
        orbit_path = sentineleof.download(safe_path, self.cache_dir)
        return Path(orbit_path)
```

### 15.5 缓存系统设计

统一的本地缓存管理器，减少重复下载和存储：

```python
# c2sar/io/cache.py（详细设计）
"""统一的本地缓存管理 — DEM、Orbit、Auxiliary 数据。"""

from pathlib import Path
import json
import shutil


class C2SARCache:
    """
    统一缓存管理器。
    
    目录结构:
    ~/.c2sar/
        cache.db          ← SQLite 元数据库（轻量）
        dem_cache/        ← DEM tiles (VRT references, TIF files)
        orbit_cache/      ← EOF orbit files
        aux_cache/        ← 其它辅助数据（大气模型、SLC metadata）
        scratch/          ← 中间处理文件（大，可配置清理策略）
    
    LRU 淘汰策略:
    - DEM: 保留最近 N 个 bbox 的 tiles（默认 50 GB 上限）
    - Orbit: 保留所有已下载（SHA256 校验），占用小
    - Scratch: 自动清理（保留最近 N 次运行）
    """
    
    SCRATCH_CLEANUP_POLICY = "last_n_runs"  # last_n_runs | size_limit | never
    SCRATCH_KEEP_RUNS = 3
    MAX_CACHE_SIZE_GB = 50
    
    def __init__(self, cache_root: Path | None = None):
        self.cache_root = cache_root or Path.home() / ".c2sar"
        self.scratch_dir = self.cache_root / "scratch"
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
    
    def get_scratch_path(self, job_id: str) -> Path:
        """为每次处理创建独立 scratch 子目录。"""
        p = self.scratch_dir / job_id
        p.mkdir(exist_ok=True)
        return p
    
    def cleanup_scratch(self, job_id: str | None = None) -> int:
        """
        清理 scratch 目录。
        
        job_id 为 None → 清理所有旧运行（保留最近 N 次）
        返回: 释放的字节数
        """
        if job_id:
            shutil.rmtree(self.scratch_dir / job_id, ignore_errors=True)
            return 0
        
        runs = sorted(
            [d for d in self.scratch_dir.iterdir() if d.is_dir()],
            key=lambda d: d.stat().st_mtime,
        )
        for old_run in runs[:-self.SCRATCH_KEEP_RUNS]:
            size = sum(f.stat().st_size for f in old_run.rglob("*") if f.is_file())
            shutil.rmtree(old_run)
            return size
        return 0
    
    def get_cache_info(self) -> dict:
        """返回缓存统计信息。"""
        total_size = sum(
            f.stat().st_size 
            for f in self.cache_root.rglob("*") 
            if f.is_file()
        )
        return {
            "total_size_gb": total_size / 1e9,
            "dem_tiles": len(list((self.cache_root / "dem_cache").glob("*.tif"))),
            "orbit_files": len(list((self.cache_root / "orbit_cache").glob("*.EOF"))),
        }
```

### 15.6 AOI 早期裁剪策略

在 Pipeline 早期做 AOI 裁剪，避免全图处理浪费资源：

```python
# c2sar/io/aoi.py（详细设计）
"""AOI 裁剪工具 — 在 Pipeline 早期（配准前）裁剪，节省计算和存储。"""

from osgeo import gdal, gdalconst, ogr
import numpy as np


class AOICropper:
    """
    早期 AOI 裁剪策略。
    
    裁剪时机选择:
    - 配准前: 用 AOI 裁剪 master SLC → 只对裁剪区域配准
    - 配准后: 用 AOI 裁剪 slave SLC / 干涉图
    - 最终输出: 对地理坐标结果做精确裁剪
    
    实现方式:
    1. gdal.BuildVRT() + dstwin → 创建裁剪 VRT（全分辨率）
    2. gdal.Translate() → 输出裁剪后的 TIF（节省磁盘）
    3. 内存操作: gdal.Dataset.ReadWrite() → 直接操作子集数组
    """
    
    def crop_before_registration(
        self,
        master_slc: str,
        aoi_bbox: tuple[float, float, float, float],  # (xmin, ymin, xmax, ymax) [deg]
        output_dir: Path,
    ) -> dict[str, Path]:
        """
        配准前裁剪 master SLC。
        
        返回:
        {
            "cropped_slc": Path,
            "crop_box": (xoff, yoff, xsize, ysize),  # 用于后续子像素级配准
        }
        
        优势:
        - slave 配准时只在 AOI 范围内搜索
        - 干涉图只生成 AOI 部分
        - 全流程节省 50-80% 计算量（取决于 AOI 大小）
        """
        ...
    
    def crop_using_vector(
        self,
        input_raster: str,
        vector_path: str,  # .shp / .geojson
        output_path: str,
        crop_to_cutline: bool = True,
    ) -> None:
        """
        用矢量边界做精确裁剪（支持凹多边形、岛屿等复杂形状）。
        
        gdal.Warp() 支持:
        - 多边形裁切（-cutline）
        - 坐标系自动转换
        -nodata 填充外部区域
        """
        from osgeo import gdal
        gdal.Warp(
            output_path,
            input_raster,
            cutlineDSName=vector_path,
            cropToCutline=crop_to_cutline,
            dstNodata=np.nan,
            creationOptions=["COMPRESS=LZW", "TILED=YES"],
        )
```

### 15.7 数据 I/O 子包结构（更新）

```
c2sar/io/
├── __init__.py
├── vrt.py               # 【新增】VRT 构建器（镶嵌/裁剪/压缩包）
├── dem_manager.py       # 【新增】DEM 下载 + Copernicus VRT 镶嵌 + 缓存
├── orbit_cache.py       # 【新增】轨道文件缓存 + 多源下载
├── aoi.py               # 【新增】AOI 裁剪工具
├── cache.py             # 【新增】统一缓存管理器
├── sentinel_safe.py     # 【新增】.SAFE 直接读取（VSI）
├── raster_io.py         # 重写: COG 生成 + 瓦片服务
└── hdf5_timeseries.py   # 重写: MintPy 兼容 HDF5 时序格式
```

---

## 16. 实施路线图

### Phase 1：基础设施（~1-2 周）

**目标**：包化 + 消除重复 + 日志，不改变现有功能。

| 任务 | 优先级 | 估时 |
|------|--------|------|
| 创建 `pyproject.toml` + `__init__.py`，正式包化 | P0 | 1d |
| 删除所有 `sys.path.insert`，改为包导入 | P0 | 1d |
| 提取 `OrbitInterpolator` → `c2sar/core/orbit.py` | P0 | 1d |
| 提取坐标转换 → `c2sar/core/coordinates.py` | P0 | 0.5d |
| 提取公共辅助函数 → `c2sar/core/` | P1 | 0.5d |
| 创建 `c2sar/constants.py` | P1 | 0.5d |
| 引入 `logging` 替换所有 `print()` | P1 | 1d |
| 创建 `c2sar/exceptions.py` | P2 | 0.5d |

### Phase 1.5：数据 I/O 基础设施（与 Phase 2 并行，~2 周）

**目标**：建立 VRT 虚拟数据、DEM/Orbit 缓存基础设施（§15），解决现有软件常见的数据管理痛点。可与 Phase 2 并行执行。

| 任务 | 优先级 | 估时 |
|------|--------|------|
| 实现 `VRTBuilder` + 压缩包虚拟读取（`/vsizip`）（§15.2） | P0 | 2d |
| 实现 `DEMManager` + Copernicus DEM 自动下载/VRT 镶嵌（§15.3） | P0 | 2d |
| 实现 `SentinelOrbitDownloader` + 多源 fallback + LRU 缓存（§15.4） | P0 | 2d |
| 实现 `C2SARCache` 统一缓存管理器（SQLite 元数据）（§15.5） | P1 | 1d |
| 实现 `AOICropper` 早期 AOI 裁剪（§15.6） | P1 | 1d |
| 集成 DEM Manager → Pipeline 早期自动 DEM 准备 | P0 | 0.5d |
| 集成 Orbit Downloader → Sensor Adapter 自动补全轨道 | P0 | 0.5d |

### Phase 2：数据模型 + Sensor Adapter + Schema v2 + QC 模块（~3-4 周）

**目标**：统一数据模型，实现 Sensor Adapter 抽象，引入 YAML Schema v2（§12）和轨道/多普勒质检模块（§11）。

| 任务 | 优先级 | 估时 |
|------|--------|------|
| 实现 `SARMetadata` / `SLCProduct` dataclass（基于 §12 Schema v2） | P0 | 2d |
| 实现 Pydantic 验证模型 `SARProductSchema`（§12.3） | P0 | 1.5d |
| 实现 `SensorAdapter` ABC | P0 | 1d |
| 重构 `lt1_l1_processor.py` → `LuTanAdapter`（移除 DC=0 硬编码，集成 DC 自估计） | P0 | 3d |
| 重构 `dj1_l1_processor.py` → `DJ1Adapter` | P0 | 2d |
| 拆分 `s1_zip_dinsar.py` → `Sentinel1Adapter` + 子模块 | P0 | 3d |
| 实现 `orbit_qc.py`：轨道质检（§11.2，4 项检查 + 报告） | P0 | 1.5d |
| 实现 `orbit_smooth.py`：Chebyshev 拟合 + 迭代离群点剔除（§11.3） | P0 | 1.5d |
| 实现 `doppler_qc.py`：DC/PRF 一致性检查 + 混叠检测（§11.4） | P0 | 1d |
| 实现传感器注册机制 | P1 | 0.5d |
| 实现 v1→v2 YAML 迁移工具（§12.4，向后兼容旧格式） | P1 | 1d |

### Phase 3：Pipeline + 计算后端（~2-3 周）

**目标**：实现可组合 Pipeline 和计算后端切换。

| 任务 | 优先级 | 估时 |
|------|--------|------|
| 实现 `PipelineConfig` + YAML I/O | P0 | 1d |
| 实现 `Pipeline` runner + Step 注册机制 | P0 | 2d |
| 实现 `NumpyBackend`（整合现有 Numba 代码） | P0 | 2d |
| 实现 `ComputeBackend` Protocol | P0 | 0.5d |
| 实现 `select_backend()` | P0 | 0.5d |
| 将 `dinsar.py` 的 8 步 pipeline 迁移到 Step 函数 | P0 | 3d |
| 实现 `Geo2Rdr` / `Rdr2Geo` 类 | P1 | 2d |
| 实现 `Raster` I/O 类 | P1 | 1d |

### Phase 4：GPU 加速 — ISCE3→OpenCL 移植（~3-4 周）

**目标**：基于 §5.8 移植方案和 §6.3 kernel 设计，实现 OpenCL 后端，关键几何算法 GPU 加速。

#### 4a. OpenCL 基础设施（~3d）

| 任务 | 优先级 | 估时 | 产出 / 验收标准 |
|------|--------|------|----------------|
| 实现 `OpenCLBackend` 类：平台/设备选择、上下文、命令队列、kernel 编译缓存 | P0 | 1.5d | `backend/opencl_backend.py`，可通过 `get_backend("opencl")` 获取 |
| 实现 `cl.Buffer` 封装：Host↔Device 传输、dtype 映射、自动 double 精度检查 | P0 | 1d | 参考 §5.8.4 数据传输设计，断言 `cl_khr_fp64` 可用 |
| Kernel 编译管线：`.cl` 文件加载 → `cl.Program` → 编译选项 (`-cl-std=CL1.2 -cl-mad-enable`) | P0 | 0.5d | 支持热重载（开发期）+ 缓存（生产期） |

#### 4b. geo2rdr OpenCL kernel 移植（~5d）— 核心交付件

| 任务 | 优先级 | 估时 | ISCE3 来源 → 目标 | 验收标准 |
|------|--------|------|-------------------|---------|
| 移植 `r_east()` + `llh_to_xyz()` + `xyz_to_llh()` | P0 | 0.5d | `Ellipsoid.h:196-238` → `kernels/geo2rdr.cl` 前 80 行 | 与 NumPy 参考实现逐像素误差 < 1e-10 |
| 移植 `hermite_orbit_interp()` 4 点 Hermite 插值 | P0 | 1.5d | `InterpolateOrbit.icc:15-109` → `kernels/geo2rdr.cl` (~80 行) | 轨道位置误差 < 1e-6 m，需处理 `__global` 数组寻址 |
| 移植 `update_aztime()` 粗搜索 | P0 | 0.5d | `Geo2Rdr.icc:53-112` → `kernels/geo2rdr.cl` (~30 行) | 15 点扫描逻辑与 CPU 路径结果一致 |
| 移植 `doppler_aztime_diff_zero()` + `geo2rdr_kernel()` 主入口 | P0 | 1d | `Geo2Rdr.icc:14-48, 117-179` + `gpuGeo2rdr.cu:28-90` → `kernels/geo2rdr.cl` 主 kernel | Newton-Raphson 收敛结果与 Numba CPU 路径逐像素一致（方位时间差 < 1e-9 s，斜距差 < 1e-3 m） |
| Python 端 dispatch：`Geo2Rdr._run_opencl_block()` 实现 | P0 | 1d | 参考 §6.1 设计 → `geometry/geo2rdr.py` | 自动分块、Host↔Device 传输、结果写入 Raster |
| 端到端集成：`geo2rdr` step 使用 `--backend opencl` 运行完整场景 | P0 | 0.5d | — | 与 `--backend numba` 输出 pixel-wise 一致 |

#### 4c. 其他 kernel 移植（~4d）

| 任务 | 优先级 | 估时 | 说明 |
|------|--------|------|------|
| `coherence_kernel`（OpenCL）：滑窗相干性估计 | P0 | 1d | 窗口归约，直接从 `interferometry.py` 的 Numba 版本翻译 |
| `resample_sinc_kernel`（OpenCL）：sinc 插值重采样 | P1 | 1.5d | 参考 `resampler.py` 的 `_resample_slc_numba`，需 sinc 权重表作 `__constant` buffer |
| `goldstein_filter_kernel`（OpenCL）：频域滤波 | P2 | 1d | 依赖 GPU FFT（gpyfft/VkFFT），可延后 |
| GPU FFT 集成（gpyfft 或 reikna） | P2 | 0.5d | Goldstein 滤波前置依赖 |

#### 4d. 性能验证（~2d）

| 任务 | 优先级 | 估时 | 验收标准 |
|------|--------|------|---------|
| geo2rdr 基准测试：Numba CPU vs OpenCL GPU（Sentinel-1 全景，~15000×25000） | P0 | 1d | GPU 路径至少 5× 加速，结果逐像素一致 |
| coherence + resample 基准测试 | P1 | 0.5d | 记录吞吐量（Mpixel/s）和显存峰值 |
| 多设备兼容性：NVIDIA / AMD / Intel iGPU 测试 | P1 | 0.5d | 至少 NVIDIA 正常运行；不支持 fp64 的设备自动 fallback 到 Numba |

### Phase 5：测试 + CLI（~1-2 周）

**目标**：完善测试覆盖和用户接口。

| 任务 | 优先级 | 估时 |
|------|--------|------|
| 搭建 pytest 框架 + conftest | P0 | 0.5d |
| 核心算法单元测试（orbit、coordinates、geo2rdr） | P0 | 2d |
| 后端测试（numpy vs opencl 结果一致性） | P0 | 1d |
| Sensor adapter 测试（各卫星数据解析） | P1 | 2d |
| Pipeline 集成测试（小数据集端到端） | P1 | 2d |
| CLI 入口实现（`c2sar process --sensor ...`） | P2 | 1d |

### Phase 6：时序 InSAR（~4-6 周）

**目标**：实现 SBAS/PSI 时序 InSAR 处理能力（§13）。

| 任务 | 优先级 | 估时 |
|------|--------|------|
| 实现 `timeseries/network.py`：干涉对网络生成（时间/空间基线约束、MST 优化） | P0 | 2d |
| 实现 `timeseries/sbas.py`：SBAS 反演（SVD 求解、时间正则化） | P0 | 5d |
| 实现 `timeseries/psi.py`：PS 候选点选取（振幅离散指数）+ 稀疏网络估计 | P1 | 5d |
| 实现 `timeseries/velocity.py`：形变速率拟合、时间函数模型 | P0 | 2d |
| 实现时序 Pipeline step 注册 + 批量干涉对编排 | P0 | 3d |
| 时序结果 I/O（HDF5 时间序列数据集 + 元数据） | P1 | 1.5d |
| 时序 InSAR 集成测试（小数据集端到端 SBAS） | P0 | 2d |

### Phase 7：大气/电离层校正（~3-4 周）

**目标**：实现大气和电离层延迟校正（§13.3、§13.4），重点支持 L 波段 LT-1。

| 任务 | 优先级 | 估时 |
|------|--------|------|
| 实现 `atmosphere/era5.py`：ERA5 数据下载（cdsapi）+ 对流层延迟计算 | P0 | 3d |
| 实现 `atmosphere/gacos.py`：GACOS 通用大气校正接口 | P1 | 2d |
| 实现 `atmosphere/stratified.py`：分层大气延迟估计（DEM 相关项拟合） | P1 | 2d |
| 实现 `ionosphere/split_spectrum.py`：频谱分离法电离层校正（L 波段必需） | P0 | 4d |
| 实现 `ionosphere/faraday_rotation.py`：法拉第旋转校正（全极化数据） | P2 | 2d |
| 大气校正 Pipeline step 集成 | P0 | 1d |
| 电离层校正验证：LT-1 L 波段 vs C 波段对比测试 | P0 | 2d |

### Phase 8：Web 界面 + Docker 部署（~4-6 周）

**目标**：实现基于 Docker 的 Web 处理界面和大数据可视化（§14）。

| 任务 | 优先级 | 估时 |
|------|--------|------|
| FastAPI 后端骨架：项目管理 CRUD、任务提交/状态查询 API | P0 | 3d |
| Celery + Redis 异步任务队列：Pipeline 任务分发与进度上报 | P0 | 2d |
| COG 生成模块：处理结果自动转为 Cloud Optimized GeoTIFF | P0 | 1.5d |
| 瓦片服务集成（titiler/rio-tiler）：动态瓦片 + 色表渲染 | P0 | 2d |
| React 前端：项目列表、参数配置表单、任务监控 | P0 | 5d |
| Leaflet/MapLibre 地图集成：COG 瓦片叠加、AOI 选择、时序动画 | P0 | 3d |
| 结果浏览器：干涉图/形变图/相干性图交互查看 + 点击查询像素值 | P1 | 3d |
| Docker Compose 编排：API + Worker + Redis + Nginx + 前端 | P0 | 2d |
| Dockerfile 优化：多阶段构建、GDAL/OpenCL 运行时、卷挂载 | P1 | 1.5d |
| 用户认证（JWT）+ 多用户隔离 | P2 | 2d |
| 部署文档 + docker-compose 一键启动脚本 | P1 | 1d |

### 路线图总览

| Phase | 内容 | 预估工期 | 里程碑 |
|-------|------|---------|--------|
| **1** | 基础设施（包化、去重、日志） | 1-2 周 | `import c2sar` 可用 |
| **1.5** | 数据 I/O 基础设施（VRT/DEM缓存/Orbit下载） | 2 周（并行 Phase 2） | DEM/Orbit 自动准备，零本地拷贝 |
| **2** | 数据模型 + Adapter + Schema v2 + QC | 3-4 周 | 多卫星数据统一接入 + 元数据质检 |
| **3** | Pipeline + 计算后端 | 2-3 周 | `c2sar process` 端到端 DInSAR |
| **4** | GPU 加速（ISCE3→OpenCL） | 3-4 周 | geo2rdr 5×+ 加速 |
| **5** | 测试 + CLI | 1-2 周 | 80%+ 覆盖率 |
| **6** | 时序 InSAR（SBAS/PSI） | 4-6 周 | 端到端时序形变提取 |
| **7** | 大气/电离层校正 | 3-4 周 | L 波段电离层校正验证 |
| **8** | Web 界面 + Docker | 4-6 周 | 浏览器可操作的 InSAR 处理系统 |
| | **总计** | **~23-33 周** | |

---

## 17. 迁移策略

### 17.1 兼容性保证

- Phase 1-1.5 期间保留现有 `bin/dinsar.py` 入口可用
- `SARMetadata.from_yaml_dict()` 兼容现有 v1 YAML 格式（自动检测 `schema_version` 字段）
- v1→v2 YAML 迁移工具提供自动转换（§12.4）
- 新旧代码可共存，逐步迁移
- Phase 6-8 为纯新增功能，不影响已有处理流程

### 17.2 验证方法

每个 Phase 完成后，用相同的输入数据（选择一个小场景），验证：
1. 新代码输出与旧代码输出数值一致（逐像素对比）
2. 性能不劣于旧代码

### 17.3 回滚方案

- 每个 Phase 对应一个 git 分支（`phase-1/packaging`、`phase-1.5/io-cache`、`phase-2/adapters`、...）
- 主分支始终保持可运行状态
- 重构不合并到主分支，直到通过 §17.2 的验证
- Phase 6-8 独立分支，可按需跳过或调整优先级

---

## 附录 A：现有代码重复清单

| 重复代码 | 文件 1 | 文件 2 | 文件 3 | 合并目标 |
|---------|--------|--------|--------|---------|
| `OrbitInterpolator` 类 | `geosar.py` | `baseline.py` | — | `core/orbit.py` |
| `OrbitSimulator` 类 | `geosar.py` | `baseline.py` | — | `core/orbit.py` |
| `llh_to_xyz` | `geosar.py` | `baseline.py` | `sar_utils.py` | `core/coordinates.py` |
| `xyz_to_llh` | `geosar.py` | `sar_utils.py` | — | `core/coordinates.py` |
| `_pixel_to_geo` | `dinsar.py` | `s1_zip_dinsar.py` | — | `core/radar_grid.py` |
| `_bbox_contains` | `dinsar.py` | `s1_zip_dinsar.py` | — | `core/types.py` |
| `_fmt_bbox` | `dinsar.py` | `s1_zip_dinsar.py` | — | `core/types.py` |
| `_sample_lanczos_numba` | `ll2sar.py` | `sar2ll.py` | — | `geocoding/interpolation.py` |
| `_try_import_numba` | `ll2sar.py` | `sar2ll.py` | — | `backend/numpy_backend.py` |

## 附录 B：外部依赖清单

### 核心依赖（Phase 1-5）

| 依赖 | 用途 | 必需 | 版本要求 |
|------|------|------|---------|
| numpy | 核心数值计算 | ✅ | >=1.24 |
| scipy | 信号处理、插值 | ✅ | >=1.10 |
| GDAL (osgeo) | 栅格 I/O、地理参考 | ✅ | >=3.6 |
| h5py | HDF5 读写 | ✅ | >=3.8 |
| PyYAML | 配置文件 | ✅ | >=6.0 |
| pydantic | YAML Schema v2 验证（§12） | ✅ | >=2.0 |
| matplotlib | 可视化（可选） | ❌ | >=3.7 |
| requests | 轨道/DEM 下载 | ✅ | >=2.28 |
| numba | CPU JIT 加速 | ❌(推荐) | >=0.57 |
| pyopencl | GPU 加速 | ❌(可选) | >=2022.1 |
| gpyfft / reikna | GPU FFT | ❌(可选) | latest |

### 数据 I/O + 缓存依赖（Phase 1.5）

| 依赖 | 用途 | 必需 | 版本要求 |
|------|------|------|---------|
| boto3 | Copernicus DEM S3 下载 | ❌(推荐) | >=1.26 |
| sentineleof | S1 轨道文件下载（推荐替代 ISCE2 fetchOrbit） | ❌(推荐) | >=2.0 |
| cdsapi | Copernicus Data Space 轨道下载认证 | ❌(可选) | >=0.6 |
| python-dateutil | 轨道/DEM 时间解析 | ✅（已在Python标准库） | - |

### 时序 InSAR + 大气校正依赖（Phase 6-7）

| 依赖 | 用途 | 必需 | 版本要求 |
|------|------|------|---------|
| scikit-learn | PS 候选点聚类、时间函数拟合 | ❌(推荐) | >=1.2 |
| networkx | 干涉对网络拓扑（MST 优化） | ❌(推荐) | >=3.0 |
| cdsapi | ERA5 大气数据下载（Phase 7） | ❌(可选) | >=0.6 |
| netCDF4 | ERA5 数据读取 | ❌(可选) | >=1.6 |

### Web 界面 + Docker 依赖（Phase 8）

| 依赖 | 用途 | 必需 | 版本要求 |
|------|------|------|---------|
| fastapi | Web API 后端 | ❌(Phase 8) | >=0.100 |
| uvicorn | ASGI 服务器 | ❌(Phase 8) | >=0.22 |
| celery | 异步任务队列 | ❌(Phase 8) | >=5.3 |
| redis (py) | Celery broker + 结果后端 | ❌(Phase 8) | >=4.5 |
| titiler / rio-tiler | COG 动态瓦片服务 | ❌(Phase 8) | latest |
| rasterio | COG 生成 + 高级栅格操作 | ❌(推荐) | >=1.3 |
| python-jose | JWT 用户认证 | ❌(Phase 8) | >=3.3 |

## 附录 C：YAML 配置示例

### C.1 SAR 产品参数 — Schema v2（§12）

```yaml
# 由 SensorAdapter 自动生成，Pydantic 验证
schema_version: "2.0"

sensor:
  name: "LuTan-1A"
  mode: "StripMap"
  frequency_band: "L"
  carrier_frequency_hz: 1.26e9
  wavelength_m: 0.23793

orbit:
  source: "precise"                  # predicted | restituted | precise
  reference_epoch: "2026-01-15T00:00:00.000000Z"
  state_vectors:
    - time: "2026-01-15T03:12:00.000000Z"
      position_m: [4512345.678, 2345678.901, 5678901.234]
      velocity_mps: [-1234.567, 5678.901, 4567.890]
    - time: "2026-01-15T03:12:01.000000Z"
      position_m: [4511111.111, 2346912.802, 5683469.124]
      velocity_mps: [-1235.800, 5679.012, 4566.780]
    # ... 更多状态矢量

imaging:
  first_line_utc: "2026-01-15T03:12:05.123456Z"
  last_line_utc: "2026-01-15T03:12:10.654321Z"
  azimuth_lines: 15000
  range_samples: 25000
  prf_hz: 2765.0
  range_sampling_rate_hz: 120.0e6
  range_pixel_spacing_m: 1.248
  azimuth_pixel_spacing_m: 2.156
  near_range_m: 850000.0
  incidence_angle_deg:
    near: 25.3
    far: 42.1
  look_direction: "right"

doppler:
  polynomial_coefficients: [120.5, -0.003, 1.2e-8]   # fd = c0 + c1*τ + c2*τ²
  reference_time_utc: "2026-01-15T03:12:07.000000Z"
  centroid_method: "estimated"       # estimated | zero (LT-1 旧数据标记)

calibration:
  absolute_calibration_factor: 1.0
  noise_equivalent_sigma0: -22.5

# TOPS 特有字段（仅 Sentinel-1 IW/EW 模式需要）
tops:
  num_bursts: 9
  burst_parameters:
    - burst_id: 1
      first_line: 0
      last_line: 1503
      first_valid_line: 15
      last_valid_line: 1488
      azimuth_fm_rate_coeffs: [-2285.3, 0.4567, -1.23e-5]
      doppler_centroid_coeffs: [50.2, -0.0012, 3.4e-9]
```

### C.2 Pipeline 处理配置

```yaml
# c2sar_config.yaml — 处理流程配置
io:
  sensor: sentinel1
  master_slc: /data/S1A_IW_SLC_20230101.SAFE
  slave_slc: /data/S1A_IW_SLC_20230113.SAFE
  dem_file: /data/dem.tif
  master_orbit: null   # 自动下载
  slave_orbit: null
  output_dir: ./output
  scratch_dir: ./scratch

processing:
  range_looks: 8
  azimuth_looks: 2
  filter_type: goldstein
  filter_alpha: 0.5
  coherence_window: 5
  unwrap_method: snaphu
  geo2rdr_threshold: 1.0e-8
  geo2rdr_max_iter: 50
  geo2rdr_lines_per_block: 2000

worker:
  backend: auto          # auto | numpy | opencl
  gpu_platform_id: 0
  gpu_device_id: 0
  num_workers: 8

quality_control:
  orbit_qc: true                    # 启用轨道质检（§11.2）
  orbit_smooth: auto                # auto | always | never
  doppler_qc: true                  # 启用多普勒一致性检查（§11.4）
  max_orbit_gap_s: 2.0              # 轨道状态矢量最大间隔
  max_doppler_alias_ratio: 0.8      # DC/PRF 比值上限

steps:
  multilook: true
  dem_prep: true
  registration: true
  geometry: true
  baseline: true
  interferometry: true
  unwrap: true
  geocode: true
```
