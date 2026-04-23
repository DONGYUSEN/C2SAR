# c2sar/pipeline/config.py
"""Pipeline 配置数据类."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class IOConfig:
    """输入输出路径配置."""

    master_image: Path
    slave_image: Path
    master_yaml: Path
    slave_yaml: Path
    output_dir: Path


@dataclass
class WorkerConfig:
    """单个处理步骤的通用配置."""

    force: bool = False
    nproc: Optional[int] = None


@dataclass
class MultilookConfig(WorkerConfig):
    """多视处理配置."""

    azimuth_looks: int = 4
    range_looks: int = 4
    preserve_phase: bool = True


@dataclass
class DemConfig(WorkerConfig):
    """DEM 配置."""

    dem_path: Optional[Path] = None
    auto_download: bool = True


@dataclass
class RegistrationConfig(WorkerConfig):
    """配准配置."""

    skip_coreg: bool = False
    esd_enabled: bool = False
    esd_apply_low_reliability: bool = False


@dataclass
class GeometryConfig(WorkerConfig):
    """几何建模配置."""

    skip_coreg: bool = False
    geo2rdr_ds: int = 1


@dataclass
class BaselineConfig(WorkerConfig):
    """基线配置."""

    pass


@dataclass
class InterferometryConfig(WorkerConfig):
    """干涉处理配置."""

    remove_flat: bool = True


@dataclass
class UnwrapConfig(WorkerConfig):
    """相位解缠配置."""

    cost_mode: str = "defo"
    tile_rows: Optional[int] = None
    tile_cols: Optional[int] = None
    tile_row_overlap: int = 64
    tile_col_overlap: int = 64
    nproc: Optional[int] = None
    auto_tile_max_pixels: int = 15000000
    auto_reserve_cores: int = 1
    auto_max_nproc: Optional[int] = None
    disable_auto_tile: bool = False
    stop_after_wrapped_phase: bool = False


@dataclass
class GeocodeConfig(WorkerConfig):
    """地理编码配置."""

    output_crs: str = "UTM"
    resolution: Optional[float] = None


@dataclass
class ProcessingConfig:
    """完整处理流程配置."""

    io: IOConfig
    multilook: MultilookConfig = field(default_factory=MultilookConfig)
    dem: DemConfig = field(default_factory=DemConfig)
    registration: RegistrationConfig = field(default_factory=RegistrationConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    interferometry: InterferometryConfig = field(default_factory=InterferometryConfig)
    unwrap: UnwrapConfig = field(default_factory=UnwrapConfig)
    geocode: GeocodeConfig = field(default_factory=GeocodeConfig)

    @property
    def stage_dirs(self) -> dict[str, Path]:
        """返回各步骤的输出目录."""
        out = self.io.output_dir
        return {
            "input": out / "00_input",
            "multilook": out / "01_multilook",
            "dem": out / "02_dem",
            "registration": out / "03_registration",
            "geometry": out / "04_geometry",
            "baseline": out / "05_baseline",
            "interferometry": out / "06_interferometry",
            "geocode": out / "07_geocode",
        }
