# c2sar/sensors/adapter.py
"""Sensor Adapter 抽象基类 — 统一接口接入多卫星数据."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from c2sar.core.metadata import SARMetadata


class SensorAdapter(ABC):
    """Sensor Adapter 抽象基类。

    所有卫星处理器必须实现此接口，
    将原始数据转换为统一的 SARMetadata + SLC yaml。

    设计原则:
    - 传感器特有逻辑全部封装在 Adapter 内部
    - 输出格式统一为 v2 YAML (SARMetadata)
    - 原始数据不出 Adapter，只出标准中间文件
    """

    NAME: str = ""

    @abstractmethod
    def ingest(
        self,
        input_path: Path,
        output_dir: Path,
        polarization: Optional[str] = None,
    ) -> tuple[Path, SARMetadata]:
        """将原始数据接入处理链。

        Args:
            input_path: 原始数据路径（SAFE/ZIP/XML/目录等）
            output_dir: 输出目录
            polarization: 极化方式（如 "HH"，可选）

        Returns:
            (yaml_path, metadata): 输出的 YAML 路径 + 解析的元数据
        """
        ...

    @abstractmethod
    def get_orbit(
        self,
        metadata: SARMetadata,
        orbit_dir: Optional[Path] = None,
    ) -> Path:
        """获取/补全轨道数据。

        Args:
            metadata: 已解析的元数据
            orbit_dir: 轨道缓存目录

        Returns:
            轨道文件路径
        """
        ...

    @abstractmethod
    def estimate_doppler(
        self,
        slc_path: Path,
        metadata: SARMetadata,
    ) -> list[float]:
        """从 SLC 数据估计多普勒中心多项式。

        如果元数据中的 DC 不可用或为 hardcoded zero，
        则调用此方法进行自估计。

        Args:
            slc_path: SLC 数据路径
            metadata: 已解析的元数据

        Returns:
            DC 多项式系数 [a0, a1, a2] (Hz, Hz/s, Hz/s²)
        """
        ...

    @property
    @abstractmethod
    def supported_polarizations(self) -> list[str]: ...

    @property
    @abstractmethod
    def wavelength(self) -> float: ...


class SensorRegistry:
    _adapters: dict[str, type[SensorAdapter]] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(adapter_cls: type[SensorAdapter]) -> type[SensorAdapter]:
            cls._adapters[name] = adapter_cls
            adapter_cls.NAME = name
            return adapter_cls

        return decorator

    @classmethod
    def get(cls, name: str) -> Optional[type[SensorAdapter]]:
        return cls._adapters.get(name)

    @classmethod
    def list_sensors(cls) -> list[str]:
        return list(cls._adapters.keys())

    @classmethod
    def create(cls, name: str) -> Optional[SensorAdapter]:
        cls_ = cls.get(name)
        return cls_() if cls_ else None
