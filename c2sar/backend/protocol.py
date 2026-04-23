# c2sar/backend/protocol.py
"""ComputeBackend Protocol — CPU/GPU 后端抽象接口."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class ComputeBackend(ABC):
    """计算后端协议.

    所有计算后端（NumPy CPU、OpenCL GPU）必须实现此接口。
    设计参考 ISCE3 的 `isce3.cuda` 分离模式。
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """后端名称: 'numpy', 'opencl_gpu', 'opencl_cpu'."""

    @property
    @abstractmethod
    def device_name(self) -> str:
        """设备名称 (如 'NVIDIA GeForce GTX 1060')."""

    @abstractmethod
    def has_fp64_support(self) -> bool:
        """是否支持双精度浮点."""

    @abstractmethod
    def is_gpu(self) -> bool:
        """是否为 GPU 设备 (而非 CPU)."""

    @abstractmethod
    def reset(self) -> None:
        """重置设备状态 (释放临时缓存等)."""

    # ---- 几何计算接口 ----

    def geo2rdr(
        self,
        llh: "np.ndarray",
        orbit: "np.ndarray",
        wavelength: float,
        prf: float,
        near_range: float,
        range_spacing: float,
        threshold: float = 1e-8,
        max_iter: int = 50,
    ) -> tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
        """从地理坐标 (Lat/Lon/H) 转换为 SAR 像素坐标 (azimuth_time, range_pix).

        Args:
            llh: (N, 3) 数组，每行 [lat, lon, h] (度, 度, 米)
            orbit: (M, 6) 轨道状态向量 [x, y, z, vx, vy, vz] (m, m/s)
            wavelength: 雷达波长 (m)
            prf: 脉冲重复频率 (Hz)
            near_range: 近距 (m)
            range_spacing: 距离向像素间距 (m)
            threshold: Newton-Raphson 收敛阈值
            max_iter: 最大迭代次数

        Returns:
            (az_time, range_pix, slant_range):
                az_time: (N,) 方位向时间 (s)
                range_pix: (N,) 距离向像素
                slant_range: (N,) 斜距 (m)
        """
        ...

    def rdr2geo(
        self,
        azimuth_time: "np.ndarray",
        range_pix: "np.ndarray",
        orbit: "np.ndarray",
        wavelength: float,
        near_range: float,
        range_spacing: float,
    ) -> tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
        """从 SAR 像素坐标转换为地理坐标 (Lat/Lon/H).

        Args:
            azimuth_time: (N,) 方位向时间 (s)
            range_pix: (N,) 距离向像素
            orbit: (M, 6) 轨道状态向量 [x, y, z, vx, vy, vz]
            wavelength: 雷达波长 (m)
            near_range: 近距 (m)
            range_spacing: 距离向像素间距 (m)

        Returns:
            (lat, lon, h):
                lat: (N,) 纬度 (度)
                lon: (N,) 经度 (度)
                h: (N,) 高度 (m)
        """
        ...

    def multilook(
        self,
        slc: "np.ndarray",
        azimuth_looks: int,
        range_looks: int,
    ) -> "np.ndarray":
        """多视处理 (平均).

        Args:
            slc: (rows, cols) 复 SLC 数据
            azimuth_looks: 方位向视数
            range_looks: 距离向视数

        Returns:
            (rows//azimuth_looks, cols//range_looks) 多视后的 SLC
        """
        ...

    def goldstein_filter(
        self,
        ifg: "np.ndarray",
        coherence: "np.ndarray",
        alpha: float = 0.5,
        window_size: int = 3,
    ) -> "np.ndarray":
        """Goldstein 干涉滤波.

        Args:
            ifg: (rows, cols) 复干涉图
            coherence: (rows, cols) 相干性
            alpha: 滤波强度参数 (0~1)
            window_size: 滤波窗口大小

        Returns:
            (rows, cols) 滤波后的复干涉图
        """
        ...

    def interferogram(self, master: "np.ndarray", slave: "np.ndarray") -> "np.ndarray":
        """生成干涉图: master * conj(slave).

        Args:
            master: (rows, cols) 主图像复数数组
            slave: (rows, cols) 辅图像复数数组

        Returns:
            (rows, cols) 复干涉图
        """
        ...

    def coherence(
        self,
        master_real: "np.ndarray",
        master_imag: "np.ndarray",
        slave_real: "np.ndarray",
        slave_imag: "np.ndarray",
        window_size: int = 5,
    ) -> "np.ndarray":
        """计算干涉相干性.

        Args:
            master_real: (rows, cols) 主图像实部
            master_imag: (rows, cols) 主图像虚部
            slave_real: (rows, cols) 辅图像实部
            slave_imag: (rows, cols) 辅图像虚部
            window_size: 相干性窗口大小

        Returns:
            (rows, cols) 相干性 [0, 1]
        """
        ...
