# c2sar/core/exceptions.py
"""C2SAR 自定义异常层次结构。"""

from __future__ import annotations


class C2SARError(Exception):
    """C2SAR 所有异常的基类。"""

    pass


# ---------------------------------------------------------------------------
# 传感器 / 数据格式错误
# ---------------------------------------------------------------------------
class SensorError(C2SARError):
    """传感器类型或参数错误。"""

    pass


class SensorNotSupportedError(SensorError):
    """不支持的传感器类型。"""

    pass


class MissingOrbitDataError(SensorError):
    """缺少必需的轨道数据。"""

    pass


class DemError(C2SARError):
    """DEM 相关错误。"""

    pass


class DemNotFoundError(DemError):
    """DEM 文件未找到。"""

    pass


class DemResolutionError(DemError):
    """DEM 分辨率不满足要求。"""

    pass


# ---------------------------------------------------------------------------
# 几何 / 轨道错误
# ---------------------------------------------------------------------------
class GeometryError(C2SARError):
    """几何转换或投影错误。"""

    pass


class OrbitInterpolationError(GeometryError):
    """轨道插值错误（时间范围外、非单调等）。"""

    pass


class CoordinateConversionError(GeometryError):
    """坐标转换错误（LLH↔ECEF 等）。"""

    pass


class ProjectionError(GeometryError):
    """地图投影错误。"""

    pass


class RdrError(GeometryError):
    """距离多普勒成像几何错误。"""

    pass


class RdrGeoError(RdrError):
    """geo2rdr 求解器收敛失败。"""

    pass


# ---------------------------------------------------------------------------
# 干涉测量错误
# ---------------------------------------------------------------------------
class InterferometryError(C2SARError):
    """干涉处理通用错误。"""

    pass


class PhaseUnwrappingError(InterferometryError):
    """相位解缠错误。"""

    pass


class SnaphuError(InterferometryError):
    """Snaphu 执行错误。"""

    pass


class BaselineError(C2SARError):
    """基线估算错误。"""

    pass


class BaselineProductError(BaselineError):
    """基线产品文件读取错误。"""

    pass


# ---------------------------------------------------------------------------
# 配准错误
# ---------------------------------------------------------------------------
class RegistrationError(C2SARError):
    """图像配准错误。"""

    pass


class CoarseRegistrationError(RegistrationError):
    """粗配准失败。"""

    pass


class FineRegistrationError(RegistrationError):
    """精配准失败。"""

    pass


class ResamplingError(RegistrationError):
    """重采样错误。"""

    pass


class CorrelationBelowThresholdError(RegistrationError):
    """相关系数低于阈值。"""

    pass


# ---------------------------------------------------------------------------
# 文件 I/O 错误
# ---------------------------------------------------------------------------
class IOError(C2SARError):
    """文件读写错误。"""

    pass


class FileNotFoundError(IOError):
    """文件不存在。"""

    pass


class UnsupportedFormatError(IOError):
    """不支持的文件格式。"""

    pass


class VRTError(IOError):
    """VRT 虚拟格式错误。"""

    pass


# ---------------------------------------------------------------------------
# 配置 / 参数错误
# ---------------------------------------------------------------------------
class ConfigError(C2SARError):
    """配置文件或参数错误。"""

    pass


class ParameterError(C2SARError):
    """函数参数无效。"""

    pass


# ---------------------------------------------------------------------------
# 并行 / 性能错误
# ---------------------------------------------------------------------------
class ParallelizationError(C2SARError):
    """并行处理错误。"""

    pass


class GPUError(C2SARError):
    """GPU / OpenCL 错误。"""

    pass


class GPUNotAvailableError(GPUError):
    """请求的 GPU 不可用。"""

    pass


class AppleSiliconGPUError(GPUError):
    """Apple Silicon 不支持双精度 OpenCL。"""

    pass


# ---------------------------------------------------------------------------
# 时间序列 InSAR 错误
# ---------------------------------------------------------------------------
class TimeSeriesError(C2SARError):
    """时间序列 InSAR 处理错误。"""

    pass


class MintPyError(TimeSeriesError):
    """MintPy 执行错误。"""

    pass


class LiCSBASError(TimeSeriesError):
    """LiCSBAS 执行错误。"""

    pass
