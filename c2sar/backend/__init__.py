# c2sar/backend/__init__.py
"""ComputeBackend 抽象层."""

from __future__ import annotations

from c2sar.backend.protocol import ComputeBackend
from c2sar.backend.numpy_backend import NumpyBackend
from c2sar.backend.opencl_backend import OpenCLBackend, select_opencl_backend

_GLOBAL_BACKEND: ComputeBackend | None = None


def select_backend(prefer_gpu: bool = True) -> ComputeBackend:
    """选择可用的计算后端.

    Args:
        prefer_gpu: 是否优先使用 GPU（OpenCL）后端
    """
    global _GLOBAL_BACKEND
    if _GLOBAL_BACKEND is None:
        if prefer_gpu:
            try:
                _GLOBAL_BACKEND = OpenCLBackend()
                return _GLOBAL_BACKEND
            except Exception:
                pass
        _GLOBAL_BACKEND = NumpyBackend()
    return _GLOBAL_BACKEND


__all__ = [
    "ComputeBackend",
    "NumpyBackend",
    "OpenCLBackend",
    "select_backend",
    "select_opencl_backend",
]
