# c2sar/core/coordinates.py
"""
坐标转换函数 — WGS84 椭球框架。

从 utils/geosar.py 和 utils/sar_utils.py 中提取，
消除重复，统一使用。

参考: ISCE3 core/Ellipsoid.h
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    njit = lambda *args, **kwargs: lambda f: f
    prange = range

# WGS84 parameters (consistent across all implementations)
WGS84_MAJOR_SEMI_AXIS = 6378137.0  # meters
WGS84_ECCENTRICITY_SQUARED = 0.00669437999014


# ---------------------------------------------------------------------------
# LLH → ECEF
# ---------------------------------------------------------------------------


def llh_to_xyz(lat, lon, h):
    """LLH (度, 度, 米) → ECEF (米)。向量或标量均可。"""
    a = WGS84_MAJOR_SEMI_AXIS
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    lat = np.deg2rad(lat)
    lon = np.deg2rad(lon)
    N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    X = (N + h) * np.cos(lat) * np.cos(lon)
    Y = (N + h) * np.cos(lat) * np.sin(lon)
    Z = (N * (1 - e2) + h) * np.sin(lat)
    return np.stack([X, Y, Z], axis=-1)


if NUMBA_AVAILABLE:

    @njit(fastmath=True, cache=True)
    def llh_to_xyz_numba(lat, lon, h):
        """Numba JIT 优化版本 — 单点。"""
        a = WGS84_MAJOR_SEMI_AXIS
        f = 1 / 298.257223563
        e2 = f * (2 - f)
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        N = a / np.sqrt(1 - e2 * np.sin(lat_rad) ** 2)
        x = (N + h) * np.cos(lat_rad) * np.cos(lon_rad)
        y = (N + h) * np.cos(lat_rad) * np.sin(lon_rad)
        z = (N * (1 - e2) + h) * np.sin(lat_rad)
        return np.array([x, y, z])

    @njit(parallel=True, fastmath=True, cache=True)
    def llh_to_xyz_vectorized_numba(lat_array, lon_array, h_array):
        """Numba JIT 向量化版本 — 大数组批量转换。"""
        n = len(lat_array)
        result = np.empty((n, 3), dtype=np.float64)
        for i in prange(n):
            result[i] = llh_to_xyz_numba(lat_array[i], lon_array[i], h_array[i])
        return result
else:

    def llh_to_xyz_numba(lat, lon, h):
        return llh_to_xyz(lat, lon, h)

    def llh_to_xyz_vectorized_numba(lat_array, lon_array, h_array):
        return llh_to_xyz(lat_array, lon_array, h_array)


# ---------------------------------------------------------------------------
# ECEF → LLH
# ---------------------------------------------------------------------------


def xyz_to_llh(XYZ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ECEF (米) → LLH (度, 度, 米)。迭代法。"""
    a = WGS84_MAJOR_SEMI_AXIS
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    X = XYZ[:, 0]
    Y = XYZ[:, 1]
    Z = XYZ[:, 2]
    lon = np.arctan2(Y, X)
    p = np.sqrt(X**2 + Y**2)
    lat = np.arctan2(Z, p * (1 - e2))
    for _ in range(5):
        N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(Z + e2 * N * np.sin(lat), p)
    h = p / np.cos(lat) - N
    return np.rad2deg(lat), np.rad2deg(lon), h


if NUMBA_AVAILABLE:

    @njit(fastmath=True, cache=True)
    def xyz_to_llh_numba(x, y, z):
        """Numba JIT 优化版本 — 单点。"""
        a = WGS84_MAJOR_SEMI_AXIS
        f = 1 / 298.257223563
        e2 = f * (2 - f)
        lon = np.arctan2(y, x)
        p = np.sqrt(x * x + y * y)
        lat = np.arctan2(z, p * (1 - e2))
        for _ in range(5):
            N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
            lat = np.arctan2(z + e2 * N * np.sin(lat), p)
        h = p / np.cos(lat) - N
        return np.degrees(lat), np.degrees(lon), h

    @njit(parallel=True, fastmath=True, cache=True)
    def xyz_to_llh_vectorized_numba(x_array, y_array, z_array):
        """Numba JIT 向量化版本 — 大数组批量转换。"""
        n = len(x_array)
        lat_out = np.empty(n, dtype=np.float64)
        lon_out = np.empty(n, dtype=np.float64)
        h_out = np.empty(n, dtype=np.float64)
        for i in prange(n):
            lat_out[i], lon_out[i], h_out[i] = xyz_to_llh_numba(
                x_array[i], y_array[i], z_array[i]
            )
        return lat_out, lon_out, h_out
else:

    def xyz_to_llh_numba(x, y, z):
        return xyz_to_llh(np.stack([x, y, z], axis=-1))

    def xyz_to_llh_vectorized_numba(x_array, y_array, z_array):
        return xyz_to_llh(np.stack([x_array, y_array, z_array], axis=-1))
