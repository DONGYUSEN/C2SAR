# c2sar/backend/numpy_backend.py
"""NumPy/Numba CPU 后端 — 包装 utils/geosar.py 和 utils/multilook.py."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from c2sar.backend.protocol import ComputeBackend

__all__ = ["NumpyBackend"]

_GLOBAL_NUMPY_BACKEND: ComputeBackend | None = None


class NumpyBackend(ComputeBackend):
    """NumPy + Numba CPU 后端.

    包装 utils/geosar.py 的几何计算和 utils/multilook.py 的多视处理。
    """

    name: str = "numpy"
    _device_name: str = "CPU (NumPy + Numba)"

    @property
    def device_name(self) -> str:
        return self._device_name

    def has_fp64_support(self) -> bool:
        return True

    def is_gpu(self) -> bool:
        return False

    def reset(self) -> None:
        pass

    # ------------------------------------------------------------------
    # 内部：获取 utils/geosar 模块（懒加载）
    # ------------------------------------------------------------------
    def _get_geosar(self):
        """懒加载 utils/geosar.py 并返回模块引用."""
        repo_root = Path(__file__).resolve().parent.parent.parent
        if str(repo_root / "utils") not in sys.path:
            sys.path.insert(0, str(repo_root / "utils"))
        import geosar

        return geosar

    def _get_multilook(self):
        """懒加载 utils/multilook.py 并返回模块引用."""
        repo_root = Path(__file__).resolve().parent.parent.parent
        if str(repo_root / "utils") not in sys.path:
            sys.path.insert(0, str(repo_root / "utils"))
        import multilook

        return multilook

    # ------------------------------------------------------------------
    # geo2rdr: LLH → SAR 像素坐标
    # ------------------------------------------------------------------
    def geo2rdr(
        self,
        llh: np.ndarray,
        orbit: np.ndarray,
        wavelength: float,
        prf: float,
        near_range: float,
        range_spacing: float,
        threshold: float = 1e-8,
        max_iter: int = 50,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """从地理坐标 (Lat/Lon/H) 转换为 SAR 像素坐标."""
        gs = self._get_geosar()

        lat_arr = np.asarray(llh[:, 0], dtype=np.float64)
        lon_arr = np.asarray(llh[:, 1], dtype=np.float64)
        h_arr = np.asarray(llh[:, 2], dtype=np.float64)

        n_points = orbit.shape[0]
        times = np.arange(n_points, dtype=np.float64)
        orbit_data = np.column_stack([times, orbit]).tolist()

        yaml_cfg = {
            "orbit_data": orbit_data,
            "t0": float(times[0]),
            "t1": float(times[-1]),
            "prf": float(prf),
            "near_range": float(near_range),
            "range_spacing": float(range_spacing),
            "wavelength": float(wavelength),
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            import yaml

            yaml.dump(yaml_cfg, f)
            tmp_path = f.name

        try:
            geo2rdr = gs.Geo2Rdr(
                tmp_path,
                dem_lat=None,
                dem_lon=None,
                dem_h=None,
                precompute_ecef=False,
            )
            geo2rdr.geo2rdr_threshold = threshold
            geo2rdr.geo2rdr_max_iter = max_iter
            result = geo2rdr.geo2rdr_vectorized(lat_arr, lon_arr, h_arr)
            range_pix, az_pix, slant_range = result[0], result[1], result[2]
            az_time = az_pix / prf
            return az_time, range_pix, slant_range
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # rdr2geo: SAR 像素坐标 → LLH
    # ------------------------------------------------------------------
    def rdr2geo(
        self,
        azimuth_time: np.ndarray,
        range_pix: np.ndarray,
        orbit: np.ndarray,
        wavelength: float,
        near_range: float,
        range_spacing: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """从 SAR 像素坐标转换为地理坐标 (Lat/Lon/H)."""
        gs = self._get_geosar()

        azimuth_time = np.asarray(azimuth_time, dtype=np.float64)
        range_pix_arr = np.asarray(range_pix, dtype=np.float64)

        # 斜距
        slant_range = near_range + range_pix_arr * range_spacing

        # 构建 orbit_data（与 geo2rdr 相同的时间基准）
        n_points = orbit.shape[0]
        times = np.arange(n_points, dtype=np.float64)
        orbit_data = np.column_stack([times, orbit])

        orbit_sim = gs.OrbitSimulator(
            {
                "orbit_data": orbit_data,
                "tmin": float(times[0]),
                "tmax": float(times[-1]),
                "orbit_interpolation": "HERMITE",
            }
        )

        # 卫星位置和速度
        t_abs = azimuth_time + float(times[0])
        S = orbit_sim.position(t_abs)  # (N, 3)
        V = orbit_sim.velocity(t_abs)  # (N, 3)

        # 方向向量（从卫星指向地面）
        r = -S  # rough direction toward Earth center
        r_norm = np.linalg.norm(r, axis=1, keepdims=True)
        r_unit = r / r_norm

        # 地面点 = 卫星位置 + 斜距 * 指向地球方向单位向量
        P = S + slant_range[:, None] * r_unit

        # ECEF → LLH（WGS84 逆运算）
        a = 6378137.0  # WGS84 semi-major axis
        f = 1 / 298.257223563
        e2 = f * (2 - f)

        X, Y, Z = P[:, 0], P[:, 1], P[:, 2]
        lon = np.rad2deg(np.arctan2(Y, X))
        p = np.sqrt(X**2 + Y**2)
        lat = np.arctan2(Z, p * (1 - e2))
        for _ in range(5):  # 迭代求解
            N_ = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
            h = p / np.cos(lat) - N_
            lat = np.arctan2(Z, p * (1 - e2 * N_ / (N_ + h)))

        return lat, lon, np.zeros_like(lat)

    # ------------------------------------------------------------------
    # multilook
    # ------------------------------------------------------------------
    def multilook(
        self,
        slc: np.ndarray,
        azimuth_looks: int,
        range_looks: int,
    ) -> np.ndarray:
        """多视处理."""
        ml = self._get_multilook()
        return ml.multilook(
            slc,
            azimuth_looks,
            range_looks,
            mean=True,
            data_type="complex64",
            boundary="crop",
        )

    # ------------------------------------------------------------------
    # goldstein_filter
    # ------------------------------------------------------------------
    def goldstein_filter(
        self,
        ifg: np.ndarray,
        coherence: np.ndarray,
        alpha: float = 0.5,
        window_size: int = 3,
    ) -> np.ndarray:
        """Goldstein 干涉滤波."""
        n_rows, n_cols = ifg.shape
        filtered = np.zeros_like(ifg, dtype=np.complex64)
        half = window_size // 2
        for i in range(half, n_rows - half):
            for j in range(half, n_cols - half):
                win_ifg = ifg[i - half : i + half + 1, j - half : j + half + 1]
                win_coh = coherence[i - half : i + half + 1, j - half : j + half + 1]
                weight = (win_coh**alpha).mean()
                if abs(win_ifg.mean()) > 1e-10:
                    filtered[i, j] = win_ifg.mean() * (weight / abs(win_ifg.mean()))
                else:
                    filtered[i, j] = win_ifg.mean()
        return filtered

    def interferogram(self, master: np.ndarray, slave: np.ndarray) -> np.ndarray:
        """生成干涉图: master * conj(slave)."""
        return (master * np.conj(slave)).astype(np.complex64)

    def coherence(
        self,
        master_real: np.ndarray,
        master_imag: np.ndarray,
        slave_real: np.ndarray,
        slave_imag: np.ndarray,
        window_size: int = 5,
    ) -> np.ndarray:
        rows, cols = master_real.shape
        half = window_size // 2
        out = np.zeros((rows, cols), dtype=np.float32)
        for i in range(rows):
            r_min = max(0, i - half)
            r_max = min(rows - 1, i + half)
            for j in range(cols):
                c_min = max(0, j - half)
                c_max = min(cols - 1, j + half)
                mr = master_real[r_min : r_max + 1, c_min : c_max + 1]
                mi = master_imag[r_min : r_max + 1, c_min : c_max + 1]
                sr = slave_real[r_min : r_max + 1, c_min : c_max + 1]
                si = slave_imag[r_min : r_max + 1, c_min : c_max + 1]
                cr = np.sum(mr * sr + mi * si)
                ci = np.sum(mr * si - mi * sr)
                pm = np.sum(mr**2 + mi**2)
                ps = np.sum(sr**2 + si**2)
                denom = np.sqrt(pm * ps)
                out[i, j] = np.clip(np.sqrt(cr**2 + ci**2) / denom, 0.0, 1.0) if denom > 1e-10 else 0.0
        return out


def select_backend() -> ComputeBackend:
    """选择可用的计算后端."""
    global _GLOBAL_NUMPY_BACKEND
    if _GLOBAL_NUMPY_BACKEND is None:
        _GLOBAL_NUMPY_BACKEND = NumpyBackend()
    return _GLOBAL_NUMPY_BACKEND
