# c2sar/registration/processor.py
"""RegistrationProcessor — coarse/fine SAR image registration."""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple

GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False


def _read_complex(path: str) -> np.ndarray:
    if not GDAL_AVAILABLE:
        raise RuntimeError("GDAL required")
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError(f"Cannot open {path}")
    n_bands = ds.RasterCount
    band1_type = ds.GetRasterBand(1).DataType
    if n_bands == 1 and band1_type == gdal.GDT_CInt16:
        data = ds.GetRasterBand(1).ReadAsArray()
    else:
        real = ds.GetRasterBand(1).ReadAsArray().astype(np.int16)
        if n_bands >= 2:
            imag = ds.GetRasterBand(2).ReadAsArray().astype(np.int16)
        else:
            imag = np.zeros_like(real)
        data = real + 1j * imag
    ds = None
    return data


def _fft_crosscorr(ref: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    amp_ref = np.abs(ref).astype(np.float32)
    amp_tgt = np.abs(target).astype(np.float32)
    amp_ref -= amp_ref.mean()
    amp_tgt -= amp_tgt.mean()
    corr = np.fft.ifft2(np.fft.fft2(amp_ref) * np.conj(np.fft.fft2(amp_tgt)))
    corr = np.abs(corr)
    max_idx = np.unravel_index(np.argmax(corr), corr.shape)
    dy = float(max_idx[0] - corr.shape[0] // 2)
    dx = float(max_idx[1] - corr.shape[1] // 2)
    return dx, dy


class RegistrationProcessor:
    def __init__(self):
        pass

    def coarse_registration(
        self,
        master_amp: np.ndarray,
        slave_amp: np.ndarray,
        search_window: int = 64,
    ) -> Tuple[float, float]:
        h, w = master_amp.shape
        c_h, c_w = h // 2, w // 2
        sw = search_window // 2
        mr = master_amp[max(0, c_h - sw) : c_h + sw, max(0, c_w - sw) : c_w + sw]
        sl = slave_amp[max(0, c_h - sw) : c_h + sw, max(0, c_w - sw) : c_w + sw]
        return _fft_crosscorr(mr, sl)

    def estimate_offset_field(
        self,
        master_amp: np.ndarray,
        slave_amp: np.ndarray,
        chip_size: int = 64,
        stride: int = 32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = master_amp.shape
        n_chips_y = max(1, (h - chip_size) // stride)
        n_chips_x = max(1, (w - chip_size) // stride)
        az_off = np.full((n_chips_y, n_chips_x), np.nan, dtype=np.float32)
        rg_off = np.full((n_chips_y, n_chips_x), np.nan, dtype=np.float32)
        for iy in range(n_chips_y):
            for ix in range(n_chips_x):
                r0 = iy * stride
                c0 = ix * stride
                mr = master_amp[r0 : r0 + chip_size, c0 : c0 + chip_size]
                sl = slave_amp[r0 : r0 + chip_size, c0 : c0 + chip_size]
                if mr.shape != sl.shape or mr.size < 16:
                    continue
                dx, dy = _fft_crosscorr(mr, sl)
                az_off[iy, ix] = dy
                rg_off[iy, ix] = dx
        return az_off, rg_off

    def fit_polynomial(self, az_off: np.ndarray, rg_off: np.ndarray) -> dict:
        valid = np.isfinite(az_off) & np.isfinite(rg_off)
        if np.sum(valid) < 4:
            return {"a0": float(np.nanmean(az_off)), "b0": float(np.nanmean(rg_off))}
        y_idx, x_idx = np.indices(az_off.shape)
        A = np.column_stack(
            [
                np.ones(valid.sum()),
                x_idx[valid],
                y_idx[valid],
                x_idx[valid] ** 2,
                x_idx[valid] * y_idx[valid],
                y_idx[valid] ** 2,
            ]
        )
        az_vals = az_off[valid]
        rg_vals = rg_off[valid]
        try:
            az_coef = np.linalg.lstsq(A, az_vals, rcond=None)[0]
            rg_coef = np.linalg.lstsq(A, rg_vals, rcond=None)[0]
        except Exception:
            return {"a0": float(np.nanmean(az_off)), "b0": float(np.nanmean(rg_off))}
        return {
            "a0": float(az_coef[0]),
            "a1": float(az_coef[1]),
            "a2": float(az_coef[2]),
            "b0": float(rg_coef[0]),
            "b1": float(rg_coef[1]),
            "b2": float(rg_coef[2]),
        }

    def generate_offset_grid(self, shape: Tuple[int, int], params: dict) -> Tuple[np.ndarray, np.ndarray]:
        rows, cols = shape
        y_idx, x_idx = np.indices((rows, cols), dtype=np.float32)
        y_idx_norm = y_idx / max(1, rows - 1)
        x_idx_norm = x_idx / max(1, cols - 1)
        az_off = (
            params.get("a0", 0.0) + params.get("a1", 0.0) * x_idx_norm + params.get("a2", 0.0) * y_idx_norm
        ).astype(np.float32)
        rg_off = (
            params.get("b0", 0.0) + params.get("b1", 0.0) * x_idx_norm + params.get("b2", 0.0) * y_idx_norm
        ).astype(np.float32)
        return az_off, rg_off

    def resample_sinc(
        self,
        slave: np.ndarray,
        az_off: np.ndarray,
        rg_off: np.ndarray,
        sinc_window: int = 9,
    ) -> np.ndarray:
        from registration.resampler import ImageResampler

        resampler = ImageResampler(sinc_window_size=sinc_window)
        return resampler.resample(slave, (az_off, rg_off))

    def register(
        self,
        master_path: str,
        slave_path: str,
        output_path: str,
        master_yaml_path: Optional[str] = None,
        slave_yaml_path: Optional[str] = None,
    ) -> dict:
        master = _read_complex(master_path)
        slave = _read_complex(slave_path)
        m_amp = np.abs(master).astype(np.float32)
        s_amp = np.abs(slave).astype(np.float32)

        coarse_az, coarse_rg = self.coarse_registration(m_amp, s_amp)

        az_off, rg_off = self.estimate_offset_field(m_amp, s_amp)
        params = self.fit_polynomial(az_off, rg_off)
        params["a0"] = params.get("a0", 0.0) + coarse_az
        params["b0"] = params.get("b0", 0.0) + coarse_rg

        az_grid, rg_grid = self.generate_offset_grid(master.shape[:2], params)
        registered = self.resample_sinc(slave, az_grid, rg_grid)

        _write_complex(output_path, registered)
        return {"coarse_az": coarse_az, "coarse_rg": coarse_rg, "params": params}


def _write_complex(path: str, data: np.ndarray) -> None:
    if not GDAL_AVAILABLE:
        raise RuntimeError("GDAL required")
    rows, cols = data.shape
    driver = gdal.GetDriverByName("GTiff")
    ds = driver.Create(path, cols, rows, 1, gdal.GDT_CFloat32, options=["COMPRESS=LZW", "TILED=YES"])
    ds.GetRasterBand(1).WriteArray(data)
    ds = None
