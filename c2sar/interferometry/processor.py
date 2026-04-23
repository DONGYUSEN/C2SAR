# c2sar/interferometry/processor.py
"""ISCE3-aligned InterferogramProcessor — block-based, backend-driven."""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple

from c2sar.backend.protocol import ComputeBackend

GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False


__all__ = ["InterferogramProcessor", "read_slc_gdal"]


def read_slc_gdal(
    path: str,
    xoff: int = 0,
    yoff: int = 0,
    xsize: Optional[int] = None,
    ysize: Optional[int] = None,
    buf_obj: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Read SLC via GDAL with proper CInt16 → complex64 conversion.

    GDAL ReadAsArray() returns complex64 directly for CInt16 rasters.
    """
    if not GDAL_AVAILABLE:
        raise RuntimeError("GDAL not available")
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError(f"Cannot open {path}")
    band = ds.GetRasterBand(1)
    if xsize is None:
        xsize = band.XSize - xoff
    if ysize is None:
        ysize = band.YSize - yoff
    data = band.ReadAsArray(xoff, yoff, xsize, ysize, buf_obj=buf_obj)
    ds = None
    return data


class InterferogramProcessor:
    """ISCE3-aligned interferogram processor.

    Uses a ComputeBackend (NumPy or OpenCL) for all computational kernels.
    Block-based processing avoids memory issues with large SAR images.
    """

    def __init__(
        self,
        backend: Optional[ComputeBackend] = None,
        coherence_window: int = 5,
        goldstein_window: int = 3,
        goldstein_alpha: float = 0.5,
    ):
        self.backend = backend
        self.coherence_window = coherence_window
        self.goldstein_window = goldstein_window
        self.goldstein_alpha = goldstein_alpha

    def interferogram(
        self,
        master: np.ndarray,
        slave: np.ndarray,
    ) -> np.ndarray:
        """Generate interferogram: master * conj(slave)."""
        if master.shape != slave.shape:
            raise ValueError(f"Shape mismatch: master {master.shape} vs slave {slave.shape}")
        if not np.issubdtype(master.dtype, np.complexfloating):
            raise TypeError(f"master must be complex, got {master.dtype}")
        if not np.issubdtype(slave.dtype, np.complexfloating):
            raise TypeError(f"slave must be complex, got {slave.dtype}")
        if self.backend is not None:
            return self.backend.interferogram(master, slave)
        return (master * np.conj(slave)).astype(np.complex64)

    def coherence(
        self,
        master: np.ndarray,
        slave: np.ndarray,
        window_size: Optional[int] = None,
    ) -> np.ndarray:
        """Compute coherence via sliding-window correlation.

        Border pixels (where the window extends beyond image bounds) are
        computed using clipped indices — not masked — following ISCE3 convention.
        """
        if master.shape != slave.shape:
            raise ValueError(f"Shape mismatch: master {master.shape} vs slave {slave.shape}")
        window_size = window_size or self.coherence_window
        mr = np.ascontiguousarray(master.real, dtype=np.float32)
        mi = np.ascontiguousarray(master.imag, dtype=np.float32)
        sr = np.ascontiguousarray(slave.real, dtype=np.float32)
        si = np.ascontiguousarray(slave.imag, dtype=np.float32)
        if self.backend is not None:
            return self.backend.coherence(mr, mi, sr, si, window_size)
        return _coherence_numpy(mr, mi, sr, si, window_size)

    def goldstein_filter(
        self,
        ifg: np.ndarray,
        coherence: np.ndarray,
        alpha: Optional[float] = None,
        window_size: Optional[int] = None,
    ) -> np.ndarray:
        """Goldstein filter: spectral smoothing weighted by coherence."""
        if ifg.shape != coherence.shape:
            raise ValueError(f"Shape mismatch: ifg {ifg.shape} vs coherence {coherence.shape}")
        alpha = alpha if alpha is not None else self.goldstein_alpha
        window_size = window_size or self.goldstein_window
        if self.backend is not None:
            return self.backend.goldstein_filter(ifg, coherence, alpha, window_size)
        return _goldstein_numpy(ifg, coherence, alpha, window_size)

    def process_pair(
        self,
        master_path: str,
        slave_path: str,
        xoff: int = 0,
        yoff: int = 0,
        xsize: Optional[int] = None,
        ysize: Optional[int] = None,
    ) -> dict:
        """Read SLC pair, compute interferogram + coherence + filtered IFG."""
        master = read_slc_gdal(master_path, xoff, yoff, xsize, ysize)
        slave = read_slc_gdal(slave_path, xoff, yoff, xsize, ysize)
        ifg = self.interferogram(master, slave)
        coh = self.coherence(master, slave)
        filtered = self.goldstein_filter(ifg, coh)
        return {
            "interferogram": ifg,
            "coherence": coh,
            "filtered_ifg": filtered,
            "shape": ifg.shape,
            "dtype": ifg.dtype,
        }


def _coherence_numpy(
    master_real: np.ndarray,
    master_imag: np.ndarray,
    slave_real: np.ndarray,
    slave_imag: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """NumPy coherence with clipped-index border handling (matches OpenCL kernel)."""
    rows, cols = master_real.shape
    half = window_size // 2
    out = np.zeros((rows, cols), dtype=np.float32)
    win_d = np.arange(-half, half + 1, dtype=np.int32)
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


def _goldstein_numpy(
    ifg: np.ndarray,
    coherence: np.ndarray,
    alpha: float,
    window_size: int,
) -> np.ndarray:
    """Pure-NumPy Goldstein filter (fallback when no OpenCL backend)."""
    rows, cols = ifg.shape
    half = window_size // 2
    out = np.zeros_like(ifg, dtype=np.complex64)
    win_range = np.arange(-half, half + 1, dtype=np.int32)
    for i in range(half, rows - half):
        for j in range(half, cols - half):
            ir = i + win_range[:, None]
            ic = j + win_range[None, :]
            ir = np.clip(ir, 0, rows - 1)
            ic = np.clip(ic, 0, cols - 1)
            win_ifg = ifg[ir, ic]
            win_coh = coherence[ir, ic]
            w = np.power(win_coh, alpha).mean()
            mean_val = win_ifg.mean()
            mag = np.abs(mean_val)
            if mag > 1e-10:
                out[i, j] = mean_val * (w / mag)
            else:
                out[i, j] = mean_val
    return out
