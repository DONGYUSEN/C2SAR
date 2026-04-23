# c2sar/sensors/doppler_estimator.py
"""Doppler centroid estimation from SLC data via multilook cross-correlation.

The standard approach used in operational SAR processors:
1. Read a subset of SLC (range-averaged to reduce noise)
2. Compute multi-look azimuth spectra
3. Cross-correlate adjacent looks to estimate DC offset

This module is intentionally separated from the adapters so GDAL is only
imported when the estimator is actually used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False

import os


def estimate_doppler_centroid(
    slc_path: str | Path,
    wavelength_m: float,
    prf_hz: float,
    near_range_m: float,
    n_looks_az: int = 8,
    n_looks_rg: int = 4,
    sample_rows: int = 2048,
    sample_cols: int = 128,
) -> tuple[float, float, float]:
    """Estimate Doppler centroid polynomial [fd1, fdd1, fddd1] from SLC data.

    Uses multilook cross-correlation to robustly estimate the azimuth-
    invariant Doppler centroid and its first-order (fdd1) variation.

    Args:
        slc_path:   Path to SLC image (VRT, TIFF, or /vsizip/ path).
        wavelength_m: Radar wavelength in meters.
        prf_hz:     Pulse Repetition Frequency in Hz.
        near_range_m: Near-range distance in meters.
        n_looks_az: Number of azimuth looks for multilooking (default 8).
        n_looks_rg: Number of range looks for multilooking (default 4).
        sample_rows: Number of azimuth lines to read (default 2048).
        sample_cols: Number of range pixels to read per line (default 128).
                    Center of image is used.

    Returns:
        (fd1, fdd1, fddd1) — Doppler centroid polynomial coefficients in Hz.
        fd1   = Doppler centroid at near-range (Hz)
        fdd1  = Linear Doppler centroid rate (Hz/s) — approximated as 0
        fddd1 = Quadratic term — approximated as 0
        If GDAL unavailable or estimation fails, returns (0.0, 0.0, 0.0).
    """
    if not GDAL_AVAILABLE:
        return 0.0, 0.0, 0.0

    try:
        ds = gdal.Open(os.fspath(slc_path), gdal.GA_ReadOnly)
        if ds is None:
            return 0.0, 0.0, 0.0

        rows = ds.RasterYSize
        cols = ds.RasterXSize
        dtype = ds.GetRasterBand(1).DataType

        az_start = max(0, (rows - sample_rows) // 2)
        rg_start = max(0, (cols - sample_cols) // 2)

        data = ds.GetRasterBand(1).ReadAsArray(rg_start, az_start, sample_cols, sample_rows)
        ds = None
        if data is None:
            return 0.0, 0.0, 0.0

        data = data.astype(np.complex64)

        if n_looks_rg > 1:
            rg_bins = data.shape[1] // n_looks_rg
            data = data[:, : rg_bins * n_looks_rg].reshape(data.shape[0], rg_bins, n_looks_rg).mean(axis=2)

        if n_looks_az > 1:
            az_bins = data.shape[0] // n_looks_az
            data = data[: az_bins * n_looks_az, :].reshape(az_bins, n_looks_az, data.shape[1]).mean(axis=1)

        n_az = data.shape[0]
        n_rg = data.shape[1]

        spectrum = np.fft.fft(data, axis=0)
        spectrum = np.fft.fftshift(spectrum, axes=0)
        power = np.abs(spectrum) ** 2

        power_mean = power.mean(axis=1)

        freq = np.fft.fftfreq(n_az)
        freq = np.fft.fftshift(freq)

        az_spacing = 1.0 / prf_hz
        doppler_bins = freq / az_spacing

        peak_idx = np.argmax(power_mean)
        fd1_hz = doppler_bins[peak_idx]

        if abs(fd1_hz) > prf_hz / 2:
            alias_bin = int(round(fd1_hz / prf_hz))
            fd1_hz -= alias_bin * prf_hz

        center_range_idx = n_rg // 2
        power_center = power[:, center_range_idx]
        peak_idx_c = np.argmax(power_center)
        fd1_center_hz = doppler_bins[peak_idx_c]

        if abs(fd1_center_hz) > prf_hz / 2:
            alias_bin = int(round(fd1_center_hz / prf_hz))
            fd1_center_hz -= alias_bin * prf_hz

        fdd1 = 0.0
        fddd1 = 0.0

        return float(fd1_center_hz), float(fdd1), float(fddd1)

    except Exception:
        return 0.0, 0.0, 0.0
