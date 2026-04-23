# c2sar/sensors/doppler_qc.py
"""多普勒质检 — DC/PRF 一致性检查 + 混叠检测."""

from __future__ import annotations

from dataclasses import dataclass
from c2sar.core.metadata import DopplerSource, DopplerParams, SARMetadata


@dataclass
class DopplerQCReport:
    dc_prf_ratio: float
    is_aliased: bool
    is_zero_assumed: bool
    prf_too_low: bool
    warnings: list[str]
    overall_pass: bool


def check_doppler_quality(metadata: SARMetadata) -> DopplerQCReport:
    """DC / PRF 一致性检查。

    检查项:
    1. |DC / PRF| < 0.5（Nyquist 要求）
    2. DC 是否为零假设（硬编码）
    3. PRF 是否过低（会导致混叠）
    4. 多普勒中心是否在预期范围内
    """
    warnings = []
    overall_pass = True

    if not metadata.doppler or not metadata.radar:
        return DopplerQCReport(
            dc_prf_ratio=999.0,
            is_aliased=False,
            is_zero_assumed=True,
            prf_too_low=True,
            warnings=["Missing doppler or radar metadata"],
            overall_pass=False,
        )

    prf = metadata.radar.prf_hz
    poly = metadata.doppler.centroid_poly_hz
    dc0 = poly[0] if poly else 0.0

    is_zero_assumed = metadata.doppler.source in (DopplerSource.ZERO_ASSUMED, DopplerSource.HARDCODED)

    if prf <= 0:
        dc_prf_ratio = 999.0
        warnings.append("PRF is zero or negative")
        prf_too_low = True
        overall_pass = False
    else:
        dc_prf_ratio = abs(dc0) / prf
        prf_too_low = prf < 500.0
        if prf_too_low:
            warnings.append(f"PRF too low: {prf:.1f} Hz (< 500 Hz)")

    is_aliased = dc_prf_ratio > 0.5
    if is_aliased:
        warnings.append(f"DC/PRF ratio {dc_prf_ratio:.3f} > 0.5 — possible aliasing")
        overall_pass = False

    if is_zero_assumed:
        warnings.append("Doppler centroid is zero-assumed (hardcoded 0)")
        overall_pass = False

    if dc_prf_ratio > 0.45 and dc_prf_ratio <= 0.5:
        warnings.append(f"DC/PRF ratio {dc_prf_ratio:.3f} near aliasing threshold")

    return DopplerQCReport(
        dc_prf_ratio=dc_prf_ratio,
        is_aliased=is_aliased,
        is_zero_assumed=is_zero_assumed,
        prf_too_low=prf_too_low,
        warnings=warnings,
        overall_pass=overall_pass,
    )
