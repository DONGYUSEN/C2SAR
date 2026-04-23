# c2sar/sensors/orbit_smooth.py
"""轨道平滑 — Chebyshev 拟合 + 迭代离群点剔除."""

from __future__ import annotations

import numpy as np
from c2sar.core.metadata import OrbitParams, StateVector, SARMetadata


def smooth_orbit(metadata: SARMetadata, degree: int = 6) -> OrbitParams:
    """用 Chebyshev 多项式拟合平滑轨道，剔除离群点。

    流程:
    1. 等间距采样轨道点
    2. Chebyshev 拟合位置/速度
    3. 计算残差，剔除超过 threshold 的点
    4. 重新拟合，输出平滑后的轨道

    Args:
        metadata: 原始轨道数据
        degree: Chebyshev 多项式阶数 (默认 6)

    Returns:
        平滑后的 OrbitParams
    """
    if not metadata.orbit or not metadata.orbit.state_vectors:
        return OrbitParams()

    sv_list = metadata.orbit.state_vectors
    n = len(sv_list)
    if n < degree + 1:
        return metadata.orbit

    t = np.array([s.t for s in sv_list])
    x = np.array([s.x for s in sv_list])
    y = np.array([s.y for s in sv_list])
    z = np.array([s.z for s in sv_list])
    vx = np.array([s.vx for s in sv_list])
    vy = np.array([s.vy for s in sv_list])
    vz = np.array([s.vz for s in sv_list])

    t_min, t_max = t.min(), t.max()
    if t_max == t_min:
        return metadata.orbit
    t_norm = 2.0 * (t - t_min) / (t_max - t_min) - 1.0

    keep_mask = np.ones(n, dtype=bool)
    threshold = 50.0

    for _iteration in range(5):
        t_k = t_norm[keep_mask]
        x_k = x[keep_mask]
        y_k = y[keep_mask]
        z_k = z[keep_mask]

        if len(t_k) < degree + 1:
            break

        cx = np.polynomial.chebfit(t_k, x_k, deg=degree)
        cy = np.polynomial.chebfit(t_k, y_k, deg=degree)
        cz = np.polynomial.chebfit(t_k, z_k, deg=degree)

        x_fit = np.polynomial.chebval(t_norm, cx)
        y_fit = np.polynomial.chebval(t_norm, cy)
        z_fit = np.polynomial.chebval(t_norm, cz)

        residuals = np.sqrt((x - x_fit) ** 2 + (y - y_fit) ** 2 + (z - z_fit) ** 2)
        rms = float(np.sqrt(np.mean(residuals[keep_mask] ** 2)))

        if rms < 1.0:
            break

        outlier_threshold = max(threshold, rms * 3.0)
        new_keep = residuals < outlier_threshold
        if np.sum(new_keep) < degree + 1:
            break
        if np.all(new_keep == keep_mask):
            break
        keep_mask = new_keep

    x_fit = np.polynomial.chebval(t_norm, np.polynomial.chebfit(t_norm[keep_mask], x[keep_mask], deg=degree))
    y_fit = np.polynomial.chebval(t_norm, np.polynomial.chebfit(t_norm[keep_mask], y[keep_mask], deg=degree))
    z_fit = np.polynomial.chebval(t_norm, np.polynomial.chebfit(t_norm[keep_mask], z[keep_mask], deg=degree))

    smoothed = OrbitParams(
        source=metadata.orbit.source,
        reference_frame=metadata.orbit.reference_frame,
        quality_flag=metadata.orbit.quality_flag,
        state_vectors=[
            StateVector(
                t=float(t[i]),
                x=float(x_fit[i]),
                y=float(y_fit[i]),
                z=float(z_fit[i]),
                vx=float(vx[i]) if i < len(vx) else 0.0,
                vy=float(vy[i]) if i < len(vy) else 0.0,
                vz=float(vz[i]) if i < len(vz) else 0.0,
            )
            for i in range(n)
        ],
    )
    return smoothed
