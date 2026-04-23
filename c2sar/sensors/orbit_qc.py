# c2sar/sensors/orbit_qc.py
"""轨道质量检查 — 4 项检查 + 报告."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from c2sar.core.metadata import OrbitQuality, OrbitParams, SARMetadata


@dataclass
class OrbitQCReport:
    quality: OrbitQuality
    max_position_gap_km: float
    velocity_anomaly_ratio: float
    max_acceleration_deviation_m_s2: float
    frame_gap_warnings: list[str]
    overall_pass: bool


def check_orbit_quality(metadata: SARMetadata) -> OrbitQCReport:
    """轨道质量检查（4 项）。

    检查项:
    1. 位置跳变: 相邻轨道点间距 > 阈值 (10 km)
    2. 速度异常: 速度幅度 vs 预期 (~7600 m/s for LEO)
    3. 加速度合理性: 轨道拟合残差
    4. Frame Gap: 连续轨道点时间间隔异常
    """
    if not metadata.orbit or not metadata.orbit.state_vectors:
        return OrbitQCReport(
            quality=OrbitQuality.UNKNOWN,
            max_position_gap_km=999.0,
            velocity_anomaly_ratio=999.0,
            max_acceleration_deviation_m_s2=999.0,
            frame_gap_warnings=["No orbit data available"],
            overall_pass=False,
        )

    sv = metadata.orbit.state_vectors
    n = len(sv)
    max_gap_km = 0.0
    max_vel_anomaly = 0.0
    max_accel_dev = 0.0
    warnings = []

    times = np.array([s.t for s in sv])
    positions = np.array([[s.x, s.y, s.z] for s in sv])
    velocities = np.array([[s.vx, s.vy, s.vz] for s in sv])

    if n > 1:
        dt = np.diff(times)
        dt[dt == 0] = 1e-9
        displacements = np.diff(positions, axis=0)
        dists = np.linalg.norm(displacements, axis=1)
        gaps = dists / 1000.0
        max_gap_km = float(np.max(gaps))
        if max_gap_km > 10.0:
            warnings.append(f"Large position gap: {max_gap_km:.1f} km")

    expected_speed = 7600.0
    if n > 0:
        speeds = np.linalg.norm(velocities, axis=1)
        anomalies = np.abs(speeds - expected_speed) / expected_speed
        max_vel_anomaly = float(np.max(anomalies))
        if max_vel_anomaly > 0.1:
            warnings.append(f"Velocity anomaly: {max_vel_anomaly * 100:.1f}% deviation")

    if n > 2:
        dt_inner = times[2:] - times[:-2]
        dt_inner[dt_inner == 0] = 1e-9
        accelerations = (velocities[2:] - velocities[:-2]) / dt_inner[:, None]
        accel_mag = np.linalg.norm(accelerations, axis=1)
        expected_accel = 0.1
        accel_dev = np.abs(accel_mag - expected_accel)
        max_accel_dev = float(np.max(accel_dev))
        if max_accel_dev > 1.0:
            warnings.append(f"Acceleration deviation: {max_accel_dev:.2f} m/s²")

    if n > 1:
        dt_min = float(np.min(np.abs(np.diff(times))))
        if dt_min < 1.0:
            warnings.append(f"Possible frame gap: dt={dt_min:.4f}s < 1s")

    issues = len(warnings)
    if issues == 0:
        quality = OrbitQuality.GOOD
        overall_pass = True
    elif issues == 1:
        quality = OrbitQuality.DEGRADED
        overall_pass = True
    elif issues == 2:
        quality = OrbitQuality.POOR
        overall_pass = False
    else:
        quality = OrbitQuality.POOR
        overall_pass = False

    return OrbitQCReport(
        quality=quality,
        max_position_gap_km=max_gap_km,
        velocity_anomaly_ratio=max_vel_anomaly,
        max_acceleration_deviation_m_s2=max_accel_dev,
        frame_gap_warnings=warnings,
        overall_pass=overall_pass,
    )
