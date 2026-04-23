# c2sar/core/orbit.py
"""轨道插值器 — 从 utils/geosar.py + bin/baseline.py 合并消除重复。"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d


class OrbitInterpolator:
    """轨道 Hermite / Cubic 插值器。"""

    def __init__(self, orbit_data, method="HERMITE"):
        if not isinstance(orbit_data, np.ndarray):
            orbit_data = np.array(orbit_data, dtype=np.float64)
        if orbit_data.shape[1] != 7:
            raise ValueError("orbit_data must be (N, 7) = [time, x, y, z, vx, vy, vz]")
        self.times = orbit_data[:, 0]
        self.positions = orbit_data[:, 1:4]
        self.velocities = orbit_data[:, 4:7]
        self.method = method.upper()
        if not np.all(np.diff(self.times) > 0):
            raise ValueError("orbit times must be strictly increasing")
        if self.method == "CUBIC":
            self.pos_interpolators = [
                interp1d(self.times, self.positions[:, i], kind="cubic")
                for i in range(3)
            ]
            self.vel_interpolators = [
                interp1d(self.times, self.velocities[:, i], kind="cubic")
                for i in range(3)
            ]
        elif self.method == "HERMITE":
            self._precompute_hermite()
        else:
            raise ValueError(f"method must be 'HERMITE' or 'CUBIC', got {method}")

    def _precompute_hermite(self):
        self.n = len(self.times)
        self.h = np.diff(self.times)
        self.alpha = np.zeros(self.n)
        self.beta = np.zeros(self.n)
        self.c = np.zeros((self.n, 3))
        self.d = np.zeros((self.n, 3))
        for i in range(3):
            y = self.positions[:, i]
            yp = self.velocities[:, i]
            if self.n > 2:
                self.alpha[1:-1] = (
                    3 * (y[2:] - y[1:-1]) / self.h[1:]
                    - 3 * (y[1:-1] - y[:-2]) / self.h[:-1]
                )
            if self.n > 1:
                self.alpha[0] = 3 * (y[1] - y[0]) / self.h[0] - yp[0]
                self.alpha[-1] = yp[-1] - 3 * (y[-1] - y[-2]) / self.h[-1]
            else:
                self.alpha[0] = yp[0]
            if self.n > 1:
                self.beta[0] = 2 * self.h[0]
                for j in range(1, self.n - 1):
                    if self.beta[j - 1] != 0:
                        self.beta[j] = (
                            2 * (self.h[j - 1] + self.h[j])
                            - self.h[j - 1] ** 2 / self.beta[j - 1]
                        )
                        self.alpha[j] = (
                            self.alpha[j]
                            - self.h[j - 1] * self.alpha[j - 1] / self.beta[j - 1]
                        )
                    else:
                        self.beta[j] = 1.0
                        self.alpha[j] = 0.0
                self.c[-1, i] = (
                    self.alpha[-1] / self.beta[-1] if self.beta[-1] != 0 else 0.0
                )
                for j in range(self.n - 2, -1, -1):
                    if self.beta[j] != 0:
                        self.c[j, i] = (
                            self.alpha[j] - self.h[j] * self.c[j + 1, i]
                        ) / self.beta[j]
                    else:
                        self.c[j, i] = 0.0
                for j in range(self.n - 1):
                    self.d[j, i] = (
                        (self.c[j + 1, i] - self.c[j, i]) / (3 * self.h[j])
                        if self.h[j] != 0
                        else 0.0
                    )

    def position(self, t):
        t = np.asarray(t, dtype=np.float64)
        if t.ndim == 0:
            t = t.reshape(1)
        if self.method == "CUBIC":
            out = np.empty((t.size, 3), dtype=np.float64)
            out[:, 0] = self.pos_interpolators[0](t)
            out[:, 1] = self.pos_interpolators[1](t)
            out[:, 2] = self.pos_interpolators[2](t)
            return out
        idx = np.clip(
            np.searchsorted(self.times, t, side="right") - 1, 0, len(self.h) - 1
        )
        dt = t - self.times[idx]
        out = (
            self.positions[idx]
            + self.velocities[idx] * dt[:, None]
            + self.c[idx] * (dt[:, None] ** 2)
            + self.d[idx] * (dt[:, None] ** 3)
        )
        bad = np.isnan(out).any(axis=1) | np.isinf(out).any(axis=1)
        if np.any(bad):
            out[bad] = self.positions[idx[bad]]
        return out

    def velocity(self, t):
        t = np.asarray(t, dtype=np.float64)
        if t.ndim == 0:
            t = t.reshape(1)
        if self.method == "CUBIC":
            out = np.empty((t.size, 3), dtype=np.float64)
            out[:, 0] = self.vel_interpolators[0](t)
            out[:, 1] = self.vel_interpolators[1](t)
            out[:, 2] = self.vel_interpolators[2](t)
            return out
        idx = np.clip(
            np.searchsorted(self.times, t, side="right") - 1, 0, len(self.h) - 1
        )
        dt = t - self.times[idx]
        out = (
            self.velocities[idx]
            + 2.0 * self.c[idx] * dt[:, None]
            + 3.0 * self.d[idx] * (dt[:, None] ** 2)
        )
        bad = np.isnan(out).any(axis=1) | np.isinf(out).any(axis=1)
        if np.any(bad):
            out[bad] = self.velocities[idx[bad]]
        return out

    def acceleration(self, t):
        if self.method != "HERMITE":
            raise NotImplementedError(
                "acceleration() is only available with HERMITE mode"
            )
        t = np.asarray(t, dtype=np.float64)
        if t.ndim == 0:
            t = t.reshape(1)
        idx = np.clip(
            np.searchsorted(self.times, t, side="right") - 1, 0, len(self.h) - 1
        )
        dt = t - self.times[idx]
        out = 2.0 * self.c[idx] + 6.0 * self.d[idx] * dt[:, None]
        bad = np.isnan(out).any(axis=1) | np.isinf(out).any(axis=1)
        if np.any(bad):
            out[bad] = 0.0
        return out


class OrbitSimulator:
    """支持真实轨道（OrbitInterpolator）或默认线性轨道的模拟器。"""

    def __init__(self, yaml_cfg):
        self.tmin = yaml_cfg.get("tmin", 0)
        self.tmax = yaml_cfg.get("tmax", 1000)
        if "orbit_data" in yaml_cfg:
            orbit_data = np.array(yaml_cfg["orbit_data"], dtype=np.float64)
            method = yaml_cfg.get("orbit_interpolation", "HERMITE")
            self.interpolator = OrbitInterpolator(orbit_data, method)
        else:
            self.interpolator = None

    def position(self, t):
        if self.interpolator:
            return self.interpolator.position(t)
        t = np.atleast_1d(t)
        return np.stack([t * 10, t * 0 + 7_000_000, t * 0 + 500_000], axis=-1)

    def velocity(self, t):
        if self.interpolator:
            return self.interpolator.velocity(t)
        t = np.atleast_1d(t)
        return np.stack([t * 0 + 10, t * 0, t * 0], axis=-1)
