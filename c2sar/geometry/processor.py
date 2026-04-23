# c2sar/geometry/processor.py
"""GeometryProcessor — DEM/SAR coordinate conversion using ComputeBackend."""

from __future__ import annotations

import h5py
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

from c2sar.backend.protocol import ComputeBackend

GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False


def _parse_time_iso8601(s):
    import datetime

    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    ss = str(s).strip()
    if not ss:
        return None
    try:
        return float(ss)
    except Exception:
        pass
    if ss.endswith("Z"):
        ss = ss[:-1] + "+00:00"
    dt = datetime.datetime.fromisoformat(ss)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    else:
        dt = dt.astimezone(datetime.timezone.utc)
    return dt.timestamp()


def _read_dem_gt(dem_path, bbox=None):
    if not GDAL_AVAILABLE:
        raise RuntimeError("GDAL required")
    ds = gdal.Open(str(dem_path))
    if ds is None:
        raise RuntimeError(f"Cannot open DEM: {dem_path}")
    gt_full = ds.GetGeoTransform()
    rows_full, cols_full = ds.RasterYSize, ds.RasterXSize

    if bbox:
        min_lon, min_lat, max_lon, max_lat = bbox
        lats_1d = np.arange(rows_full, dtype=np.float64) * gt_full[5] + gt_full[3] + 0.5 * gt_full[5]
        lons_1d = np.arange(cols_full, dtype=np.float64) * gt_full[1] + gt_full[0] + 0.5 * gt_full[1]
        if lons_1d[0] <= lons_1d[-1]:
            c0 = int(np.searchsorted(lons_1d, min_lon, side="left"))
            c1 = int(np.searchsorted(lons_1d, max_lon, side="right"))
        else:
            lons_rev = lons_1d[::-1]
            c0r = int(np.searchsorted(lons_rev, max_lon, side="left"))
            c1r = int(np.searchsorted(lons_rev, min_lon, side="right"))
            c0 = cols_full - c1r
            c1 = cols_full - c0r
        if lats_1d[0] <= lats_1d[-1]:
            r0 = int(np.searchsorted(lats_1d, min_lat, side="left"))
            r1 = int(np.searchsorted(lats_1d, max_lat, side="right"))
        else:
            lats_rev = lats_1d[::-1]
            r0r = int(np.searchsorted(lats_rev, max_lat, side="left"))
            r1r = int(np.searchsorted(lats_rev, min_lat, side="right"))
            r0 = rows_full - r1r
            r1 = rows_full - r0r
        r0 = max(0, min(rows_full, r0))
        r1 = max(0, min(rows_full, r1))
        c0 = max(0, min(cols_full, c0))
        c1 = max(0, min(cols_full, c1))
        if (r1 > r0) and (c1 > c0):
            dem_h = ds.GetRasterBand(1).ReadAsArray(c0, r0, c1 - c0, r1 - r0).astype(np.float32)
            gt = (
                gt_full[0] + c0 * gt_full[1] + r0 * gt_full[2],
                gt_full[1],
                gt_full[2],
                gt_full[3] + c0 * gt_full[4] + r0 * gt_full[5],
                gt_full[4],
                gt_full[5],
            )
            rows, cols = dem_h.shape
        else:
            dem_h = np.zeros((1, 1), dtype=np.float32)
            gt = tuple(gt_full)
            rows, cols = 1, 1
    else:
        dem_h = ds.ReadAsArray().astype(np.float32)
        gt = tuple(gt_full)
        rows, cols = rows_full, cols_full
    ds = None
    return dem_h, tuple(gt), (int(rows), int(cols))


class GeometryProcessor:
    """DEM/SAR geometry processor using ComputeBackend (OpenCL or NumPy)."""

    def __init__(self, backend: Optional[ComputeBackend] = None):
        self.backend = backend
        self._orbit: Optional[np.ndarray] = None
        self._wavelength: float = 0.056
        self._prf: float = 1500.0
        self._near_range: float = 800000.0
        self._range_spacing: float = 6.25
        self._t0: float = 0.0
        self._orbit_tmin: float = 0.0
        self._orbit_tmax: float = 1000.0

    def load_yaml(self, yaml_path: str | Path) -> None:
        """Parse radar parameters and orbit from YAML (same format as geosar.py)."""
        import yaml

        with open(yaml_path) as f:
            ycfg = yaml.safe_load(f)

        meta = ycfg.get("metadata", {}) or {}
        t0_str = meta.get("first_line_sensing_time", None)
        t0_epoch = _parse_time_iso8601(t0_str) if t0_str else None

        orbit_points = None
        if isinstance(ycfg.get("orbit_data", None), dict) and ("orbit_points" in ycfg["orbit_data"]):
            orbit_points = ycfg["orbit_data"].get("orbit_points")
        elif isinstance(ycfg.get("orbit", None), list):
            orbit_points = ycfg.get("orbit")
        elif isinstance(ycfg.get("orbit_points", None), list):
            orbit_points = ycfg.get("orbit_points")
        elif isinstance(ycfg.get("orbit_data", None), (list, tuple)):
            arr = np.asarray(ycfg.get("orbit_data"), dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == 7:
                orbit_points = arr

        orbit_rows = []
        for p in orbit_points:
            try:
                tt = p.get("time")
                t = _parse_time_iso8601(tt)
                pos = p.get("position", {})
                vel = p.get("velocity", {})
                orbit_rows.append(
                    [t, pos.get("x"), pos.get("y"), pos.get("z"), vel.get("vx"), vel.get("vy"), vel.get("vz")]
                )
            except Exception:
                continue
        orbit_arr = np.asarray(orbit_rows, dtype=np.float64)
        order = np.argsort(orbit_arr[:, 0])
        orbit_arr = orbit_arr[order]

        self._orbit = orbit_arr
        self._orbit_tmin = float(orbit_arr[0, 0])
        self._orbit_tmax = float(orbit_arr[-1, 0])
        self._t0 = float(t0_epoch if t0_epoch is not None else self._orbit_tmin)

        radar_params = ycfg.get("radar_parameters", {})
        self._prf = float(radar_params.get("prf", ycfg.get("prf", 1500.0)))
        self._near_range = float(radar_params.get("near_range", ycfg.get("near_range", 800000.0)))
        rs = radar_params.get("range_spacing", ycfg.get("range_spacing", 6.25))
        self._range_spacing = float(radar_params.get("range_pixel_spacing", rs))
        self._wavelength = float(radar_params.get("wavelength", ycfg.get("wavelength", 0.056)))

    def _build_orbit_7(self) -> np.ndarray:
        """Build Nx7 orbit [t, x, y, z, vx, vy, vz] for OpenCL kernel."""
        if self._orbit is None:
            raise RuntimeError("Call load_yaml() first")
        n = len(self._orbit)
        t_arr = np.arange(n, dtype=np.float64)
        orbit_7 = np.empty((n, 7), dtype=np.float64)
        orbit_7[:, 0] = t_arr
        orbit_7[:, 1:4] = self._orbit[:, 1:4]
        orbit_7[:, 4:7] = self._orbit[:, 4:7]
        return orbit_7

    def _llh_to_xyz(self, lat: np.ndarray, lon: np.ndarray, h: np.ndarray) -> np.ndarray:
        a = 6378137.0
        f = 1 / 298.257223563
        e2 = f * (2 - f)
        lat_r = np.deg2rad(lat)
        lon_r = np.deg2rad(lon)
        N = a / np.sqrt(1 - e2 * np.sin(lat_r) ** 2)
        X = (N + h) * np.cos(lat_r) * np.cos(lon_r)
        Y = (N + h) * np.cos(lat_r) * np.sin(lon_r)
        Z = (N * (1 - e2) + h) * np.sin(lat_r)
        return np.stack([X, Y, Z], axis=-1)

    def _expand_geo_map(
        self,
        data: np.ndarray,
        ds_shape: tuple[int, int],
        old_rows: int,
        old_cols: int,
        ds: int,
    ) -> np.ndarray:
        from scipy.ndimage import zoom

        data_2d = data.reshape(ds_shape)
        zoom_fy = old_rows / ds_shape[0]
        zoom_fx = old_cols / ds_shape[1]
        expanded = zoom(data_2d, (zoom_fy, zoom_fx), order=1)
        return expanded.flatten()

    def geo2rdr(self, llh: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert LLH (N,3) [deg,deg,m] → SAR (az_time, range_pix, slant_range)."""
        lat, lon, h = llh[:, 0], llh[:, 1], llh[:, 2]
        xyz = self._llh_to_xyz(lat, lon, h)
        orbit_7 = self._build_orbit_7()
        if self.backend is not None:
            az, rp, sr = self.backend.geo2rdr(
                llh.astype(np.float64),
                orbit_7,
                self._wavelength,
                self._prf,
                self._near_range,
                self._range_spacing,
            )
        else:
            az, rp, sr = self._geo2rdr_numpy(llh, orbit_7)
        return az, rp, sr

    def rdr2geo(self, az_time: np.ndarray, range_pix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert SAR (az_time, range_pix) → LLH (lat, lon, h)."""
        orbit_7 = self._build_orbit_7()
        if self.backend is not None:
            lat, lon, h = self.backend.rdr2geo(
                az_time.astype(np.float64),
                range_pix.astype(np.float64),
                orbit_7,
                self._wavelength,
                self._near_range,
                self._range_spacing,
            )
        else:
            lat, lon, h = self._rdr2geo_numpy(az_time, range_pix, orbit_7)
        return lat, lon, h

    def _geo2rdr_numpy(self, llh, orbit_7):
        lat, lon, h = llh[:, 0], llh[:, 1], llh[:, 2]
        xyz = self._llh_to_xyz(lat, lon, h)
        n_pts = len(llh)
        az = np.zeros(n_pts, dtype=np.float64)
        rp = np.zeros(n_pts, dtype=np.float64)
        sr = np.zeros(n_pts, dtype=np.float64)
        n_orbit = len(orbit_7)
        t_min, t_max = orbit_7[0, 0], orbit_7[-1, 0]
        t_init = (t_min + t_max) * 0.5
        for idx in range(n_pts):
            xyz_pt = xyz[idx]
            t = t_init
            for _ in range(50):
                i = 1
                while i < n_orbit and orbit_7[i, 0] < t:
                    i += 1
                i = max(1, min(i, n_orbit - 1))
                t0, t1 = orbit_7[i - 1, 0], orbit_7[i, 0]
                lam = (t - t0) / (t1 - t0 + 1e-12)
                S = orbit_7[i - 1, 1:4] * (1 - lam) + orbit_7[i, 1:4] * lam
                V = orbit_7[i - 1, 4:7] * (1 - lam) + orbit_7[i, 4:7] * lam
                r_vec = xyz_pt - S
                rnorm = np.linalg.norm(r_vec)
                v_dot_r = np.dot(V, r_vec)
                v_mag = np.linalg.norm(V)
                t_new = t - v_dot_r / (rnorm * 2.0 * np.pi / self._wavelength * v_mag + 1e-10)
                if abs(t_new - t) < 1e-8:
                    t = t_new
                    break
                t = max(t_min, min(t_max, t_new))
            S = orbit_7[max(1, min(int((t - t_min)), n_orbit - 1)), 1:4]
            for i in range(1, n_orbit):
                if orbit_7[i, 0] >= t:
                    t0, t1 = orbit_7[i - 1, 0], orbit_7[i, 0]
                    lam = (t - t0) / (t1 - t0 + 1e-12)
                    S = orbit_7[i - 1, 1:4] * (1 - lam) + orbit_7[i, 1:4] * lam
                    V = orbit_7[i - 1, 4:7] * (1 - lam) + orbit_7[i, 4:7] * lam
                    break
            r_vec = xyz_pt - S
            rnorm = np.linalg.norm(r_vec)
            az[idx] = t - t_min
            rp[idx] = (rnorm - self._near_range) / self._range_spacing
            sr[idx] = rnorm
        return az, rp, sr

    def _rdr2geo_numpy(self, az_time, range_pix, orbit_7):
        n = len(az_time)
        lat = np.zeros(n, dtype=np.float64)
        lon = np.zeros(n, dtype=np.float64)
        h = np.zeros(n, dtype=np.float64)
        for idx in range(n):
            t = az_time[idx] + orbit_7[0, 0]
            slant = range_pix[idx] * self._range_spacing + self._near_range
            n_orbit = len(orbit_7)
            i = 1
            while i < n_orbit and orbit_7[i, 0] < t:
                i += 1
            i = max(1, min(i, n_orbit - 1))
            t0, t1 = orbit_7[i - 1, 0], orbit_7[i, 0]
            lam = (t - t0) / (t1 - t0 + 1e-12)
            S = orbit_7[i - 1, 1:4] * (1 - lam) + orbit_7[i, 1:4] * lam
            rnorm = np.linalg.norm(S)
            r_unit = -S / rnorm
            P = S + slant * r_unit
            X, Y, Z = P[0], P[1], P[2]
            lon[idx] = np.arctan2(Y, X)
            p = np.sqrt(X * X + Y * Y)
            lat_rad = np.arctan2(Z, p * (1 - 0.00669437999014))
            for _ in range(5):
                N = 6378137.0 / np.sqrt(1 - 0.00669437999014 * np.sin(lat_rad) ** 2)
                lat_rad = np.arctan2(Z + 0.00669437999014 * N * np.sin(lat_rad) / np.cos(lat_rad), p)
            lat[idx] = lat_rad * 180.0 / np.pi
            h[idx] = 0.0
        return lat, lon, h

    def process(
        self,
        dem_path: str | Path,
        master_yaml: str | Path,
        output_h5: str | Path,
        real_sar_path: Optional[str | Path] = None,
        bbox: Optional[list[float]] = None,
        geo2rdr_ds: int = 1,
    ) -> None:
        """Run DEM→SAR geometry and save to HDF5 (compatible with geosar.py output).

        Args:
            geo2rdr_ds: Downsampling factor for geo2rdr. 1=full resolution.
                       Use >1 for large images to reduce computation time.
                       The mapping is interpolated to full DEM resolution.
        """
        import yaml

        dem_h, dem_gt, dem_shape = _read_dem_gt(dem_path, bbox)
        self.load_yaml(master_yaml)

        rows, cols = dem_shape
        lat_1d = dem_gt[3] + dem_gt[5] * (np.arange(rows, dtype=np.float64) + 0.5)
        lon_1d = dem_gt[0] + dem_gt[1] * (np.arange(cols, dtype=np.float64) + 0.5)

        if geo2rdr_ds > 1:
            lat_1d = lat_1d[::geo2rdr_ds]
            lon_1d = lon_1d[::geo2rdr_ds]
            dem_h = dem_h[::geo2rdr_ds, ::geo2rdr_ds]
            new_rows, new_cols = dem_h.shape
            dem_gt = (
                dem_gt[0],
                dem_gt[1] * geo2rdr_ds,
                dem_gt[2],
                dem_gt[3],
                dem_gt[4],
                dem_gt[5] * geo2rdr_ds,
            )
            rows, cols, dem_shape = new_rows, new_cols, (new_rows, new_cols)

        cc, rr = np.meshgrid(lon_1d, lat_1d, indexing="xy")
        lat_grid = cc.astype(np.float32)
        lon_grid = rr.astype(np.float32)
        dem_hflat = dem_h.flatten()

        lat_flat = lat_grid.flatten()
        lon_flat = lon_grid.flatten()
        llh = np.stack([lat_flat, lon_flat, dem_hflat], axis=-1)

        BLOCK = 500_000
        n_pts = len(llh)
        range_pix = np.zeros(n_pts, dtype=np.float32)
        azimuth_pix = np.zeros(n_pts, dtype=np.float32)
        slant_range = np.zeros(n_pts, dtype=np.float32)
        azimuth_time = np.zeros(n_pts, dtype=np.float64)

        for start in range(0, n_pts, BLOCK):
            end = min(start + BLOCK, n_pts)
            az, rp, sr = self.geo2rdr(llh[start:end])
            azimuth_time[start:end] = az
            range_pix[start:end] = rp
            slant_range[start:end] = sr

        # Convert azimuth_time (seconds since orbit start) to azimuth_pixel.
        # azimuth_pixel = (t - t0) * prf, where t0 is the SAR acquisition start time.
        # azimuth_time from geo2rdr is t - orbit_tmin (seconds), and t0 >= orbit_tmin.
        # The SAR azimuth dimension: azimuth_time * prf gives pixel offset from first line.
        azimuth_pix = (azimuth_time + self._orbit_tmin - self._t0) * self._prf

        if geo2rdr_ds > 1:
            old_rows, old_cols = dem_shape[0] * geo2rdr_ds, dem_shape[1] * geo2rdr_ds
            range_pix = self._expand_geo_map(range_pix, dem_shape, old_rows, old_cols, geo2rdr_ds)
            azimuth_pix = self._expand_geo_map(azimuth_pix, dem_shape, old_rows, old_cols, geo2rdr_ds)
            slant_range = self._expand_geo_map(slant_range, dem_shape, old_rows, old_cols, geo2rdr_ds)
            azimuth_time = self._expand_geo_map(azimuth_time, dem_shape, old_rows, old_cols, geo2rdr_ds)
            dem_h_downsampled = dem_h
            dem_h = self._expand_geo_map(
                dem_h_downsampled.flatten(), dem_shape, old_rows, old_cols, geo2rdr_ds
            ).reshape(old_rows, old_cols)
            dem_hflat = dem_h.flatten()
            rows, cols, dem_shape = old_rows, old_cols, (old_rows, old_cols)
            n_pts = old_rows * old_cols

        t_mid = (self._orbit_tmin + self._orbit_tmax) * 0.5
        n_orbit = len(self._orbit)
        i_mid = max(1, min(int(t_mid - self._orbit_tmin), n_orbit - 1))
        S_mid = self._orbit[i_mid, 1:4]
        sat_height = np.linalg.norm(S_mid)

        r_r = np.rint(range_pix).astype(np.int32)
        a_r = np.rint(azimuth_pix).astype(np.int32)
        az_size = int(self._prf * (self._orbit_tmax - self._orbit_tmin))
        rg_size = int((np.max(slant_range) - self._near_range) / self._range_spacing) + 1
        shadow = np.zeros(n_pts, dtype=np.bool_)
        layover = np.zeros(n_pts, dtype=np.bool_)

        for start in range(0, n_pts, BLOCK):
            end = min(start + BLOCK, n_pts)
            sr_block = slant_range[start:end]
            h_block = dem_hflat[start:end] if geo2rdr_ds == 1 else dem_h.flatten()[start:end]
            theta = np.arcsin(np.clip((sat_height - h_block) / (sr_block + 1e-10), -1, 1))
            shadow[start:end] = theta < 0
        r_r_clipped = np.clip(r_r, 0, rg_size - 1)
        a_r_clipped = np.clip(a_r, 0, az_size - 1)
        dR = np.diff(slant_range.reshape(rows, cols), axis=1)
        layover_r = dR < -1e-6
        for start in range(0, n_pts, BLOCK):
            end = min(start + BLOCK, n_pts)
            rr_c = (r_r[start:end] / (rg_size - 1) * (cols - 1)).astype(np.intp)
            aa_c = (a_r[start:end] / (az_size - 1) * (rows - 1)).astype(np.intp)
            rr_c = np.clip(rr_c, 0, cols - 2)
            aa_c = np.clip(aa_c, 0, rows - 2)
            layover[start:end] = layover_r[aa_c, rr_c]

        range_offset = 0.0
        azimuth_offset = 0.0
        if real_sar_path is not None:
            try:
                from osgeo import gdal

                ds = gdal.Open(str(real_sar_path))
                if ds:
                    n_bands = ds.RasterCount
                    band1_type = ds.GetRasterBand(1).DataType
                    if n_bands == 1 and band1_type == gdal.GDT_CInt16:
                        real_data = ds.GetRasterBand(1).ReadAsArray()
                    else:
                        r = ds.GetRasterBand(1).ReadAsArray().astype(np.int16)
                        i = ds.GetRasterBand(2).ReadAsArray().astype(np.int16) if n_bands >= 2 else np.zeros_like(r)
                        real_data = r + 1j * i
                    real_amp = np.abs(real_data).astype(np.float32)
                    sim_amp = np.abs(slant_range).astype(np.float32)
                    sim_amp = sim_amp.reshape(rows, cols)
                    target_rows, target_cols = sim_amp.shape
                    from scipy.ndimage import zoom

                    zoom_fy = target_rows / real_amp.shape[0]
                    zoom_fx = target_cols / real_amp.shape[1]
                    real_amp_ds = zoom(real_amp, (zoom_fy, zoom_fx), order=1)
                    f1 = np.fft.fft2(sim_amp)
                    f2 = np.fft.fft2(real_amp_ds)
                    corr = np.fft.ifft2(f1 * np.conj(f2))
                    corr = np.abs(corr)
                    max_idx = np.unravel_index(np.argmax(corr), corr.shape)
                    range_offset = float(max_idx[1] - sim_amp.shape[1] // 2) / (zoom_fx or 1)
                    azimuth_offset = float(max_idx[0] - sim_amp.shape[0] // 2) / (zoom_fy or 1)
            except Exception:
                pass

        updated_near_range = self._near_range + range_offset * self._range_spacing
        updated_t0 = self._t0 + azimuth_offset / self._prf

        if abs(range_offset) > 0.01 or abs(azimuth_offset) > 0.01:
            self._near_range = updated_near_range
            azimuth_time = np.zeros(n_pts, dtype=np.float64)
            for start in range(0, n_pts, BLOCK):
                end = min(start + BLOCK, n_pts)
                az, rp, sr = self.geo2rdr(llh[start:end])
                azimuth_time[start:end] = az
                range_pix[start:end] = rp
                slant_range[start:end] = sr

        sar_az_size = max(az_size, int(np.max(a_r[a_r >= 0])) + 1) if np.any(a_r >= 0) else az_size
        sar_range_size = max(rg_size, int(np.max(r_r[r_r >= 0])) + 1) if np.any(r_r >= 0) else rg_size

        with h5py.File(output_h5, "w") as f:
            f.create_dataset("range_pixel", data=range_pix)
            f.create_dataset("azimuth_pixel", data=azimuth_pix)
            f.create_dataset("slant_range", data=slant_range)
            f.create_dataset("azimuth_time", data=azimuth_time)
            f.create_dataset("shadow", data=shadow)
            f.create_dataset("layover", data=layover)
            f.create_dataset("dem_h", data=dem_h.astype(np.float32) if geo2rdr_ds == 1 else dem_h)
            f.create_dataset("dem_geotransform", data=np.array(dem_gt, dtype=np.float64))
            f.create_dataset("dem_shape", data=np.array(dem_shape, dtype=np.int32))
            f.create_dataset("sar_az_size", data=sar_az_size)
            f.create_dataset("sar_range_size", data=sar_range_size)
            f.create_dataset("original_near_range", data=self._near_range)
            f.create_dataset("updated_near_range", data=updated_near_range)
            f.create_dataset("original_t0", data=self._t0)
            f.create_dataset("updated_t0", data=updated_t0)
            f.create_dataset("range_offset", data=range_offset)
            f.create_dataset("azimuth_offset", data=azimuth_offset)
            f.create_dataset("geo2rdr_downsampling", data=geo2rdr_ds)
