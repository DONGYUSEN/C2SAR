# c2sar/backend/opencl_backend.py
"""PyOpenCL GPU/CPU 后端."""

from __future__ import annotations

import numpy as np
import pyopencl as cl

from c2sar.backend.protocol import ComputeBackend

__all__ = ["OpenCLBackend", "select_opencl_backend"]


WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F)


ORBIT_KERNEL = r"""
#define WGS84_A 6378137.0
#define WGS84_E2 0.00669437999014

void orbit_pos_vel(
    __global const double *orbit,
    int n, double t,
    double S[3], double V[3]
) {
    if (n < 2) return;
    double t_min = orbit[0];
    double t_max = orbit[(n-1) * 7];
    if (t <= t_min) {
        S[0] = orbit[1]; S[1] = orbit[2]; S[2] = orbit[3];
        V[0] = orbit[4]; V[1] = orbit[5]; V[2] = orbit[6];
        return;
    }
    if (t >= t_max) {
        S[0] = orbit[(n-1)*7+1]; S[1] = orbit[(n-1)*7+2]; S[2] = orbit[(n-1)*7+3];
        V[0] = orbit[(n-1)*7+4]; V[1] = orbit[(n-1)*7+5]; V[2] = orbit[(n-1)*7+6];
        return;
    }
    int i = 1;
    while (i < n && orbit[i*7] < t) i++;
    double t0 = orbit[(i-1)*7], t1 = orbit[i*7];
    double lam = (t - t0) / (t1 - t0 + 1e-12);
    for (int k = 0; k < 3; k++) {
        S[k] = orbit[(i-1)*7+1+k] * (1-lam) + orbit[i*7+1+k] * lam;
        V[k] = orbit[(i-1)*7+4+k] * (1-lam) + orbit[i*7+4+k] * lam;
    }
}

__kernel void geo2rdr(
    __global const double *llh,
    __global const double *orbit,
    const int n_orbit,
    const double wavelength,
    const double prf,
    const double near_range,
    const double range_spacing,
    const double threshold,
    const int max_iter,
    __global double *az_time,
    __global double *range_pix,
    __global double *slant_range
) {
    int gid = get_global_id(0);
    double lat = llh[gid * 3 + 0];
    double lon = llh[gid * 3 + 1];
    double h   = llh[gid * 3 + 2];

    double lat_rad = lat * M_PI / 180.0;
    double lon_rad = lon * M_PI / 180.0;
    double N = WGS84_A / sqrt(1.0 - WGS84_E2 * sin(lat_rad) * sin(lat_rad));
    double X = (N + h) * cos(lat_rad) * cos(lon_rad);
    double Y = (N + h) * cos(lat_rad) * sin(lon_rad);
    double Z = (N * (1.0 - WGS84_E2) + h) * sin(lat_rad);
    double xyz[3] = {X, Y, Z};

    double t0 = orbit[0];
    double t1 = orbit[(n_orbit - 1) * 7];
    double t_init = fmax(t0, fmin(t1, (t0 + t1) * 0.5));
    double t = t_init;

    for (int iter = 0; iter < 50; iter++) {
        double S[3], V[3];
        orbit_pos_vel(orbit, n_orbit, t, S, V);
        double r[3] = {xyz[0] - S[0], xyz[1] - S[1], xyz[2] - S[2]};
        double rnorm = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
        double v_dot_r = V[0]*r[0] + V[1]*r[1] + V[2]*r[2];
        double v_mag = sqrt(V[0]*V[0] + V[1]*V[1] + V[2]*V[2]);
        double t_new = t - v_dot_r / (rnorm * 2.0 * M_PI / wavelength * v_mag + 1e-10);
        if (fabs(t_new - t) < threshold) { t = t_new; break; }
        t = fmax(t0, fmin(t1, t_new));
    }

    double S[3], V[3];
    orbit_pos_vel(orbit, n_orbit, t, S, V);
    double r[3] = {xyz[0] - S[0], xyz[1] - S[1], xyz[2] - S[2]};
    double rnorm = sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);

    az_time[gid] = t - t0;
    range_pix[gid] = (rnorm - near_range) / range_spacing;
    slant_range[gid] = rnorm;
}

__kernel void rdr2geo(
    __global const double *az_time,
    __global const double *slant_range,
    __global const double *orbit,
    const int n_orbit,
    const double near_range,
    const double range_spacing,
    __global double *lat,
    __global double *lon,
    __global double *h
) {
    int gid = get_global_id(0);
    double t0 = orbit[0];
    double t = az_time[gid] + t0;
    double slant = slant_range[gid];

    double S[3], V[3];
    orbit_pos_vel(orbit, n_orbit, t, S, V);

    double r_unit[3];
    double rnorm = sqrt(S[0]*S[0] + S[1]*S[1] + S[2]*S[2]);
    for (int i = 0; i < 3; i++) r_unit[i] = -S[i] / rnorm;

    double P[3];
    for (int i = 0; i < 3; i++) P[i] = S[i] + slant * r_unit[i];

    double X = P[0], Y = P[1], Z = P[2];
    lon[gid] = atan2(Y, X);
    double p = sqrt(X*X + Y*Y);
    double lat_rad = atan2(Z, p * (1.0 - WGS84_E2));
    for (int iter = 0; iter < 5; iter++) {
        double sin_lat = sin(lat_rad);
        double N = WGS84_A / sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat);
        lat_rad = atan2(Z + WGS84_E2 * N * sin_lat, p);
    }
    lat[gid] = lat_rad;
    h[gid] = 0.0;
}
"""


MULTILOOK_KERNEL = r"""
__kernel void multilook(
    __global const float *slc_real,
    __global const float *slc_imag,
    const int rows, const int cols,
    const int nalks, const int nrlks,
    __global float *out_real,
    __global float *out_imag
) {
    int out_r = get_global_id(0);
    int out_c = get_global_id(1);

    int out_cols = cols / nrlks;
    int r_start = out_r * nalks;
    int c_start = out_c * nrlks;

    float sum_real = 0.0f;
    float sum_imag = 0.0f;
    int cnt = 0;
    for (int r = r_start; r < r_start + nalks && r < rows; r++) {
        for (int c = c_start; c < c_start + nrlks && c < cols; c++) {
            sum_real += slc_real[r * cols + c];
            sum_imag += slc_imag[r * cols + c];
            cnt++;
        }
    }
    if (cnt > 0) {
        out_real[out_r * out_cols + out_c] = sum_real / cnt;
        out_imag[out_r * out_cols + out_c] = sum_imag / cnt;
    }
}
"""


COHERENCE_KERNEL = r"""
__kernel void coherence(
    __global const float *master_real,
    __global const float *master_imag,
    __global const float *slave_real,
    __global const float *slave_imag,
    const int rows, const int cols,
    const int win,
    __global float *out
) {
    int r = get_global_id(0);
    int c = get_global_id(1);
    if (r >= rows || c >= cols) return;
    int hw = win / 2;
    float sum_crr = 0.0f;
    float sum_cri = 0.0f;
    float sum_mp = 0.0f;
    float sum_sp = 0.0f;
    for (int wr = -hw; wr <= hw; wr++) {
        for (int wc = -hw; wc <= hw; wc++) {
            int rr = r + wr;
            int cc = c + wc;
            if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                int idx2 = rr * cols + cc;
                float mrr = master_real[idx2];
                float mri = master_imag[idx2];
                float slr = slave_real[idx2];
                float sli = slave_imag[idx2];
                sum_crr += mrr * slr + mri * sli;
                sum_cri += mrr * sli - mri * slr;
                sum_mp += mrr * mrr + mri * mri;
                sum_sp += slr * slr + sli * sli;
            }
        }
    }
    float cmag = sqrt(sum_crr * sum_crr + sum_cri * sum_cri);
    float denom = sqrt(sum_mp * sum_sp);
    float ch = (denom > 1e-10f) ? (cmag / denom) : 0.0f;
    out[r * cols + c] = fmin(1.0f, fmax(0.0f, ch));
}
"""


GOLDSTEIN_KERNEL = r"""
__kernel void goldstein(
    __global const float *ifg_real,
    __global const float *ifg_imag,
    __global const float *coh,
    const int rows, const int cols,
    const float alpha,
    const int win,
    __global float *out_real,
    __global float *out_imag
) {
    int r = get_global_id(0);
    int c = get_global_id(1);

    if (r < win || r >= rows - win || c < win || c >= cols - win) {
        out_real[r * cols + c] = ifg_real[r * cols + c];
        out_imag[r * cols + c] = ifg_imag[r * cols + c];
        return;
    }

    float sum_real = 0.0f, sum_imag = 0.0f;
    int cnt = 0;
    for (int wr = -win; wr <= win; wr++) {
        for (int wc = -win; wc <= win; wc++) {
            float v_r = ifg_real[(r+wr)*cols + (c+wc)];
            float v_i = ifg_imag[(r+wr)*cols + (c+wc)];
            sum_real += v_r;
            sum_imag += v_i;
            cnt++;
        }
    }
    float mean_real = sum_real / cnt;
    float mean_imag = sum_imag / cnt;

    float coh_sum = 0.0f;
    for (int wr = -win; wr <= win; wr++) {
        for (int wc = -win; wc <= win; wc++) {
            coh_sum += coh[(r+wr)*cols + (c+wc)];
        }
    }
    float w = pow(coh_sum / cnt, alpha);

    float mag = sqrt(mean_real*mean_real + mean_imag*mean_imag);
    if (mag > 1e-10f) {
        float scale = w / mag;
        out_real[r*cols + c] = mean_real * scale;
        out_imag[r*cols + c] = mean_imag * scale;
    } else {
        out_real[r*cols + c] = mean_real;
        out_imag[r*cols + c] = mean_imag;
    }
}
"""


_GLOBAL_OPENCL_BACKEND: "OpenCLBackend | None" = None


class OpenCLBackend(ComputeBackend):
    name: str = "opencl"

    def __init__(self):
        ctx = cl.create_some_context(interactive=False)
        self._ctx = ctx
        self._queue = cl.CommandQueue(ctx)
        self._device_name = ctx.devices[0].name
        self._has_coherence_kernel = False
        self._build_kernels()

    def _build_kernels(self) -> None:
        # Build core kernels first (geo2rdr, rdr2geo, multilook, goldstein)
        core_src = ORBIT_KERNEL + "\n" + MULTILOOK_KERNEL + "\n" + GOLDSTEIN_KERNEL
        self._program = cl.Program(self._ctx, core_src).build()
        # Try to build coherence kernel separately (POCL may fail due to LLVM 8.0.0 bug)
        try:
            self._program_coh = cl.Program(self._ctx, COHERENCE_KERNEL).build()
            self._has_coherence_kernel = True
        except Exception:
            self._has_coherence_kernel = False

    @property
    def device_name(self) -> str:
        return self._device_name

    def has_fp64_support(self) -> bool:
        return True

    def is_gpu(self) -> bool:
        return "CPU" not in self._device_name

    def reset(self) -> None:
        pass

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
        n_pts = llh.shape[0]
        n_orbit = orbit.shape[0]
        orbit_7 = np.column_stack(
            [
                np.arange(n_orbit, dtype=np.float64),
                orbit.astype(np.float64),
            ]
        ).flatten()

        mf = cl.mem_flags
        llh_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=llh.astype(np.float64).flatten())
        orbit_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=orbit_7)
        az_buf = cl.Buffer(self._ctx, mf.WRITE_ONLY, n_pts * 8)
        rp_buf = cl.Buffer(self._ctx, mf.WRITE_ONLY, n_pts * 8)
        sr_buf = cl.Buffer(self._ctx, mf.WRITE_ONLY, n_pts * 8)

        self._program.geo2rdr(
            self._queue,
            (n_pts,),
            None,
            llh_buf,
            orbit_buf,
            np.int32(n_orbit),
            np.float64(wavelength),
            np.float64(prf),
            np.float64(near_range),
            np.float64(range_spacing),
            np.float64(threshold),
            np.int32(max_iter),
            az_buf,
            rp_buf,
            sr_buf,
        )
        self._queue.finish()

        az = np.empty(n_pts, dtype=np.float64)
        rp = np.empty(n_pts, dtype=np.float64)
        sr = np.empty(n_pts, dtype=np.float64)
        cl.enqueue_copy(self._queue, az, az_buf)
        cl.enqueue_copy(self._queue, rp, rp_buf)
        cl.enqueue_copy(self._queue, sr, sr_buf)
        return az, rp, sr

    def rdr2geo(
        self,
        azimuth_time: np.ndarray,
        range_pix: np.ndarray,
        orbit: np.ndarray,
        wavelength: float,
        near_range: float,
        range_spacing: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_pts = azimuth_time.shape[0]
        n_orbit = orbit.shape[0]
        orbit_7 = np.column_stack(
            [
                np.arange(n_orbit, dtype=np.float64),
                orbit.astype(np.float64),
            ]
        ).flatten()

        mf = cl.mem_flags
        az_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=azimuth_time.astype(np.float64))
        rp_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=range_pix.astype(np.float64))
        orbit_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=orbit_7)
        lat_buf = cl.Buffer(self._ctx, mf.WRITE_ONLY, n_pts * 8)
        lon_buf = cl.Buffer(self._ctx, mf.WRITE_ONLY, n_pts * 8)
        h_buf = cl.Buffer(self._ctx, mf.WRITE_ONLY, n_pts * 8)

        self._program.rdr2geo(
            self._queue,
            (n_pts,),
            None,
            az_buf,
            rp_buf,
            orbit_buf,
            np.int32(n_orbit),
            np.float64(near_range),
            np.float64(range_spacing),
            lat_buf,
            lon_buf,
            h_buf,
        )
        self._queue.finish()

        lat = np.empty(n_pts, dtype=np.float64)
        lon = np.empty(n_pts, dtype=np.float64)
        h = np.empty(n_pts, dtype=np.float64)
        cl.enqueue_copy(self._queue, lat, lat_buf)
        cl.enqueue_copy(self._queue, lon, lon_buf)
        cl.enqueue_copy(self._queue, h, h_buf)
        return lat * 180.0 / np.pi, lon * 180.0 / np.pi, h

    def multilook(
        self,
        slc: np.ndarray,
        azimuth_looks: int,
        range_looks: int,
    ) -> np.ndarray:
        rows, cols = slc.shape
        out_rows = rows // azimuth_looks
        out_cols = cols // range_looks

        real = slc.real.astype(np.float32).flatten()
        imag = slc.imag.astype(np.float32).flatten()

        mf = cl.mem_flags
        real_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=real)
        imag_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=imag)
        out_real = cl.Buffer(self._ctx, mf.WRITE_ONLY, out_rows * out_cols * 4)
        out_imag = cl.Buffer(self._ctx, mf.WRITE_ONLY, out_rows * out_cols * 4)

        self._program.multilook(
            self._queue,
            (out_rows, out_cols),
            None,
            real_buf,
            imag_buf,
            np.int32(rows),
            np.int32(cols),
            np.int32(azimuth_looks),
            np.int32(range_looks),
            out_real,
            out_imag,
        )
        self._queue.finish()

        out_r = np.empty(out_rows * out_cols, dtype=np.float32)
        out_i = np.empty(out_rows * out_cols, dtype=np.float32)
        cl.enqueue_copy(self._queue, out_r, out_real)
        cl.enqueue_copy(self._queue, out_i, out_imag)
        return (out_r.reshape(out_rows, out_cols) + 1j * out_i.reshape(out_rows, out_cols)).astype(np.complex64)

    def coherence(
        self,
        master_real: np.ndarray,
        master_imag: np.ndarray,
        slave_real: np.ndarray,
        slave_imag: np.ndarray,
        window_size: int = 5,
    ) -> np.ndarray:
        if self._has_coherence_kernel:
            return self._coherence_opencl(master_real, master_imag, slave_real, slave_imag, window_size)
        return self._coherence_numpy(master_real, master_imag, slave_real, slave_imag, window_size)

    def _coherence_opencl(
        self,
        master_real: np.ndarray,
        master_imag: np.ndarray,
        slave_real: np.ndarray,
        slave_imag: np.ndarray,
        window_size: int,
    ) -> np.ndarray:
        rows, cols = master_real.shape
        out = np.empty(rows * cols, dtype=np.float32)

        mf = cl.mem_flags
        mr_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=master_real.astype(np.float32).flatten())
        mi_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=master_imag.astype(np.float32).flatten())
        sr_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=slave_real.astype(np.float32).flatten())
        si_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=slave_imag.astype(np.float32).flatten())
        out_buf = cl.Buffer(self._ctx, mf.WRITE_ONLY, rows * cols * 4)

        self._program_coh.coherence(
            self._queue,
            (rows, cols),
            None,
            mr_buf,
            mi_buf,
            sr_buf,
            si_buf,
            np.int32(rows),
            np.int32(cols),
            np.int32(window_size),
            out_buf,
        )
        self._queue.finish()
        cl.enqueue_copy(self._queue, out, out_buf)
        return out.reshape(rows, cols)

    def _coherence_numpy(
        self,
        master_real: np.ndarray,
        master_imag: np.ndarray,
        slave_real: np.ndarray,
        slave_imag: np.ndarray,
        window_size: int,
    ) -> np.ndarray:
        rows, cols = master_real.shape
        half = window_size // 2
        out = np.zeros((rows, cols), dtype=np.float32)
        for i in range(half, rows - half):
            for j in range(half, cols - half):
                mr_win = master_real[i - half : i + half + 1, j - half : j + half + 1]
                mi_win = master_imag[i - half : i + half + 1, j - half : j + half + 1]
                sr_win = slave_real[i - half : i + half + 1, j - half : j + half + 1]
                si_win = slave_imag[i - half : i + half + 1, j - half : j + half + 1]
                corr_real = np.sum(mr_win * sr_win + mi_win * si_win)
                corr_imag = np.sum(mr_win * si_win - mi_win * sr_win)
                corr_mag = np.sqrt(corr_real**2 + corr_imag**2)
                pow_m = np.sum(mr_win**2 + mi_win**2)
                pow_s = np.sum(sr_win**2 + si_win**2)
                denom = np.sqrt(pow_m * pow_s)
                out[i, j] = np.clip(corr_mag / denom, 0.0, 1.0) if denom > 1e-10 else 0.0
        return out

    def interferogram(self, master: np.ndarray, slave: np.ndarray) -> np.ndarray:
        return (master * np.conj(slave)).astype(np.complex64)

    def goldstein_filter(
        self,
        ifg: np.ndarray,
        coherence: np.ndarray,
        alpha: float = 0.5,
        window_size: int = 3,
    ) -> np.ndarray:
        rows, cols = ifg.shape

        real = ifg.real.astype(np.float32).flatten()
        imag = ifg.imag.astype(np.float32).flatten()
        coh = coherence.astype(np.float32).flatten()

        mf = cl.mem_flags
        real_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=real)
        imag_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=imag)
        coh_buf = cl.Buffer(self._ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=coh)
        out_real = cl.Buffer(self._ctx, mf.WRITE_ONLY, rows * cols * 4)
        out_imag = cl.Buffer(self._ctx, mf.WRITE_ONLY, rows * cols * 4)

        self._program.goldstein(
            self._queue,
            (rows, cols),
            None,
            real_buf,
            imag_buf,
            coh_buf,
            np.int32(rows),
            np.int32(cols),
            np.float32(alpha),
            np.int32(window_size),
            out_real,
            out_imag,
        )
        self._queue.finish()

        out_r = np.empty(rows * cols, dtype=np.float32)
        out_i = np.empty(rows * cols, dtype=np.float32)
        cl.enqueue_copy(self._queue, out_r, out_real)
        cl.enqueue_copy(self._queue, out_i, out_imag)
        return (out_r.reshape(rows, cols) + 1j * out_i.reshape(rows, cols)).astype(np.complex64)


def select_opencl_backend() -> OpenCLBackend:
    global _GLOBAL_OPENCL_BACKEND
    if _GLOBAL_OPENCL_BACKEND is None:
        _GLOBAL_OPENCL_BACKEND = OpenCLBackend()
    return _GLOBAL_OPENCL_BACKEND
