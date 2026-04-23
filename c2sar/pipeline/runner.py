# c2sar/pipeline/runner.py
"""Pipeline 运行器 — 8 步 InSAR 处理流程."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import yaml

from c2sar.backend import ComputeBackend, select_backend
from c2sar.pipeline.config import (
    BaselineConfig,
    DemConfig,
    GeocodeConfig,
    GeometryConfig,
    InterferometryConfig,
    IOConfig,
    MultilookConfig,
    ProcessingConfig,
    RegistrationConfig,
    UnwrapConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

StepFunc = Callable[["Pipeline", "ProcessingContext"], None]


GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False


class ProcessingContext:
    """Pipeline 执行上下文 — 在步骤间共享状态."""

    def __init__(self, config: ProcessingConfig, backend: Optional[ComputeBackend] = None):
        self.config = config
        self.backend = backend or select_backend()
        self.stage_files: dict[str, dict] = {}

    def file(self, stage: str, key: str) -> Path:
        return self.stage_files.setdefault(stage, {})[key]

    def set_file(self, stage: str, key: str, path: Path) -> None:
        self.stage_files.setdefault(stage, {})[key] = path


def _run(cmd: list, cwd: Optional[Path] = None, env: Optional[dict] = None) -> None:
    full_env = dict(os.environ)
    if env:
        full_env.update(env)
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=full_env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(str(c) for c in cmd)}\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )


def _read_complex_tif(path: str) -> np.ndarray:
    """Read complex data from GDAL-supported file (VRT/TIFF).
    Handles CInt16 (single complex-interleaved band) and
    2-band Int16 (separate real/imaginary) formats.
    """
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


class Pipeline:
    """InSAR 处理流水线."""

    steps: list[tuple[str, StepFunc]] = []

    def __init__(self, config: ProcessingConfig):
        self.config = config

    def run(self) -> None:
        ctx = ProcessingContext(self.config)
        dirs = self.config.stage_dirs
        for p in dirs.values():
            p.mkdir(parents=True, exist_ok=True)
        for name, func in self.steps:
            print(f"\n[{name}]")
            func(self, ctx)

    @classmethod
    def register(cls, name: str) -> Callable[[StepFunc], StepFunc]:
        def decorator(fn: StepFunc) -> StepFunc:
            cls.steps.append((name, fn))
            return fn

        return decorator


# ------------------------------------------------------------------
# 步骤 1: 多视 — OpenCL-accelerated
# ------------------------------------------------------------------
@Pipeline.register("1/8 multilook")
def step_multilook(pipeline: Pipeline, ctx: ProcessingContext) -> None:
    cfg = pipeline.config
    dirs = cfg.stage_dirs
    io = cfg.io
    ml_cfg = cfg.multilook

    dirs["input"].mkdir(parents=True, exist_ok=True)
    _safe_symlink(io.master_yaml, dirs["input"] / "master_src.yaml")
    _safe_symlink(io.slave_yaml, dirs["input"] / "slave_src.yaml")

    master_src_vrt = _ensure_vrt(Path(io.master_image))
    slave_src_vrt = _ensure_vrt(Path(io.slave_image))

    nalks, nrlks = ml_cfg.azimuth_looks, ml_cfg.range_looks

    if nalks == 1 and nrlks == 1:
        master_ml_path = master_src_vrt
        slave_ml_path = slave_src_vrt
        _safe_copy(io.master_yaml, dirs["multilook"] / "master_ml.yaml")
        _safe_copy(io.slave_yaml, dirs["multilook"] / "slave_ml.yaml")
        print("单视，直接使用源影像")
    else:
        master_ml_tif = dirs["multilook"] / "master_ml.tiff"
        slave_ml_tif = dirs["multilook"] / "slave_ml.tiff"

        if ml_cfg.force or not master_ml_tif.exists() or not slave_ml_tif.exists():
            for src_vrt, stem, yaml_in in [
                (master_src_vrt, "master_ml", io.master_yaml),
                (slave_src_vrt, "slave_ml", io.slave_yaml),
            ]:
                out_tif = dirs["multilook"] / f"{stem}.tiff"
                yaml_out = dirs["multilook"] / f"{stem}.yaml"
                src_data = _read_complex_tif(str(src_vrt))
                ml_data = ctx.backend.multilook(src_data, nalks, nrlks)
                _write_complex_tif(str(out_tif), ml_data)
                _update_yaml_for_multilook(yaml_in, yaml_out, nalks, nrlks)
        else:
            print("已存在，跳过")
        master_ml_path = master_ml_tif
        slave_ml_path = slave_ml_tif

    ctx.set_file("multilook", "master_tif", master_ml_path)
    ctx.set_file("multilook", "slave_tif", slave_ml_path)
    ctx.set_file("multilook", "master_yaml", dirs["multilook"] / "master_ml.yaml")
    ctx.set_file("multilook", "slave_yaml", dirs["multilook"] / "slave_ml.yaml")


def _write_complex_tif(path: str, data: np.ndarray) -> None:
    if not GDAL_AVAILABLE:
        raise RuntimeError("GDAL required")
    rows, cols = data.shape
    driver = gdal.GetDriverByName("GTiff")
    ds = driver.Create(path, cols, rows, 1, gdal.GDT_CFloat32, options=["COMPRESS=LZW", "TILED=YES"])
    ds.GetRasterBand(1).WriteArray(data)
    ds = None


def _update_yaml_for_multilook(input_yaml: str, output_yaml: str, nalks: int, nrlks: int) -> None:
    import yaml

    with open(input_yaml) as f:
        data = yaml.safe_load(f)
    if data is None:
        data = {}
    if "image_parameters" in data:
        for key in ("nrows", "ncols"):
            if key in data["image_parameters"]:
                divisor = nalks if key == "nrows" else nrlks
                data["image_parameters"][key] = data["image_parameters"][key] // divisor
    if "radar_parameters" in data:
        rp = data["radar_parameters"]
        if "azimuth_pixel_size" in rp:
            rp["azimuth_pixel_size"] = rp["azimuth_pixel_size"] * nalks
        if "range_pixel_spacing" in rp:
            rp["range_pixel_spacing"] = rp["range_pixel_spacing"] * nrlks
        if "prf" in rp:
            rp["prf"] = rp["prf"] / nalks
    with open(output_yaml, "w") as f:
        yaml.safe_dump(data, f)


# ------------------------------------------------------------------
# 步骤 2: DEM 准备
# ------------------------------------------------------------------
@Pipeline.register("2/8 dem_prep")
def step_dem_prep(pipeline: Pipeline, ctx: ProcessingContext) -> None:
    cfg = pipeline.config
    dem_cfg = cfg.dem
    dirs = cfg.stage_dirs
    master_yaml = ctx.file("multilook", "master_yaml")

    dem_latlon = None
    if dem_cfg.dem_path and dem_cfg.dem_path.exists():
        dem_latlon = dem_cfg.dem_path
    else:
        dem_latlon = _auto_find_dem([master_yaml.parent, Path.cwd(), dirs["dem"]])

    if dem_latlon is None:
        dem_candidate = dirs["dem"] / "dem_latlon.tif"
        if dem_cfg.force or not dem_candidate.exists():
            if dem_cfg.auto_download:
                print("调用 mkdem 生成 DEM...")
                _run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "utils" / "mkdem.py"),
                        "--output",
                        str(dem_candidate),
                    ]
                )
        dem_latlon = dem_candidate

    ctx.set_file("dem", "dem", dem_latlon)


# ------------------------------------------------------------------
# 步骤 3: 配准 — using RegistrationProcessor
# ------------------------------------------------------------------
@Pipeline.register("3/8 registration")
def step_registration(pipeline: Pipeline, ctx: ProcessingContext) -> None:
    cfg = pipeline.config
    dirs = cfg.stage_dirs
    reg_cfg = cfg.registration

    master_tif = ctx.file("multilook", "master_tif")
    slave_tif = ctx.file("multilook", "slave_tif")
    master_yaml = ctx.file("multilook", "master_yaml")
    slave_yaml = ctx.file("multilook", "slave_yaml")

    slave_reg_tif = dirs["registration"] / "slave_reg.tiff"
    slave_reg_yaml = dirs["registration"] / "slave_reg.yaml"

    if reg_cfg.force or not slave_reg_tif.exists():
        from c2sar.registration import RegistrationProcessor

        proc = RegistrationProcessor()
        master_vrt = _ensure_vrt(master_tif)
        slave_vrt = _ensure_vrt(slave_tif)
        result = proc.register(
            str(master_vrt),
            str(slave_vrt),
            str(slave_reg_tif),
            master_yaml_path=str(master_yaml),
            slave_yaml_path=str(slave_yaml),
        )
        print(f"配准完成: coarse_az={result['coarse_az']:.2f} coarse_rg={result['coarse_rg']:.2f}")
        import shutil

        shutil.copy(str(slave_yaml), str(slave_reg_yaml))
    else:
        print("已存在，跳过")

    ctx.set_file("registration", "slave_tif", slave_reg_tif)
    ctx.set_file("registration", "slave_yaml", slave_reg_yaml)


# ------------------------------------------------------------------
# 步骤 4: 几何建模 (geosar) — OpenCL-accelerated
# ------------------------------------------------------------------
@Pipeline.register("4/8 geometry")
def step_geometry(pipeline: Pipeline, ctx: ProcessingContext) -> None:
    cfg = pipeline.config
    dirs = cfg.stage_dirs
    geo_cfg = cfg.geometry

    master_ml_yaml = ctx.file("multilook", "master_yaml")
    master_ml_tif = ctx.file("multilook", "master_tif")
    dem_path = ctx.file("dem", "dem")
    geosar_h5 = dirs["geometry"] / "geosar.h5"

    if geo_cfg.force or not geosar_h5.exists():
        from c2sar.geometry import GeometryProcessor

        proc = GeometryProcessor(backend=ctx.backend)
        real_sar = None if geo_cfg.skip_coreg else str(master_ml_tif)
        proc.process(dem_path, master_ml_yaml, geosar_h5, real_sar_path=real_sar, geo2rdr_ds=geo_cfg.geo2rdr_ds)
    else:
        print("已存在，跳过")

    ctx.set_file("geometry", "geosar_h5", geosar_h5)


# ------------------------------------------------------------------
# 步骤 5: 基线
# ------------------------------------------------------------------
@Pipeline.register("5/8 baseline")
def step_baseline(pipeline: Pipeline, ctx: ProcessingContext) -> None:
    cfg = pipeline.config
    dirs = cfg.stage_dirs

    master_ml_yaml = ctx.file("multilook", "master_yaml")
    slave_reg_yaml = ctx.file("registration", "slave_yaml")
    geosar_h5 = ctx.file("geometry", "geosar_h5")
    master_vrt = _ensure_vrt(ctx.file("multilook", "master_tif"))

    baseline_hdf = dirs["baseline"] / "baseline.hdf"
    base_stage = dirs["baseline"] / "stage"
    base_stage.mkdir(parents=True, exist_ok=True)
    _safe_symlink(master_ml_yaml, base_stage / "master_ref.yaml")
    _safe_symlink(slave_reg_yaml, base_stage / "slave_ref.yaml")
    _safe_symlink(master_vrt, base_stage / "master_ref.vrt")

    if cfg.baseline.force or not baseline_hdf.exists():
        _run(
            [
                sys.executable,
                str(REPO_ROOT / "bin" / "baseline.py"),
                "master_ref",
                "slave_ref",
                "--output",
                str(baseline_hdf),
                "--vrt",
                "master_ref.vrt",
                "--geosar-hdf",
                str(geosar_h5),
            ],
            cwd=base_stage,
        )
    else:
        print("已存在，跳过")

    ctx.set_file("baseline", "baseline_hdf", baseline_hdf)


# ------------------------------------------------------------------
# 步骤 6: 干涉处理
# ------------------------------------------------------------------
@Pipeline.register("6/8 interferometry")
def step_interferometry(pipeline: Pipeline, ctx: ProcessingContext) -> None:
    cfg = pipeline.config
    dirs = cfg.stage_dirs
    int_cfg = cfg.interferometry

    master_ml_tif = ctx.file("multilook", "master_tif")
    slave_reg_tif = ctx.file("registration", "slave_tif")

    int_main = dirs["interferometry"] / "main"
    int_flat = dirs["interferometry"] / "flat"
    int_comb = dirs["interferometry"] / "combined"
    int_main.mkdir(parents=True, exist_ok=True)
    int_flat.mkdir(parents=True, exist_ok=True)
    int_comb.mkdir(parents=True, exist_ok=True)

    raw_ifg_bin = int_main / "interferogram.bin"
    coherence_bin = int_main / "coherence.bin"

    if int_cfg.force or not raw_ifg_bin.exists() or not coherence_bin.exists():
        from c2sar.interferometry import InterferogramProcessor

        proc = InterferogramProcessor(backend=ctx.backend)

        master = _read_complex_tif(str(master_ml_tif))
        slave = _read_complex_tif(str(slave_reg_tif))

        ifg = proc.interferogram(master, slave)
        coh = proc.coherence(master, slave)
        filt = proc.goldstein_filter(ifg, coh)

        ifg.astype(np.complex64).tofile(str(raw_ifg_bin))
        # ALT_LINE_DATA: 2*nrow rows, nrow cols. Row 0=mag(ignored), Row 1=correlation
        nrow, ncol = coh.shape
        coh_alt = np.zeros((2 * nrow, ncol), dtype=np.float32)
        coh_alt[1::2, :] = coh  # channel 2 = correlation
        coh_alt.astype(np.float32).tofile(str(coherence_bin))
        ifg_shape = ifg.shape
    else:
        print("raw/coherence 已存在，跳过")
        master_yaml_path = ctx.file("multilook", "master_yaml")
        with open(master_yaml_path) as f:
            y = yaml.safe_load(f) or {}
        ip = y.get("image_parameters", {})
        nr = int(ip.get("nrows", 0))
        nc = int(ip.get("ncols", 0))
        if nr <= 0 or nc <= 0:
            master = _read_complex_tif(str(master_ml_tif))
            ifg_shape = master.shape
        else:
            ifg_shape = (nr, nc)

    ctx.set_file("interferometry", "raw_ifg", raw_ifg_bin)
    ctx.set_file("interferometry", "coherence", coherence_bin)
    ctx.set_file("interferometry", "int_main", int_main)
    ctx.set_file("interferometry", "int_flat", int_flat)
    ctx.set_file("interferometry", "int_comb", int_comb)
    ctx.set_file("interferometry", "shape", ifg_shape)


# ------------------------------------------------------------------
# 步骤 7: 相位解缠 (snaphu)
# ------------------------------------------------------------------
@Pipeline.register("7/8 unwrap")
def step_unwrap(pipeline: Pipeline, ctx: ProcessingContext) -> None:
    cfg = pipeline.config
    dirs = cfg.stage_dirs
    uw_cfg = cfg.unwrap

    raw_ifg_bin = ctx.file("interferometry", "raw_ifg")
    coherence_bin = ctx.file("interferometry", "coherence")
    int_comb = ctx.file("interferometry", "int_comb")
    shape = ctx.file("interferometry", "shape")

    unwrap_bin = int_comb / "unwrapped_phase.bin"

    tile_rows = uw_cfg.tile_rows or 0
    tile_cols = uw_cfg.tile_cols or 0
    tile_row_overlap = uw_cfg.tile_row_overlap
    tile_col_overlap = uw_cfg.tile_col_overlap

    if uw_cfg.stop_after_wrapped_phase:
        print("stop-after-wrapped-phase: 跳过解缠")
        ctx.set_file("unwrap", "unwrap_bin", unwrap_bin)
        return

    if uw_cfg.force or not unwrap_bin.exists():
        cost_flag = {"topo": "-t", "defo": "-d", "smooth": "-s"}.get(uw_cfg.cost_mode, "-t")
        snaphu_cmd = [
            "snaphu",
            str(raw_ifg_bin),
            str(shape[1]),
            "-o",
            str(unwrap_bin),
            "-c",
            str(coherence_bin),
            cost_flag,
        ]
        if tile_rows > 0 and tile_cols > 0:
            snaphu_cmd += [
                "--tile",
                str(tile_rows),
                str(tile_cols),
                str(tile_row_overlap),
                str(tile_col_overlap),
            ]
        if uw_cfg.nproc:
            snaphu_cmd += ["--nproc", str(uw_cfg.nproc)]
        _run(snaphu_cmd)
    else:
        print("已存在，跳过")

    ctx.set_file("unwrap", "unwrap_bin", unwrap_bin)


# ------------------------------------------------------------------
# 步骤 8: 地理编码
# ------------------------------------------------------------------
@Pipeline.register("8/8 geocode")
def step_geocode(pipeline: Pipeline, ctx: ProcessingContext) -> None:
    cfg = pipeline.config
    dirs = cfg.stage_dirs
    gc_cfg = cfg.geocode

    if cfg.unwrap.stop_after_wrapped_phase:
        print("stop-after-wrapped-phase: 跳过地理编码")
        return

    unwrap_bin = ctx.file("unwrap", "unwrap_bin")
    geosar_h5 = ctx.file("geometry", "geosar_h5")
    master_ml_yaml = ctx.file("multilook", "master_yaml")

    geocode_tif = dirs["geocode"] / "geocoded_unwrap.tif"

    if gc_cfg.force or not geocode_tif.exists():
        import h5py
        from scipy.ndimage import map_coordinates

        with h5py.File(geosar_h5, "r") as f:
            dem_shape = f["dem_shape"][:]
            dem_gt = f["dem_geotransform"][:]
            range_pix_flat = f["range_pixel"][:]
            azimuth_pix_flat = f["azimuth_pixel"][:]
            t0 = f["original_t0"][()]

        with open(master_ml_yaml) as f:
            y = yaml.safe_load(f)
        img_params = y.get("image_parameters", {})
        ifg_rows = img_params.get("nrows", 6000)
        ifg_cols = img_params.get("ncols", 6000)
        prf = float(y.get("radar_parameters", {}).get("prf", 1500.0))

        with open(unwrap_bin, "rb") as f:
            unwrap_data = np.fromfile(f, dtype=np.float32).reshape(ifg_rows, ifg_cols)

        gg = y.get("geolocation_grid", [])
        if len(gg) >= 4:
            corner_lons = [p["longitude"] for p in gg[:4]]
            corner_lats = [p["latitude"] for p in gg[:4]]
            dem_min_lon = dem_gt[0]
            dem_max_lat = dem_gt[3]
            dem_lon_step = dem_gt[1]
            dem_lat_step = dem_gt[5]

            dem_corners = []
            for lon, lat in zip(corner_lons, corner_lats):
                dc = int((lon - dem_min_lon) / dem_lon_step)
                dr = int((dem_max_lat - lat) / abs(dem_lat_step))
                dem_corners.append((dr, dc))

            h_dem = dem_shape[0]
            w_dem = dem_shape[1]
            sar_coords_at_corners = []
            for r, c in dem_corners:
                r = max(0, min(h_dem - 1, r))
                c = max(0, min(w_dem - 1, c))
                idx = r * w_dem + c
                rp = range_pix_flat[idx]
                ap = azimuth_pix_flat[idx]
                sar_coords_at_corners.append((float(ap), float(rp)))

            az_vals = [v[0] for v in sar_coords_at_corners if v[0] > 0]
            rg_vals = [v[1] for v in sar_coords_at_corners if v[1] > 0]
            if az_vals and rg_vals:
                az_offset = int(min(az_vals))
                rg_offset = int(min(rg_vals))
            else:
                az_offset = 0
                rg_offset = 0
        else:
            az_offset = 0
            rg_offset = 0

        range_pix = range_pix_flat.reshape(dem_shape)
        azimuth_pix = azimuth_pix_flat.reshape(dem_shape)

        az_clip = np.clip(azimuth_pix - az_offset, 0, ifg_rows - 1)
        rg_clip = np.clip(range_pix - rg_offset, 0, ifg_cols - 1)

        coords = np.stack([az_clip.flatten(), rg_clip.flatten()])
        geo_data = map_coordinates(unwrap_data, coords, order=1, cval=0.0).reshape(dem_shape)
        geo_data = np.where((azimuth_pix <= 0) | (range_pix <= 0), np.nan, geo_data)

        driver = gdal.GetDriverByName("GTiff")
        out_ds = driver.Create(
            str(geocode_tif),
            dem_shape[1],
            dem_shape[0],
            1,
            gdal.GDT_Float32,
            options=["COMPRESS=LZW", "TILED=YES"],
        )
        out_ds.SetGeoTransform(dem_gt)
        out_ds.SetProjection("EPSG:4326")
        out_band = out_ds.GetRasterBand(1)
        out_band.WriteArray(geo_data.astype(np.float32))
        out_band.SetNoDataValue(np.nan)
        out_band.FlushCache()
        out_ds.FlushCache()
        out_ds = None
        print(f"地理编码完成: {geocode_tif}")
    else:
        print("已存在，跳过")

    ctx.set_file("geocode", "output", geocode_tif)


# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------


def _safe_symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")
    try:
        dst.symlink_to(src)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def _safe_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")
    import shutil

    shutil.copy2(src, dst)


def _ensure_vrt(tif_path: Path) -> Path:
    if tif_path.suffix.upper() == ".VRT":
        return tif_path
    vrt_path = tif_path.with_suffix(".vrt")
    if not vrt_path.exists():
        from osgeo import gdal

        gdal.BuildVRT(str(vrt_path), str(tif_path))
    return vrt_path


def _auto_find_dem(search_paths: list) -> Optional[Path]:
    patterns = ["dem_latlon.tif", "dem.tif", "srtm.tif"]
    for d in search_paths:
        d = Path(d)
        if not d.exists():
            continue
        for p in d.glob("*dem*"):
            if p.is_file():
                return p
        for pat in patterns:
            for p in d.rglob(pat):
                return p
    return None
