#!/usr/bin/env python3
"""Standalone unwrap + geocode test using existing interferometry data."""

import sys, os, subprocess
from pathlib import Path
import numpy as np
import h5py
import yaml
from scipy.ndimage import map_coordinates

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

MASTER_VRT = Path("/tmp/lt1_master_6k.vrt")
SLAVE_VRT = Path("/tmp/lt1_slave_6k.vrt")
MASTER_YAML = Path("/tmp/lt1_master_6k.yaml")
SLAVE_YAML = Path("/tmp/lt1_slave_6k.yaml")
OUTPUT_DIR = Path("/media/ysdong/DATA1/Yaxia/lt1/test_output_6k")
GEOSAR_H5 = OUTPUT_DIR / "04_geometry/geosar.h5"
DEM_PATH = Path("/media/ysdong/DATA1/Yaxia/ALOSDEM/Yaxia_dem.tif")

INT_MAIN = OUTPUT_DIR / "06_interferometry/main"
INT_COMB = OUTPUT_DIR / "06_interferometry/combined"
GEOCODE_DIR = OUTPUT_DIR / "07_geocode"
GEOCODE_DIR.mkdir(parents=True, exist_ok=True)


def _read_complex(path):
    from osgeo import gdal

    ds = gdal.Open(str(path))
    n_bands = ds.RasterCount
    b1 = ds.GetRasterBand(1)
    if n_bands == 1 and b1.DataType == gdal.GDT_CInt16:
        return ds.GetRasterBand(1).ReadAsArray()
    real = ds.GetRasterBand(1).ReadAsArray().astype(np.int16)
    if n_bands >= 2:
        imag = ds.GetRasterBand(2).ReadAsArray().astype(np.int16)
    else:
        imag = np.zeros_like(real)
    return real + 1j * imag


# Step 1: Regenerate coherence in ALT_LINE format
print("Step 1: Regenerating coherence in ALT_LINE format...")
igram_bin = INT_MAIN / "interferogram.bin"
coh_bin = INT_MAIN / "coherence.bin"

master_data = _read_complex(MASTER_VRT)
slave_data = _read_complex(SLAVE_VRT)
print(f"  master shape: {master_data.shape}, slave shape: {slave_data.shape}")

igram = master_data * np.conj(slave_data)
amp1 = np.abs(master_data)
amp2 = np.abs(slave_data)
coh = np.abs(igram) / (amp1 * amp2 + 1e-10)
coh = np.clip(coh, 0, 1)

# Write interferogram
igram.astype(np.complex64).tofile(str(igram_bin))
print(f"  interferogram.bin written: {igram.nbytes} bytes")

# Write coherence in ALT_LINE_DATA format
nrow, ncol = coh.shape
coh_alt = np.zeros((2 * nrow, ncol), dtype=np.float32)
coh_alt[1::2, :] = coh
coh_alt.astype(np.float32).tofile(str(coh_bin))
print(f"  coherence.bin written: ALT_LINE format ({coh_alt.nbytes} bytes)")

# Step 2: Run snaphu unwrap
print("\nStep 2: Running snaphu unwrap (deformation mode)...")
unwrap_bin = INT_COMB / "unwrapped_phase.bin"
snaphu_cmd = [
    "snaphu",
    str(igram_bin),
    "6000",
    "-o",
    str(unwrap_bin),
    "-c",
    str(coh_bin),
    "-d",  # deformation mode
]
result = subprocess.run(snaphu_cmd, capture_output=True, text=True)
if result.returncode != 0:
    print(f"  snaphu FAILED: {result.stderr[:500]}")
    sys.exit(1)
print(f"  unwrap complete: {unwrap_bin}")

# Step 3: Geocode using existing HDF5
print("\nStep 3: Geocoding using existing HDF5...")
if not GEOSAR_H5.exists():
    print(f"  ERROR: geometry HDF5 not found: {GEOSAR_H5}")
    sys.exit(1)

with h5py.File(GEOSAR_H5, "r") as f:
    dem_shape = f["dem_shape"][:]
    dem_gt = f["dem_geotransform"][:]
    range_pix_flat = f["range_pixel"][:]
    azimuth_pix_flat = f["azimuth_pixel"][:]
    print(f"  DEM shape: {dem_shape}")
    print(f"  range_pix range: [{range_pix_flat.min():.0f}, {range_pix_flat.max():.0f}]")
    print(f"  azimuth_pix range: [{azimuth_pix_flat.min():.0f}, {azimuth_pix_flat.max():.0f}]")

# Read unwrapped phase
with open(unwrap_bin, "rb") as f:
    unwrap_data = np.fromfile(f, dtype=np.float32).reshape(6000, 6000)

with open(MASTER_YAML) as f:
    y = yaml.safe_load(f)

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

    h_dem, w_dem = dem_shape
    sar_coords = []
    for r, c in dem_corners:
        r = max(0, min(h_dem - 1, r))
        c = max(0, min(w_dem - 1, c))
        idx = r * w_dem + c
        sar_coords.append((float(azimuth_pix_flat[idx]), float(range_pix_flat[idx])))

    az_vals = [v[0] for v in sar_coords if v[0] > 0]
    rg_vals = [v[1] for v in sar_coords if v[1] > 0]
    if az_vals and rg_vals:
        az_offset = int(min(az_vals))
        rg_offset = int(min(rg_vals))
    else:
        az_offset = 0
        rg_offset = 0
    print(f"  SAR subset offset: az={az_offset}, rg={rg_offset}")
    print(f"  SAR coords at corners: {sar_coords}")
else:
    az_offset = 0
    rg_offset = 0

range_pix = range_pix_flat.reshape(dem_shape)
azimuth_pix = azimuth_pix_flat.reshape(dem_shape)

az_clip = np.clip(azimuth_pix - az_offset, 0, 5999)
rg_clip = np.clip(range_pix - rg_offset, 0, 5999)

print("  Interpolating unwrapped phase to DEM grid...")
coords = np.stack([az_clip.flatten(), rg_clip.flatten()])
geo_data = map_coordinates(unwrap_data, coords, order=1, cval=0.0).reshape(dem_shape)
geo_data = np.where((azimuth_pix <= 0) | (range_pix <= 0), np.nan, geo_data)

from osgeo import gdal

geocode_tif = GEOCODE_DIR / "geocoded_unwrap.tif"
driver = gdal.GetDriverByName("GTiff")
out_ds = driver.Create(
    str(geocode_tif), dem_shape[1], dem_shape[0], 1, gdal.GDT_Float32, options=["COMPRESS=LZW", "TILED=YES"]
)
out_ds.SetGeoTransform(dem_gt)
out_ds.SetProjection("EPSG:4326")
out_band = out_ds.GetRasterBand(1)
out_band.WriteArray(geo_data.astype(np.float32))
out_band.SetNoDataValue(np.nan)
out_band.FlushCache()
out_ds.FlushCache()
out_ds = None
print(f"  Geocoded TIFF: {geocode_tif}")

import os

print(f"\n  Output size: {os.path.getsize(geocode_tif) / 1e6:.1f} MB")
print("\nDone!")
