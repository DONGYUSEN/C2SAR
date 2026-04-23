#!/usr/bin/env python3
"""E2E pipeline test with real LuTan-1 (LT1B) data - 6K subset with bbox."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml
import numpy as np

from c2sar.pipeline import (
    Pipeline,
    ProcessingConfig,
    IOConfig,
    MultilookConfig,
    DemConfig,
    RegistrationConfig,
    GeometryConfig,
    BaselineConfig,
    InterferometryConfig,
    UnwrapConfig,
    GeocodeConfig,
)
from c2sar.backend import select_backend

MASTER_YAML_PATH = Path("/media/ysdong/DATA1/Yaxia/lt1/ingest_master/HH.yaml")
SLAVE_YAML_PATH = Path("/media/ysdong/DATA1/Yaxia/lt1/ingest_slave/HH.yaml")
DEM_PATH = Path("/media/ysdong/DATA1/Yaxia/ALOSDEM/Yaxia_dem.tif")
OUTPUT_DIR = Path("/media/ysdong/DATA1/Yaxia/lt1/test_output_6k")

# Compute bbox from master YAML geolocation grid
with open(MASTER_YAML_PATH) as f:
    y = yaml.safe_load(f)
gg = y.get("geolocation_grid", [])
if gg and len(gg) >= 4:
    lats = [p["latitude"] for p in gg]
    lons = [p["longitude"] for p in gg]
    bbox = [min(lons), min(lats), max(lons), max(lats)]
    print(f"Computed bbox from YAML: {bbox}")
else:
    bbox = None
    print("No geolocation grid in YAML, using full DEM")

# Check subset VRTs exist
MASTER_VRT = Path("/tmp/lt1_master_6k.vrt")
SLAVE_VRT = Path("/tmp/lt1_slave_6k.vrt")
MASTER_YAML = Path("/tmp/lt1_master_6k.yaml")
SLAVE_YAML = Path("/tmp/lt1_slave_6k.yaml")

for p in [MASTER_VRT, SLAVE_VRT, MASTER_YAML, SLAVE_YAML]:
    if not p.exists():
        print(f"ERROR: Missing {p}")
        sys.exit(1)

print(f"Master: {MASTER_VRT}")
print(f"Slave: {SLAVE_VRT}")

io_cfg = IOConfig(
    master_image=MASTER_VRT,
    slave_image=SLAVE_VRT,
    master_yaml=MASTER_YAML,
    slave_yaml=SLAVE_YAML,
    output_dir=OUTPUT_DIR,
)

geo2rdr_ds = 10
ml_cfg = MultilookConfig(azimuth_looks=1, range_looks=1, preserve_phase=True)
dem_cfg = DemConfig(dem_path=DEM_PATH, auto_download=False)
reg_cfg = RegistrationConfig(skip_coreg=False)
geo_cfg = GeometryConfig(skip_coreg=True, geo2rdr_ds=geo2rdr_ds, force=True)
baseline_cfg = BaselineConfig()
int_cfg = InterferometryConfig(remove_flat=True, force=True)
unwrap_cfg = UnwrapConfig(stop_after_wrapped_phase=False)
geocode_cfg = GeocodeConfig(force=True)

config = ProcessingConfig(
    io=io_cfg,
    multilook=ml_cfg,
    dem=dem_cfg,
    registration=reg_cfg,
    geometry=geo_cfg,
    baseline=baseline_cfg,
    interferometry=int_cfg,
    unwrap=unwrap_cfg,
    geocode=geocode_cfg,
)

print(f"\nRegistered pipeline steps:")
for name, _ in Pipeline.steps:
    print(f"  {name}")

print(f"\nBackend: {select_backend()}")
print(f"Output dir: {OUTPUT_DIR}")
print(f"Geo geo2rdr_ds: {geo_cfg.geo2rdr_ds}, bbox: {bbox}")
print("\n" + "=" * 60)
print("Starting E2E LT1 pipeline test (6K subset)...")
print("=" * 60 + "\n")

pipeline = Pipeline(config)
pipeline.run()

print("\n" + "=" * 60)
print("E2E LT1 pipeline test COMPLETED")
print("=" * 60)
