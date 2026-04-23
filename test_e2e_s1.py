#!/usr/bin/env python3
"""E2E pipeline test with real S1 data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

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

# Paths from ingest output
SCENE_DIR = Path("/media/ysdong/DATA1/Yaxia/s1a/ingest_out")
MASTER_SCENE = SCENE_DIR / "S1A_IW_SLC__1SDV_20230625T114146_20230625T114213_049142_05E8CA_CCD3"
SLAVE_SCENE = SCENE_DIR / "S1A_IW_SLC__1SDV_20230719T114147_20230719T114214_049492_05F38A_3C77"

# Use IW1 (first swath) for test
MASTER_VRT = MASTER_SCENE / f"{MASTER_SCENE.name}_iw1_vv.vrt"
SLAVE_VRT = SLAVE_SCENE / f"{SLAVE_SCENE.name}_iw1_vv.vrt"
MASTER_YAML = MASTER_SCENE / f"{MASTER_SCENE.name}_iw1_vv.yaml"
SLAVE_YAML = SLAVE_SCENE / f"{SLAVE_SCENE.name}_iw1_vv.yaml"

OUTPUT_DIR = Path("/media/ysdong/DATA1/Yaxia/s1a/test_output")

# Verify input files exist
for p in [MASTER_VRT, SLAVE_VRT, MASTER_YAML, SLAVE_YAML]:
    if not p.exists():
        print(f"ERROR: Missing {p}")
        sys.exit(1)

print(f"Master: {MASTER_VRT}")
print(f"Slave: {SLAVE_VRT}")
print(f"Master YAML: {MASTER_YAML}")
print(f"Slave YAML: {SLAVE_YAML}")

# Create config — use IW1 subswath for manageable size
io_cfg = IOConfig(
    master_image=MASTER_VRT,
    slave_image=SLAVE_VRT,
    master_yaml=MASTER_YAML,
    slave_yaml=SLAVE_YAML,
    output_dir=OUTPUT_DIR,
)

# For E2E test, let's test steps 1-6 (skip unwrap/geocode for speed)
# Use single-look (azimuth_looks=1, range_looks=1) to keep file sizes manageable
ml_cfg = MultilookConfig(azimuth_looks=1, range_looks=1, preserve_phase=True)
dem_cfg = DemConfig(dem_path=Path("/media/ysdong/DATA1/Yaxia/ALOSDEM/Yaxia_dem.tif"), auto_download=False)
reg_cfg = RegistrationConfig(skip_coreg=False)
geo_cfg = GeometryConfig(skip_coreg=False)
baseline_cfg = BaselineConfig()
int_cfg = InterferometryConfig(remove_flat=True)
unwrap_cfg = UnwrapConfig(stop_after_wrapped_phase=True)  # Stop before snaphu for speed
geocode_cfg = GeocodeConfig()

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

# Check registered steps
print(f"\nRegistered pipeline steps:")
for name, _ in Pipeline.steps:
    print(f"  {name}")

print(f"\nBackend: {select_backend()}")
print(f"Output dir: {OUTPUT_DIR}")
print("\n" + "=" * 60)
print("Starting E2E pipeline test...")
print("=" * 60 + "\n")

pipeline = Pipeline(config)
pipeline.run()

print("\n" + "=" * 60)
print("E2E pipeline test COMPLETED")
print("=" * 60)
