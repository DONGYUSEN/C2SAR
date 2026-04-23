# c2sar/core/schema_compat.py
"""v1 → v2 YAML migration tool.

Converts legacy YAML metadata files (v1 format from s1_zip_dinsar,
lt1_l1_processor, dj1_l1_processor) to the v2 SARMetadata schema.

Usage:
    # Convert a v1 YAML in place
    migrate_file(Path("scene.yaml"))

    # Convert and write to new file
    migrate_file(Path("scene.yaml"), output_path=Path("scene_v2.yaml"))

    # Get SARMetadata directly
    metadata = migrate_to_metadata(Path("scene.yaml"))
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from c2sar.core.metadata import SARMetadata


def migrate_file(
    yaml_path: Path,
    output_path: Optional[Path] = None,
    overwrite: bool = False,
) -> Path:
    """Migrate a v1 YAML file to v2 format.

    Args:
        yaml_path:   Path to the v1 YAML file.
        output_path:  Optional output path. If None, overwrites yaml_path
                      (only if overwrite=True).
        overwrite:    Allow in-place overwrite when output_path is None.

    Returns:
        Path to the migrated v2 YAML file.

    Raises:
        FileNotFoundError: yaml_path does not exist.
        ValueError:        output_path==yaml_path but overwrite=False.
    """
    yaml_path = Path(yaml_path).resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML not found: {yaml_path}")

    if output_path is None:
        if not overwrite:
            raise ValueError(f"output_path is None and overwrite=False. Either pass output_path or set overwrite=True.")
        output_path = yaml_path
    else:
        output_path = Path(output_path).resolve()

    with open(yaml_path, encoding="utf-8") as f:
        v1 = yaml.safe_load(f) or {}

    v2 = _v1_to_v2(v1)
    v2["_migrated_from_v1"] = True
    v2["_source_yaml"] = str(yaml_path)

    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(v2, f, allow_unicode=True, sort_keys=False)

    return output_path


def migrate_to_metadata(yaml_path: Path) -> SARMetadata:
    """Migrate a v1 YAML file directly to SARMetadata (v2).

    Args:
        yaml_path: Path to the v1 YAML file.

    Returns:
        SARMetadata instance populated from the v1 YAML.
    """
    yaml_path = Path(yaml_path).resolve()
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML not found: {yaml_path}")

    with open(yaml_path, encoding="utf-8") as f:
        v1 = yaml.safe_load(f) or {}

    metadata = SARMetadata.from_yaml_dict(v1)
    metadata.yaml_path = yaml_path
    return metadata


def _v1_to_v2(v1: dict) -> dict:
    """Transform v1 YAML dict to v2 dict.

    v1 sources:
      - s1_zip_dinsar._build_yaml_config()
      - lt1_l1_processor._parse_lt1_metadata()
      - dj1_l1_processor._parse_dj1_metadata()
    """
    meta = v1.get("metadata", {}) or {}
    rp = v1.get("radar_parameters", {}) or {}
    ip = v1.get("image_parameters", {}) or {}
    op = v1.get("orbit_parameters", {}) or {}
    orbit_data = v1.get("orbit_data", {}) or {}
    cc = v1.get("corner_coordinates", {}) or {}

    orbit_pts = orbit_data.get("orbit_points", [])

    fd1 = float(rp.get("fd1", 0.0))
    fdd1 = float(rp.get("fdd1", 0.0))
    fddd1 = float(rp.get("fddd1", 0.0))
    if fd1 == 0.0 and fdd1 == 0.0 and fddd1 == 0.0:
        doppler_source = "ZERO_ASSUMED"
        centroid_poly = [0.0]
    else:
        doppler_source = "METADATA"
        centroid_poly = [fd1, fdd1, fddd1]

    wl = float(rp.get("wavelength", 0.0))
    freq = 299_792_458.0 / wl if wl > 0 else 0.0

    look_raw = rp.get("look_dir") or op.get("look_direction") or "RIGHT"
    look_str = str(look_raw).upper()[:6]
    if look_str not in ("LEFT", "RIGHT"):
        look_str = "RIGHT"

    orbit_dir_str = str(op.get("orbit_direction", "ASCENDING")).upper()
    if orbit_dir_str not in ("ASCENDING", "DESCENDING"):
        orbit_dir_str = "ASCENDING"

    sat_str = str(meta.get("satellite", meta.get("mission", "S1A"))).upper()

    v2 = {
        "schema_version": "2.0",
        "satellite": sat_str,
        "sensor_mode": str(meta.get("swath", meta.get("sensor_mode", "IW"))).upper(),
        "product_type": str(meta.get("product_type", meta.get("data_type", "SLC"))),
        "polarization": str(meta.get("polarization", "HH")).upper(),
        "orbit_number": int(meta.get("absolute_orbit_number", 0) or 0),
        "orbit_direction": orbit_dir_str,
        "look_direction": look_str,
        "sensing_start": meta.get("first_line_sensing_time", meta.get("start_time", "")),
        "sensing_stop": meta.get("last_line_sensing_time", meta.get("stop_time", "")),
        "image": {
            "rows": int(ip.get("nrows", 0)),
            "cols": int(ip.get("ncols", 0)),
            "dtype": str(ip.get("data_format", "complex64")),
        },
        "radar": {
            "wavelength_m": wl,
            "center_frequency_hz": freq,
            "prf_hz": float(rp.get("prf", 0.0)),
            "pulse_duration_s": float(rp.get("pulse_duration", 0.0)),
            "chirp_slope_hz_per_s": float(rp.get("chirp_slope", 0.0)),
            "range_sampling_rate_hz": float(rp.get("range_sampling_rate", 0.0)),
            "near_range_m": float(rp.get("near_range", 0.0)),
            "far_range_m": float(rp.get("far_range", 0.0)),
            "range_pixel_spacing_m": float(rp.get("range_spacing", rp.get("range_pixel_spacing", 0.0))),
            "azimuth_pixel_spacing_m": float(rp.get("azimuth_spacing", rp.get("azimuth_pixel_spacing", 0.0))),
        },
        "doppler": {
            "source": doppler_source,
            "centroid_poly_hz": centroid_poly,
        },
        "orbit": {
            "orbit_points": orbit_pts,
            "orbit_direction": orbit_dir_str,
        },
        "corner_coordinates": cc,
        "source_zip": meta.get("source_zip", ""),
        "measurement_member": meta.get("measurement_member", ""),
        "annotation_member": meta.get("annotation_member", ""),
    }
    return v2
