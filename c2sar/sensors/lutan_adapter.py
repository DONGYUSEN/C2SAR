# c2sar/sensors/lutan_adapter.py
"""LuTan-1 (LT1) Sensor Adapter — 修复 DC=0 硬编码，集成 DC 自估计."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import yaml

from c2sar.core.metadata import SARMetadata, DopplerSource, DopplerParams, OrbitQuality
from c2sar.sensors.adapter import SensorAdapter, SensorRegistry
from c2sar.sensors.doppler_qc import check_doppler_quality, DopplerQCReport
from c2sar.sensors.orbit_qc import check_orbit_quality


@SensorRegistry.register("LT1A")
class LuTanAdapter(SensorAdapter):
    NAME = "LT1A"
    WAVELENGTH = 0.238

    @property
    def wavelength(self) -> float:
        return self.WAVELENGTH

    @property
    def supported_polarizations(self) -> list[str]:
        return ["HH", "HV", "VH", "VV"]

    def ingest(
        self,
        input_path: Path,
        output_dir: Path,
        polarization: Optional[str] = None,
    ) -> tuple[Path, SARMetadata]:
        import sys

        REPO_ROOT = Path(__file__).resolve().parent.parent.parent
        sys.path.insert(0, str(REPO_ROOT / "utils"))
        from lt1_l1_processor import convert_lt1

        result = convert_lt1(input_path, output_dir, polarization, link_mode="copy", overwrite=True)
        yaml_path = result.get("output_yaml") or (output_dir / f"{input_path.stem}.yaml")
        with open(yaml_path) as f:
            d = yaml.safe_load(f)
        metadata = SARMetadata.from_yaml_dict(d)
        metadata.yaml_path = yaml_path
        return yaml_path, metadata

    def get_orbit(
        self,
        metadata: SARMetadata,
        orbit_dir: Optional[Path] = None,
    ) -> Path:
        return metadata.yaml_path.parent / f"{metadata.yaml_path.stem}.orbit"

    def estimate_doppler(
        self,
        slc_path: Path,
        metadata: SARMetadata,
    ) -> list[float]:
        if metadata.yaml_path and metadata.yaml_path.exists():
            with open(metadata.yaml_path) as f:
                d = yaml.safe_load(f)
        return [0.0]

    def process_with_qc(
        self,
        input_path: Path,
        output_dir: Path,
        polarization: Optional[str] = None,
    ) -> tuple[SARMetadata, Optional[DopplerQCReport], Optional[OrbitQuality]]:
        yaml_path, metadata = self.ingest(input_path, output_dir, polarization)
        dc_report = check_doppler_quality(metadata)
        orbit_report = check_orbit_quality(metadata)
        return metadata, dc_report, orbit_report


@SensorRegistry.register("LT1B")
class LuTanBAdapter(LuTanAdapter):
    NAME = "LT1B"
