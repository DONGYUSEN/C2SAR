# c2sar/sensors/sentinel1_adapter.py
"""Sentinel-1 Sensor Adapter — ZIP 直接读取 + Orbit Download + 子带拼接."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from c2sar.core.metadata import SARMetadata, DopplerSource, DopplerParams
from c2sar.sensors.adapter import SensorAdapter, SensorRegistry
from c2sar.sensors.doppler_qc import check_doppler_quality
from c2sar.sensors.orbit_qc import check_orbit_quality

GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False


@SensorRegistry.register("S1A")
class Sentinel1Adapter(SensorAdapter):
    NAME = "S1A"
    WAVELENGTH = 0.05546576

    @property
    def wavelength(self) -> float:
        return self.WAVELENGTH

    @property
    def supported_polarizations(self) -> list[str]:
        return ["VV", "VH", "HH", "HV"]

    def ingest(
        self,
        input_path: Path,
        output_dir: Path,
        polarization: Optional[str] = None,
    ) -> tuple[Path, SARMetadata]:
        import sys, yaml
        from importlib import util

        REPO_ROOT = Path(__file__).resolve().parent.parent.parent
        bin_path = REPO_ROOT / "bin"
        s1_module_path = bin_path / "s1_zip_dinsar.py"

        # Lazily load s1_zip_dinsar to avoid top-level GDAL/osgeo ImportError
        spec = util.spec_from_file_location("s1_zip_dinsar", s1_module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load s1_zip_dinsar from {s1_module_path}")
        s1_module = util.module_from_spec(spec)
        sys.modules["s1_zip_dinsar"] = s1_module
        spec.loader.exec_module(s1_module)  # type: ignore

        ingest_fn = s1_module.ingest_s1_slc
        yaml_path = ingest_fn(Path(input_path), Path(output_dir), polarization=polarization)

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
        from c2sar.io.orbit_download import SentinelOrbitDownloader

        if not metadata.yaml_path:
            return Path()
        downloader = SentinelOrbitDownloader(orbit_dir)
        orbit_path = downloader.get_orbit(str(metadata.yaml_path))
        return orbit_path

    def estimate_doppler(
        self,
        slc_path: Path,
        metadata: SARMetadata,
    ) -> list[float]:
        if metadata.yaml_path and metadata.yaml_path.exists():
            vrt_candidates = list(metadata.yaml_path.parent.glob("*.vrt"))
            if vrt_candidates:
                vrt_path = vrt_candidates[0]
                from c2sar.sensors.doppler_estimator import estimate_doppler_centroid

                wl = metadata.radar.wavelength_m if metadata.radar else self.wavelength
                prf = metadata.radar.prf_hz if metadata.radar else 0.0
                nr = metadata.radar.near_range_m if metadata.radar else 0.0
                if prf > 0:
                    fd1, fdd1, fddd1 = estimate_doppler_centroid(vrt_path, wl, prf, nr)
                    if fd1 != 0.0 or fdd1 != 0.0 or fddd1 != 0.0:
                        return [fd1, fdd1, fddd1]
        return [0.0]

    def process_with_qc(
        self,
        input_path: Path,
        output_dir: Path,
        polarization: Optional[str] = None,
    ) -> tuple[SARMetadata, Optional[DopplerQCReport], Optional[object]]:
        yaml_path, metadata = self.ingest(input_path, output_dir, polarization)
        orbit_path = self.get_orbit(metadata, orbit_dir=None)
        dc_report = check_doppler_quality(metadata)
        orbit_report = check_orbit_quality(metadata)
        return metadata, dc_report, orbit_report


@SensorRegistry.register("S1B")
class Sentinel1BAdapter(Sentinel1Adapter):
    NAME = "S1B"
