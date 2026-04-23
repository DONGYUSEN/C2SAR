# c2sar/sensors/dj1_adapter.py
"""天仪 DJ1 Sensor Adapter — 波长/Doppler 从 XML 直接读取."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Optional

import yaml

from c2sar.core.metadata import SARMetadata, DopplerSource, DopplerParams
from c2sar.sensors.adapter import SensorAdapter, SensorRegistry
from c2sar.sensors.doppler_qc import check_doppler_quality
from c2sar.sensors.orbit_qc import check_orbit_quality

C_LIGHT = 299_792_458.0


def _find_annotation_xml(input_path: Path) -> Optional[Path]:
    """Find DJ1 annotation XML from ZIP file or extracted directory."""
    input_path = Path(input_path).resolve()
    if input_path.is_file() and str(input_path).lower().endswith(".zip"):
        with zipfile.ZipFile(input_path) as zf:
            names = zf.namelist()
        pattern = re.compile(r".+/annotation/(?!calibration/)(?!rfi/)(?!noise/).+\.xml$")
        candidates = [n for n in names if pattern.match(n)]
        if not candidates:
            return None
        xml_name = candidates[0]
        with zipfile.ZipFile(input_path) as zf:
            xml_bytes = zf.read(xml_name)
        tmp = input_path.parent / f".dj1_annot_{input_path.stem}.xml"
        Path(tmp).write_bytes(xml_bytes)
        return tmp
    if input_path.is_dir():
        all_annot = sorted(input_path.glob("*/annotation/*.xml"))
        all_annot += sorted(input_path.glob("annotation/*.xml"))
        candidates = [p for p in all_annot if "/calibration/" not in str(p) and "/rfi/" not in str(p)]
        return candidates[0] if candidates else None
    return None


def _radar_frequency_from_xml(xml_path: Path) -> Optional[float]:
    """从 DJ1 annotation XML 读取 radarFrequency (Hz)。"""
    try:
        root = ET.parse(str(xml_path)).getroot()
        freq = root.find(".//generalAnnotation/.//radarFrequency")
        if freq is not None and freq.text:
            return float(freq.text.strip())
    except Exception:
        pass
    return None


@SensorRegistry.register("DJ1")
class DJ1Adapter(SensorAdapter):
    NAME = "DJ1"

    @property
    def supported_polarizations(self) -> list[str]:
        return ["HH", "HV", "VV"]

    @property
    def wavelength(self) -> float:
        return 0.0

    def wavelength_from_xml(self, input_path: Path) -> Optional[float]:
        xml_path = _find_annotation_xml(input_path)
        if xml_path is None:
            return None
        freq = _radar_frequency_from_xml(xml_path)
        if freq and freq > 0:
            return C_LIGHT / freq
        return None

    def ingest(
        self,
        input_path: Path,
        output_dir: Path,
        polarization: Optional[str] = None,
    ) -> tuple[Path, SARMetadata]:
        import sys, tempfile

        REPO_ROOT = Path(__file__).resolve().parent.parent.parent
        sys.path.insert(0, str(REPO_ROOT / "utils"))
        from dj1_l1_processor import DJ1L1Processor

        input_path = Path(input_path)
        if str(input_path).lower().endswith(".zip"):
            work_dir = Path(tempfile.mkdtemp())
            import zipfile

            with zipfile.ZipFile(input_path) as zf:
                zf.extractall(work_dir)
            proc_input = work_dir
        else:
            proc_input = input_path

        proc = DJ1L1Processor(str(proc_input), str(output_dir))
        proc.process()
        yaml_files = [p for p in output_dir.glob("*.yaml") if "calibration" not in p.name]
        if not yaml_files:
            raise FileNotFoundError(f"No YAML produced in {output_dir}")
        yaml_path = yaml_files[0]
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
        if metadata.yaml_path:
            orbit_candidate = metadata.yaml_path.parent / f"{metadata.yaml_path.stem}.orbit"
            if orbit_candidate.exists():
                return orbit_candidate
        return Path()

    def estimate_doppler(
        self,
        slc_path: Path,
        metadata: SARMetadata,
    ) -> list[float]:
        if metadata and metadata.yaml_path and metadata.yaml_path.exists():
            with open(metadata.yaml_path) as f:
                ycfg = yaml.safe_load(f) or {}
            data_file = ycfg.get("data_file", "")
            tiff_path = metadata.yaml_path.parent / data_file
            if tiff_path.exists():
                from c2sar.sensors.doppler_estimator import estimate_doppler_centroid

                wl = metadata.radar.wavelength_m if metadata.radar else None
                if wl is None or wl <= 0:
                    wl = self.wavelength_from_xml(metadata.yaml_path.parent)
                prf = metadata.radar.prf_hz if metadata.radar else 0.0
                nr = metadata.radar.near_range_m if metadata.radar else 0.0
                if wl and wl > 0 and prf > 0:
                    fd1, fdd1, fddd1 = estimate_doppler_centroid(tiff_path, wl, prf, nr)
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
        dc_report = check_doppler_quality(metadata)
        orbit_report = check_orbit_quality(metadata)
        return metadata, dc_report, orbit_report
