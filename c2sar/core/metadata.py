# c2sar/core/metadata.py
"""统一元数据模型 — SAR/SLC 产品 dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional


class Satellite(Enum):
    LT1A = "LT1A"
    LT1B = "LT1B"
    S1A = "S1A"
    S1B = "S1B"
    DJ1 = "DJ1"


class SensorMode(Enum):
    SM = "SM"
    IW = "IW"
    EW = "EW"
    StripMap = "StripMap"
    SpotLight = "SpotLight"


class OrbitDirection(Enum):
    ASCENDING = "ASCENDING"
    DESCENDING = "DESCENDING"


class LookDirection(Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"


class DopplerSource(Enum):
    METADATA = "metadata"
    ESTIMATED = "estimated"
    ZERO_ASSUMED = "zero_assumed"
    HARDCODED = "hardcoded"


class OrbitSource(Enum):
    PRECISE = "precise"
    RESTITUTED = "restituted"
    PREDICTED = "predicted"
    ONBOARD = "onboard"
    UNKNOWN = "unknown"


class OrbitQuality(Enum):
    GOOD = "good"
    DEGRADED = "degraded"
    POOR = "poor"
    UNKNOWN = "unknown"


@dataclass
class ImageParams:
    rows: int
    cols: int
    dtype: str = "complex64"
    byte_order: str = "little"


@dataclass
class RadarParams:
    wavelength_m: float
    center_frequency_hz: float
    prf_hz: float
    pulse_duration_s: float = 0.0
    chirp_bandwidth_hz: float = 0.0
    chirp_slope_hz_per_s: float = 0.0
    range_sampling_rate_hz: float = 0.0
    near_range_m: float = 0.0
    far_range_m: float = 0.0
    range_pixel_spacing_m: float = 0.0
    azimuth_pixel_spacing_m: float = 0.0
    effective_prf_hz: float = 0.0


@dataclass
class DopplerParams:
    source: DopplerSource
    centroid_poly_hz: list[float] = field(default_factory=lambda: [0.0])
    centroid_reference: str = "slant_range_time"
    fm_rate_poly_hz_per_s: list[float] = field(default_factory=lambda: [0.0])


@dataclass
class StateVector:
    t: float
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0


@dataclass
class OrbitParams:
    source: OrbitSource = OrbitSource.UNKNOWN
    reference_frame: str = "ITRF2014"
    quality_flag: OrbitQuality = OrbitQuality.UNKNOWN
    state_vectors: list[StateVector] = field(default_factory=list)


@dataclass
class GeoPoint:
    lat: float
    lon: float
    h: float = 0.0


@dataclass
class SARMetadata:
    schema_version: str = "2.0"
    satellite: Satellite = Satellite.S1A
    sensor_mode: SensorMode = SensorMode.IW
    product_type: str = "SLC"
    polarization: str = "HH"
    orbit_number: int = 0
    orbit_direction: OrbitDirection = OrbitDirection.ASCENDING
    look_direction: LookDirection = LookDirection.RIGHT
    sensing_start: datetime = field(default_factory=datetime.now)
    sensing_stop: datetime = field(default_factory=datetime.now)
    image: Optional[ImageParams] = None
    radar: Optional[RadarParams] = None
    doppler: Optional[DopplerParams] = None
    orbit: Optional[OrbitParams] = None
    tops: Optional[dict] = None
    geolocation_grid: Optional[list[GeoPoint]] = None
    corners: Optional[dict[str, GeoPoint]] = None
    yaml_path: Optional[Path] = None

    @classmethod
    def from_yaml_dict(cls, d: dict) -> SARMetadata:
        m = d.get("metadata", {})
        rp = d.get("radar_parameters", {})
        ip = d.get("image_parameters", {})
        op = d.get("orbit_parameters", {})
        orbit_data = d.get("orbit_data", {})
        cc = d.get("corner_coordinates", {})
        sensing_start_str = m.get("first_line_sensing_time") or m.get("sensor_start") or ""
        sensing_stop_str = m.get("last_line_sensing_time") or m.get("sensor_end") or ""

        def parse_dt(s: str) -> datetime:
            if not s:
                return datetime.now()
            try:
                return datetime.fromisoformat(s.replace("Z", "+00:00"))
            except ValueError:
                try:
                    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%f")
                except ValueError:
                    return datetime.now()

        wl = float(rp.get("wavelength", 0.0))
        freq = 299792458.0 / wl if wl > 0 else 0.0
        orbit_pts = orbit_data.get("orbit_points", [])

        doppler_source = DopplerSource.HARDCODED
        if rp.get("fd1") == 0.0 and rp.get("fdd1") == 0.0 and rp.get("fddd1") == 0.0:
            doppler_source = DopplerSource.ZERO_ASSUMED
            centroid_poly = [0.0]
        else:
            doppler_source = DopplerSource.METADATA
            centroid_poly = [
                float(rp.get("fd1", 0.0)),
                float(rp.get("fdd1", 0.0)),
                float(rp.get("fddd1", 0.0)),
            ]

        corners = None
        if cc:
            corners = {
                k: GeoPoint(lat=v.get("lat", 0.0), lon=v.get("lon", 0.0), h=v.get("h", 0.0)) for k, v in cc.items()
            }

        radar_params = RadarParams(
            wavelength_m=wl,
            center_frequency_hz=freq,
            prf_hz=float(rp.get("prf", 0.0)),
            pulse_duration_s=float(rp.get("pulse_duration", 0.0)),
            chirp_slope_hz_per_s=float(rp.get("chirp_slope", 0.0)),
            range_sampling_rate_hz=float(rp.get("range_sampling_rate", 0.0)),
            near_range_m=float(rp.get("near_range", 0.0)),
            far_range_m=float(rp.get("far_range", 0.0)),
            range_pixel_spacing_m=float(rp.get("range_pixel_spacing", 0.0)),
            azimuth_pixel_spacing_m=float(rp.get("azimuth_pixel_spacing", 0.0)),
        )

        state_vectors = [
            StateVector(
                t=float(p.get("t", 0.0)),
                x=float(p.get("x", 0.0)),
                y=float(p.get("y", 0.0)),
                z=float(p.get("z", 0.0)),
                vx=float(p.get("vx", 0.0)),
                vy=float(p.get("vy", 0.0)),
                vz=float(p.get("vz", 0.0)),
            )
            for p in orbit_pts
        ]

        orbit_params = OrbitParams(
            source=OrbitSource.UNKNOWN,
            quality_flag=OrbitQuality.UNKNOWN,
            state_vectors=state_vectors,
        )

        image_params = ImageParams(
            rows=int(ip.get("nrows", 0)),
            cols=int(ip.get("ncols", 0)),
            dtype=str(ip.get("data_format", "complex64")),
        )

        doppler_params = DopplerParams(
            source=doppler_source,
            centroid_poly_hz=centroid_poly,
        )

        look_str = rp.get("look_dir", "RIGHT").upper()
        if look_str not in ("LEFT", "RIGHT"):
            look_str = "RIGHT"
        orbit_dir_str = op.get("orbit_direction", "ASCENDING").upper()
        if orbit_dir_str not in ("ASCENDING", "DESCENDING"):
            orbit_dir_str = "ASCENDING"
        sat_str = m.get("satellite", "S1A").upper()
        pol_str = m.get("polarization", "HH").upper()

        return cls(
            satellite=Satellite(sat_str) if sat_str in [s.value for s in Satellite] else Satellite.S1A,
            sensor_mode=SensorMode.SM,
            product_type=m.get("data_type", "SLC"),
            polarization=pol_str,
            orbit_number=int(m.get("absolute_orbit_number", 0) or 0),
            orbit_direction=OrbitDirection(orbit_dir_str),
            look_direction=LookDirection(look_str),
            sensing_start=parse_dt(sensing_start_str),
            sensing_stop=parse_dt(sensing_stop_str),
            image=image_params,
            radar=radar_params,
            doppler=doppler_params,
            orbit=orbit_params,
            corners=corners,
        )

    def to_v2_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "satellite": self.satellite.value,
            "sensor_mode": self.sensor_mode.value,
            "product_type": self.product_type,
            "polarization": self.polarization,
            "orbit_number": self.orbit_number,
            "orbit_direction": self.orbit_direction.value,
            "look_direction": self.look_direction.value,
            "sensing_start": self.sensing_start.isoformat(),
            "sensing_stop": self.sensing_stop.isoformat(),
            "image": {
                "rows": self.image.rows,
                "cols": self.image.cols,
                "dtype": self.image.dtype,
            }
            if self.image
            else {},
            "radar": {
                "wavelength_m": self.radar.wavelength_m,
                "center_frequency_hz": self.radar.center_frequency_hz,
                "prf_hz": self.radar.prf_hz,
                "range_pixel_spacing_m": self.radar.range_pixel_spacing_m,
            }
            if self.radar
            else {},
            "doppler": {
                "source": self.doppler.source.value,
                "centroid_poly_hz": self.doppler.centroid_poly_hz,
            }
            if self.doppler
            else {},
        }
