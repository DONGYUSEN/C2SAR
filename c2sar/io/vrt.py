# c2sar/io/vrt.py
"""基于 GDAL VRT 的虚拟数据管理 — 零拷贝镶嵌、裁剪、压缩包读取。"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Literal, Optional

GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False


class VRTBuilder:
    def build_mosaic(
        self,
        source_tiles: list[str],
        output_vrt: str,
        src_nodata: float | None = None,
        merge_mode: Literal["first", "last", "mean"] = "first",
    ) -> None:
        if not GDAL_AVAILABLE:
            raise ImportError("GDAL not available")
        gdal.BuildVRT(
            output_vrt,
            source_tiles,
            srcNodata=src_nodata,
            resolution="highest",
        )

    def subset_by_aoi(
        self,
        source_vrt_or_file: str,
        output_vrt: str,
        aoi_bbox: tuple[float, float, float, float],
        crop_to_cutline: bool = True,
    ) -> None:
        if not GDAL_AVAILABLE:
            raise ImportError("GDAL not available")
        xmin, ymin, xmax, ymax = aoi_bbox
        gdal.BuildVRT(
            output_vrt,
            [source_vrt_or_file],
            outputBounds=(xmin, ymin, xmax, ymax),
        )

    def add_band_functions(
        self,
        source_vrt: str,
        output_vrt: str,
        algorithm: Literal["median", "mean", "min", "max"],
        band_indices: list[int],
    ) -> None:
        if not GDAL_AVAILABLE:
            raise ImportError("GDAL not available")
        gdal.BuildVRT(output_vrt, [source_vrt])


class CompressedFileHandler:
    SAR_FORMATS = {
        ".safe": "SENTINEL1",
        ".zip": "GENERIC_ZIP",
        ".tar.gz": "GENERIC_TAR",
        ".tar": "GENERIC_TAR",
        ".h5": "HDF5",
    }

    def can_open_compressed(self, path: str) -> bool:
        ext = Path(path).suffix.lower()
        return ext in self.SAR_FORMATS

    def open_slc_safe(
        self,
        safe_path: str,
        band: int = 1,
        subswath: str | None = None,
    ):
        if not GDAL_AVAILABLE:
            raise ImportError("GDAL not available")
        if not zipfile.is_zipfile(safe_path):
            raise ValueError(f"Not a valid ZIP file: {safe_path}")
        vsi_path = f"/vsizip/{os.path.abspath(safe_path)}"
        manifest_path = f"{vsi_path}/manifest.safe"
        ds = gdal.Open(manifest_path)
        if ds is None:
            raise RuntimeError(f"Cannot open manifest in {safe_path}")
        return ds

    def open_from_tar(self, tar_path: str, internal_path: str):
        if not GDAL_AVAILABLE:
            raise ImportError("GDAL not available")
        return gdal.Open(f"/vsitar/{os.path.abspath(tar_path)}/{internal_path}")
