# c2sar/io/aoi.py
"""AOI 裁剪工具 — 在 Pipeline 早期裁剪，节省计算和存储。"""

from __future__ import annotations

from pathlib import Path

GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False


class AOICropper:
    def crop_before_registration(
        self,
        master_slc: str,
        aoi_bbox: tuple[float, float, float, float],
        output_dir: Path,
    ) -> dict[str, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        base = Path(master_slc).stem
        vrt_out = output_dir / f"{base}_aoi.vrt"
        self.crop_by_bbox(master_slc, str(vrt_out), aoi_bbox, output_format="VRT")
        return {"slc_vrt_path": vrt_out}

    def crop_by_bbox(
        self,
        input_file: str,
        output_file: str,
        aoi_bbox: tuple[float, float, float, float],
        output_format: str = "VRT",
    ) -> None:
        if not GDAL_AVAILABLE:
            raise ImportError("GDAL not available")
        xmin, ymin, xmax, ymax = aoi_bbox
        if output_format.upper() == "VRT":
            gdal.BuildVRT(
                output_file,
                [input_file],
                outputBounds=(xmin, ymin, xmax, ymax),
            )
        else:
            gdal.Translate(
                output_file,
                input_file,
                projWin=(xmin, ymax, xmax, ymin),
                format=output_format,
            )

    def _get_geo_transform_and_bbox(self, ds) -> tuple:
        if not GDAL_AVAILABLE:
            raise ImportError("GDAL not available")
        gt = ds.GetGeoTransform()
        rb = ds.GetRasterBand(1)
        return gt, (rb.XSize, rb.YSize)
