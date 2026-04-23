# c2sar/io/dem_manager.py
"""DEM 自动下载、缓存、VRT 镶嵌管理。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

GDAL_AVAILABLE = True
try:
    from osgeo import gdal
except ImportError:
    GDAL_AVAILABLE = False

try:
    import urllib.request
    import urllib.error
except ImportError:
    urllib = None


class DEMSource(Enum):
    COPERNICUS_30m = "copernicus_30m"
    SRTM_30m = "srtm_30m"
    SRTM_90m = "srtm_90m"
    AW3D30 = "aw3d30"


@dataclass
class DEMTile:
    tile_id: str
    source: DEMSource
    file_path: Path
    vrt_path: Path | None
    bytes_size: int
    md5_hash: str | None
    last_accessed: float


class DEMCacheDB:
    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (Path.home() / ".c2sar" / "dem_cache" / "cache.db")
        self._db_available = True
        try:
            self._init_db()
        except ImportError:
            self._db_available = False

    def _init_db(self):
        import sqlite3

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dem_tiles (
                tile_id TEXT, source TEXT, file_path TEXT,
                vrt_path TEXT, bytes_size INTEGER, md5_hash TEXT,
                last_accessed REAL,
                PRIMARY KEY(tile_id, source))
        """)
        conn.commit()
        conn.close()

    def register_tile(self, tile: DEMTile) -> None:
        if not self._db_available:
            return
        import sqlite3

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT OR REPLACE INTO dem_tiles
            (tile_id, source, file_path, vrt_path, bytes_size, md5_hash, last_accessed)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (
                tile.tile_id,
                tile.source.value,
                str(tile.file_path),
                str(tile.vrt_path) if tile.vrt_path else None,
                tile.bytes_size,
                tile.md5_hash,
                tile.last_accessed,
            ),
        )
        conn.commit()
        conn.close()

    def find_tile(self, tile_id: str, source: DEMSource) -> DEMTile | None:
        if not self._db_available:
            return None
        import sqlite3

        conn = sqlite3.connect(self.db_path)
        cur = conn.execute("SELECT * FROM dem_tiles WHERE tile_id=? AND source=?", (tile_id, source.value))
        row = cur.fetchone()
        conn.close()
        if row:
            return DEMTile(
                tile_id=row[0],
                source=DEMSource(row[1]),
                file_path=Path(row[2]),
                vrt_path=Path(row[3]) if row[3] else None,
                bytes_size=row[4],
                md5_hash=row[5],
                last_accessed=row[6],
            )
        return None

    def get_tiles_for_bbox(
        self,
        bbox: tuple[float, float, float, float],
        source: DEMSource,
    ) -> list[DEMTile]:
        tile_ids = _tiles_for_bbox(bbox, source)
        results = []
        for tid in tile_ids:
            t = self.find_tile(tid, source)
            if t:
                results.append(t)
        return results


class DEMManager:
    DEFAULT_CACHE_DIR = Path.home() / ".c2sar" / "dem_cache"

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or self.DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db = DEMCacheDB(self.cache_dir / "cache.db")

    def get_dem_for_bbox(
        self,
        bbox: tuple[float, float, float, float],
        source: DEMSource = DEMSource.COPERNICUS_30m,
        create_vrt: bool = True,
        use_cache: bool = True,
    ) -> tuple[Path, Path]:
        needed_tiles = _tiles_for_bbox(bbox, source)
        cached = []
        missing = []
        for tile_id in needed_tiles:
            t = self.db.find_tile(tile_id, source) if use_cache else None
            if t:
                cached.append(t)
            else:
                missing.append(tile_id)
        for tile_id in missing:
            self._download_tile(tile_id, source)
        all_tiles = cached + [
            DEMTile(
                tile_id=tid,
                source=source,
                file_path=self._tile_path(tid, source),
                vrt_path=None,
                bytes_size=0,
                md5_hash=None,
                last_accessed=0.0,
            )
            for tid in missing
        ]
        vrt_path = self.cache_dir / f"mosaic_{abs(hash(str(bbox))) % (2**32)}.vrt"
        if create_vrt and GDAL_AVAILABLE:
            from c2sar.io.vrt import VRTBuilder

            vb = VRTBuilder()
            vb.build_mosaic(
                [str(t.file_path) for t in all_tiles],
                str(vrt_path),
                src_nodata=-32768,
            )
        return vrt_path, vrt_path

    def _tile_path(self, tile_id: str, source: DEMSource) -> Path:
        ext = ".tif" if source == DEMSource.COPERNICUS_30m else ".hgt"
        return self.cache_dir / f"{tile_id}{ext}"

    def _download_tile(self, tile_id: str, source: DEMSource) -> Path:
        if source == DEMSource.COPERNICUS_30m:
            return self._download_copernicus(tile_id)
        elif source == DEMSource.SRTM_90m:
            return self._download_srtm_90(tile_id)
        raise ValueError(f"Unsupported source: {source}")

    def _download_copernicus(self, tile_id: str) -> Path:
        if urllib is None:
            raise ImportError("urllib not available")
        url = f"https://copernicus-dem-30m.s3.amazonaws.com/{tile_id}/{tile_id}_DSM.tif"
        local_path = self._tile_path(tile_id, DEMSource.COPERNICUS_30m)
        try:
            urllib.request.urlretrieve(url, local_path)
        except urllib.error.URLError as e:
            raise RuntimeError(f"Failed to download {url}: {e}")
        tile = DEMTile(
            tile_id=tile_id,
            source=DEMSource.COPERNICUS_30m,
            file_path=local_path,
            vrt_path=None,
            bytes_size=local_path.stat().st_size,
            md5_hash=None,
            last_accessed=0.0,
        )
        self.db.register_tile(tile)
        return local_path

    def _download_srtm_90(self, tile_id: str) -> Path:
        if urllib is None:
            raise ImportError("urllib not available")
        url = f"https://step.esa.int/auxdata/dem/SRTMGL3/{tile_id}.SRTMGL3.hgt.zip"
        local_path = self.cache_dir / f"{tile_id}.hgt.zip"
        try:
            urllib.request.urlretrieve(url, local_path)
        except urllib.error.URLError as e:
            raise RuntimeError(f"Failed to download {url}: {e}")
        return local_path


def _tiles_for_bbox(
    bbox: tuple[float, float, float, float],
    source: DEMSource,
) -> list[str]:
    min_lon, max_lon, min_lat, max_lat = bbox
    tiles = []
    for lat in range(int(math.floor(min_lat)), int(math.ceil(max_lat)) + 1):
        for lon in range(int(math.floor(min_lon)), int(math.ceil(max_lon)) + 1):
            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"
            tile_id = f"{ns}{abs(lat):02d}{ew}{abs(lon):03d}"
            tiles.append(tile_id)
    return tiles
