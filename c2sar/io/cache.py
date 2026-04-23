# c2sar/io/cache.py
"""统一的本地缓存管理 — DEM、Orbit、Auxiliary 数据。"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class C2SARCache:
    """统一缓存管理器。

    目录结构:
    ~/.c2sar/
        cache.db          ← SQLite 元数据库
        dem_cache/        ← DEM tiles
        orbit_cache/      ← EOF orbit files
        aux_cache/        ← 其它辅助数据
        scratch/          ← 中间处理文件
    """

    cache_root: Path = field(default_factory=lambda: Path.home() / ".c2sar")
    SCRATCH_CLEANUP_POLICY: str = "last_n_runs"
    SCRATCH_KEEP_RUNS: int = 3
    MAX_CACHE_SIZE_GB: int = 50

    def __post_init__(self):
        self.scratch_dir = self.cache_root / "scratch"
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.dem_cache_dir = self.cache_root / "dem_cache"
        self.orbit_cache_dir = self.cache_root / "orbit_cache"
        self.aux_cache_dir = self.cache_root / "aux_cache"
        self.dem_cache_dir.mkdir(exist_ok=True)
        self.orbit_cache_dir.mkdir(exist_ok=True)
        self.aux_cache_dir.mkdir(exist_ok=True)
        self._db_available = True
        try:
            self._init_db()
        except ImportError:
            self._db_available = False

    def _init_db(self):
        import sqlite3

        self.cache_db_path = self.cache_root / "cache.db"
        conn = sqlite3.connect(self.cache_db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dem_tiles (
                tile_id TEXT, source TEXT, file_path TEXT,
                vrt_path TEXT, bytes_size INTEGER, md5_hash TEXT,
                last_accessed REAL,
                PRIMARY KEY(tile_id, source))
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS orbit_files (
                orbit_id TEXT PRIMARY KEY, safe_name TEXT,
                file_path TEXT, sha256_hash TEXT,
                downloaded_at REAL, orbit_type TEXT)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS aux_files (
                aux_id TEXT PRIMARY KEY, file_path TEXT,
                bytes_size INTEGER, md5_hash TEXT,
                last_accessed REAL)
        """)
        conn.commit()
        conn.close()

    def get_scratch_path(self, job_id: str) -> Path:
        p = self.scratch_dir / job_id
        p.mkdir(exist_ok=True)
        return p

    def cleanup_scratch(self, job_id: str | None = None) -> int:
        if job_id:
            shutil.rmtree(self.scratch_dir / job_id, ignore_errors=True)
            return 0
        runs = sorted(
            [d for d in self.scratch_dir.iterdir() if d.is_dir()],
            key=lambda d: d.stat().st_mtime,
        )
        freed = 0
        for old_run in runs[: -self.SCRATCH_KEEP_RUNS]:
            size = sum(f.stat().st_size for f in old_run.rglob("*") if f.is_file())
            shutil.rmtree(old_run)
            freed += size
        return freed

    def get_cache_info(self) -> dict:
        if not self._db_available:
            return {
                "dem_tiles": 0,
                "dem_size_gb": 0.0,
                "orbit_files": 0,
                "aux_files": 0,
                "aux_size_gb": 0.0,
                "scratch_dir": str(self.scratch_dir),
            }
        import sqlite3

        conn = sqlite3.connect(self.cache_db_path)
        cur = conn.execute("SELECT COUNT(*), COALESCE(SUM(bytes_size),0) FROM dem_tiles")
        dem_count, dem_size = cur.fetchone()
        cur = conn.execute("SELECT COUNT(*) FROM orbit_files")
        orbit_count = cur.fetchone()[0]
        cur = conn.execute("SELECT COUNT(*), COALESCE(SUM(bytes_size),0) FROM aux_files")
        aux_count, aux_size = cur.fetchone()
        conn.close()
        return {
            "dem_tiles": dem_count or 0,
            "dem_size_gb": (dem_size or 0) / 1e9,
            "orbit_files": orbit_count or 0,
            "aux_files": aux_count or 0,
            "aux_size_gb": (aux_size or 0) / 1e9,
            "scratch_dir": str(self.scratch_dir),
        }

    def register_dem_tile(
        self,
        tile_id: str,
        source: str,
        file_path: str,
        vrt_path: str | None = None,
        bytes_size: int = 0,
        md5_hash: str | None = None,
    ) -> None:
        if not self._db_available:
            return
        import sqlite3

        conn = sqlite3.connect(self.cache_db_path)
        conn.execute(
            """
            INSERT OR REPLACE INTO dem_tiles
            (tile_id, source, file_path, vrt_path, bytes_size, md5_hash, last_accessed)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (tile_id, source, file_path, vrt_path, bytes_size, md5_hash, time.time()),
        )
        conn.commit()
        conn.close()

    def find_dem_tile(self, tile_id: str, source: str) -> dict | None:
        if not self._db_available:
            return None
        import sqlite3

        conn = sqlite3.connect(self.cache_db_path)
        cur = conn.execute("SELECT * FROM dem_tiles WHERE tile_id=? AND source=?", (tile_id, source))
        row = cur.fetchone()
        conn.close()
        if row:
            return {
                "tile_id": row[0],
                "source": row[1],
                "file_path": row[2],
                "vrt_path": row[3],
                "bytes_size": row[4],
                "md5_hash": row[5],
                "last_accessed": row[6],
            }
        return None

    def register_orbit(
        self, orbit_id: str, safe_name: str, file_path: str, sha256_hash: str | None = None, orbit_type: str = "POEORB"
    ) -> None:
        if not self._db_available:
            return
        import sqlite3

        conn = sqlite3.connect(self.cache_db_path)
        conn.execute(
            """
            INSERT OR REPLACE INTO orbit_files
            (orbit_id, safe_name, file_path, sha256_hash, downloaded_at, orbit_type)
            VALUES (?, ?, ?, ?, ?, ?)
        """,
            (orbit_id, safe_name, file_path, sha256_hash, time.time(), orbit_type),
        )
        conn.commit()
        conn.close()

    def find_orbit(self, orbit_id: str) -> dict | None:
        if not self._db_available:
            return None
        import sqlite3

        conn = sqlite3.connect(self.cache_db_path)
        cur = conn.execute("SELECT * FROM orbit_files WHERE orbit_id=?", (orbit_id,))
        row = cur.fetchone()
        conn.close()
        if row:
            return {
                "orbit_id": row[0],
                "safe_name": row[1],
                "file_path": row[2],
                "sha256_hash": row[3],
                "downloaded_at": row[4],
                "orbit_type": row[5],
            }
        return None

    def register_aux(self, aux_id: str, file_path: str, bytes_size: int = 0, md5_hash: str | None = None) -> None:
        if not self._db_available:
            return
        import sqlite3

        conn = sqlite3.connect(self.cache_db_path)
        conn.execute(
            """
            INSERT OR REPLACE INTO aux_files
            (aux_id, file_path, bytes_size, md5_hash, last_accessed)
            VALUES (?, ?, ?, ?, ?)
        """,
            (aux_id, file_path, bytes_size, md5_hash, time.time()),
        )
        conn.commit()
        conn.close()

    def find_aux(self, aux_id: str) -> dict | None:
        if not self._db_available:
            return None
        import sqlite3

        conn = sqlite3.connect(self.cache_db_path)
        cur = conn.execute("SELECT * FROM aux_files WHERE aux_id=?", (aux_id,))
        row = cur.fetchone()
        conn.close()
        if row:
            return {
                "aux_id": row[0],
                "file_path": row[1],
                "bytes_size": row[2],
                "md5_hash": row[3],
                "last_accessed": row[4],
            }
        return None
