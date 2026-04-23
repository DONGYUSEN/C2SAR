# c2sar/io/orbit_download.py
"""Sentinel-1 轨道文件下载 — 多源 fallback + LRU 缓存。"""

from __future__ import annotations

import hashlib
import re
import urllib.request
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Optional

try:
    import sentineleof

    SENTINELEOF_AVAILABLE = True
except ImportError:
    SENTINELEOF_AVAILABLE = False


class SentinelOrbitDownloader:
    SOURCE_URLS = {
        "asf_poeorb": "https://s1qc.asf.alaska.edu/aux_poeorb/",
        "asf_resorb": "https://s1qc.asf.alaska.edu/aux_resorb/",
    }

    S1_NAME_RE = re.compile(
        r"^(S1[AB])_IW_SLC__[0-9A-Z]{4}_(\d{8}T\d{6})_(\d{8}T\d{6})_"
        r"\d{6}_[0-9A-F]{6}_[0-9A-F]{4}$"
    )

    def __init__(self, cache_dir: Path | None = None):
        self.cache_dir = cache_dir or (Path.home() / ".c2sar" / "orbit_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._init_cache_db()

    def _init_cache_db(self):
        try:
            from c2sar.io.cache import C2SARCache

            self._cache = C2SARCache()
        except ImportError:
            self._cache = None

    def get_orbit(
        self,
        safe_path: str | datetime,
        orbit_type: Literal["POEORB", "RESORB", "auto"] = "auto",
        sources: list[str] | None = None,
    ) -> Path:
        if isinstance(safe_path, datetime):
            orbit_id = self._orbit_id_from_datetime(safe_path, orbit_type)
        else:
            orbit_id, _ = self._orbit_url_from_safe(safe_path, orbit_type)
        cached = self._cache.find_orbit(orbit_id) if self._cache else None
        if cached and Path(cached["file_path"]).exists():
            return Path(cached["file_path"])
        if isinstance(safe_path, datetime):
            raise RuntimeError(f"Cannot download orbit from datetime without SAFE file")
        return self._fetch_from_asf(safe_path, orbit_type)

    def _orbit_id_from_datetime(self, dt: datetime, orbit_type: str) -> str:
        start = dt.strftime("%Y%m%dT%H%M%S")
        stop = (dt + timedelta(hours=24)).strftime("%Y%m%dT%H%M%S")
        return f"S1A_OPER_AUX_{orbit_type}_OPOD_{start}_{stop}.EOF"

    def _orbit_url_from_safe(
        self,
        safe_path: str,
        orbit_type: str = "POEORB",
    ) -> tuple[str, str]:
        name = Path(safe_path).name
        if name.upper().endswith(".SAFE"):
            name = name[:-5]
        m = self.S1_NAME_RE.search(name)
        if not m:
            raise ValueError(f"Cannot parse SAFE name: {safe_path}")
        mission = m.group(1)
        start_time_str = m.group(2)
        start_time = datetime.strptime(start_time_str, "%Y%m%dT%H%M%S")
        orbit_id = self._orbit_id_from_datetime(start_time, orbit_type)
        source_key = "asf_poeorb" if orbit_type == "POEORB" else "asf_resorb"
        url = f"{self.SOURCE_URLS[source_key]}{orbit_id}"
        return orbit_id, url

    def _fetch_from_asf(self, safe_path: str, orbit_type: str = "POEORB") -> Path:
        orbit_id, url = self._orbit_url_from_safe(safe_path, orbit_type)
        return self._download_and_cache(url, orbit_id)

    def _download_and_cache(self, url: str, filename: str) -> Path:
        local_path = self.cache_dir / filename
        if local_path.exists():
            return local_path
        try:
            urllib.request.urlretrieve(url, local_path)
        except urllib.error.URLError as e:
            raise RuntimeError(f"Failed to download {url}: {e}")
        sha256_hash = self._sha256(local_path)
        if self._cache:
            self._cache.register_orbit(
                orbit_id=filename,
                safe_name="",
                file_path=str(local_path),
                sha256_hash=sha256_hash,
                orbit_type="POEORB" if "POEORB" in filename else "RESORB",
            )
        return local_path

    def _sha256(self, path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def _fetch_from_sentineleof(self, safe_path: str) -> Path | None:
        if not SENTINELEOF_AVAILABLE:
            return None
        orbit_path = sentineleof.download(safe_path, str(self.cache_dir))
        return Path(orbit_path)
