# c2sar/interferometry/__init__.py
"""Interferometry subpackage — ISCE3-aligned interferogram processing."""

from c2sar.interferometry.processor import InterferogramProcessor, read_slc_gdal

__all__ = ["InterferogramProcessor", "read_slc_gdal"]
