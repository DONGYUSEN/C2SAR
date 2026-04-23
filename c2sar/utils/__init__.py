# c2sar/utils/__init__.py
"""
Backward-compatibility shim: re-exports from the old utils/ package.

Existing code using ``from utils.sar_utils import ...`` or
``import utils.geosar`` will continue to work without modification.

New code should import directly from ``c2sar.core`` (orbit, coordinates,
constants, exceptions) or from the relevant sensor/geometry/... subpackages.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the old utils/ directory is on the path for direct imports
_UTILS_PARENT = Path(__file__).resolve().parent.parent  # c2sar/
_REPO_ROOT = _UTILS_PARENT.parent  # C2SAR/
_OLD_UTILS = _REPO_ROOT / "utils"

if str(_OLD_UTILS) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Re-export everything from the old utils package for wildcard imports
from utils import (
    geosar,
    sar_utils,
    sar2ll,
    ll2sar,
    mkdem,
    multilook,
    snaphu_utils,
    lt1_l1_processor,
    dj1_l1_processor,
    vrt2tif,
    test_topo_phase,
)
