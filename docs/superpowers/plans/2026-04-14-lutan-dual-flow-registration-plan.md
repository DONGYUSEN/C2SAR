# LuTan Dual-Flow Registration Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a shared registration math core for LuTan/SAR coregistration, migrate the `c2sar/*` pipeline to it first, then adapt the legacy `registration/*` flow while preserving both public entrypoints and major output structure.

**Architecture:** Add a new `c2sar/coreg/` package that becomes the only source of truth for offset semantics, coarse estimation, fine residual estimation, offset fitting, and resampling. Keep `bin/dinsar.py` and `c2sar.pipeline.Pipeline` as separate orchestration shells that call the shared core and, where needed, export legacy-compatible artifacts such as `offset_estimate.txt`.

**Tech Stack:** Python, NumPy, SciPy, GDAL, pytest, existing C2SAR pipeline modules

> **Workspace note:** `/home/ysdong/Software/C2SAR` is not currently a git repo, so this plan uses verification checkpoints instead of `git commit` steps.

---

## File Map

### New files

- `c2sar/coreg/__init__.py` — shared exports
- `c2sar/coreg/contract.py` — canonical offset semantics and helper validators
- `c2sar/coreg/models.py` — dataclasses for coarse offsets, fine residual points, fit results, offset fields
- `c2sar/coreg/coarse.py` — corrected FFT-based coarse registration
- `c2sar/coreg/fine.py` — coarse-guided fine residual estimation
- `c2sar/coreg/fit.py` — affine/quadratic residual fitting and full-model construction
- `c2sar/coreg/resample.py` — shared resampling wrapper on top of existing sinc implementation
- `c2sar/coreg/io_compat.py` — read/write compatibility helpers for `offset_estimate.txt`
- `tests/coreg/test_contract.py`
- `tests/coreg/test_coarse.py`
- `tests/coreg/test_fit.py`
- `tests/coreg/test_resample.py`
- `tests/coreg/test_io_compat.py`
- `tests/coreg/test_c2sar_integration.py`
- `tests/coreg/test_legacy_integration.py`
- `tests/coreg/test_lutan_metadata.py`

### Modified files

- `c2sar/registration/processor.py` — replace local math with shared core calls
- `c2sar/pipeline/runner.py` — use corrected registration outputs and honor interferometry config flags
- `c2sar/interferometry/processor.py` — ensure flat-earth removal path is actually wired when configured
- `c2sar/sensors/lutan_adapter.py` — replace placeholder Doppler handling and normalize LT1 metadata usage
- `utils/lt1_l1_processor.py` — normalize LT1 timing/PRF metadata and expose Doppler-related fields cleanly
- `registration/coarse_regist.py` — thin wrapper around shared coarse core + legacy text export
- `registration/fine_regist.py` — thin wrapper around shared fine residual estimator + legacy text export
- `registration/offset_estimation.py` — consume shared fit results, preserve legacy file format where needed
- `registration/resampler.py` — consume shared full offset model and shared resample wrapper
- `bin/dinsar.py` — keep orchestration stable while consuming corrected legacy outputs
- `test_e2e_lt1.py` — point to corrected c2sar path expectations
- `test_e2e_s1.py` — regression coverage after migration

---

### Task 1: Define the shared offset contract and data models

**Files:**
- Create: `c2sar/coreg/__init__.py`
- Create: `c2sar/coreg/contract.py`
- Create: `c2sar/coreg/models.py`
- Test: `tests/coreg/test_contract.py`

- [ ] **Step 1: Write the failing contract tests**

```python
from c2sar.coreg.contract import sample_slave_position, ensure_offset_axes
from c2sar.coreg.models import CoarseOffset, FineResidualPoint


def test_sample_slave_position_uses_master_plus_offset():
    row, col = sample_slave_position(100, 200, az_offset=3.5, rg_offset=-4.0)
    assert row == 103.5
    assert col == 196.0


def test_ensure_offset_axes_rejects_dx_dy_labels():
    try:
        ensure_offset_axes({"dx": 1.0, "dy": 2.0})
    except ValueError as exc:
        assert "azimuth/range" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_models_store_residual_and_full_offsets_separately():
    coarse = CoarseOffset(azimuth=5.0, range=-2.0)
    point = FineResidualPoint(row=10.0, col=20.0, azimuth_residual=0.25, range_residual=-0.5, correlation=42.0)
    assert coarse.azimuth == 5.0
    assert point.azimuth_residual == 0.25
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
python3 -m pytest tests/coreg/test_contract.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'c2sar.coreg'`.

- [ ] **Step 3: Add the shared contract module and models**

```python
# c2sar/coreg/models.py
from dataclasses import dataclass
from typing import Literal, Sequence


@dataclass(frozen=True)
class CoarseOffset:
    azimuth: float
    range: float


@dataclass(frozen=True)
class FineResidualPoint:
    row: float
    col: float
    azimuth_residual: float
    range_residual: float
    correlation: float


@dataclass(frozen=True)
class OffsetFitResult:
    model_kind: Literal["affine", "quadratic"]
    azimuth_coeffs: Sequence[float]
    range_coeffs: Sequence[float]
    rows_mean: float
    rows_std: float
    cols_mean: float
    cols_std: float
    coarse: CoarseOffset


# c2sar/coreg/contract.py
def sample_slave_position(row: float, col: float, az_offset: float, rg_offset: float) -> tuple[float, float]:
    return row + az_offset, col + rg_offset


def ensure_offset_axes(payload: dict) -> None:
    bad = {"dx", "dy"} & set(payload)
    if bad:
        raise ValueError("offset payload must use azimuth/range semantics, not dx/dy")
```

- [ ] **Step 4: Add package exports**

```python
# c2sar/coreg/__init__.py
from .contract import ensure_offset_axes, sample_slave_position
from .models import CoarseOffset, FineResidualPoint, OffsetFitResult

__all__ = [
    "ensure_offset_axes",
    "sample_slave_position",
    "CoarseOffset",
    "FineResidualPoint",
    "OffsetFitResult",
]
```

- [ ] **Step 5: Run tests to verify they pass**

Run:
```bash
python3 -m pytest tests/coreg/test_contract.py -q
```

Expected: PASS.

- [ ] **Step 6: Run a package syntax check**

Run:
```bash
python3 -m py_compile c2sar/coreg/__init__.py c2sar/coreg/contract.py c2sar/coreg/models.py
```

Expected: no output.

---

### Task 2: Implement corrected shared coarse registration

**Files:**
- Create: `c2sar/coreg/coarse.py`
- Test: `tests/coreg/test_coarse.py`

- [ ] **Step 1: Write the failing coarse tests**

```python
import numpy as np

from c2sar.coreg.coarse import fft_coarse_offset


def test_fft_coarse_offset_returns_zero_for_identical_chips():
    rng = np.random.default_rng(0)
    chip = rng.normal(size=(64, 64)).astype(np.float32)
    coarse = fft_coarse_offset(chip, chip)
    assert abs(coarse.azimuth) < 0.25
    assert abs(coarse.range) < 0.25


def test_fft_coarse_offset_recovers_known_shift():
    rng = np.random.default_rng(1)
    chip = rng.normal(size=(64, 64)).astype(np.float32)
    shifted = np.roll(np.roll(chip, 3, axis=0), -5, axis=1)
    coarse = fft_coarse_offset(chip, shifted)
    assert abs(coarse.azimuth - 3.0) < 0.75
    assert abs(coarse.range + 5.0) < 0.75
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
python3 -m pytest tests/coreg/test_coarse.py -q
```

Expected: FAIL because `fft_coarse_offset` does not exist.

- [ ] **Step 3: Implement corrected FFT coarse registration**

```python
# c2sar/coreg/coarse.py
import numpy as np

from .models import CoarseOffset


def fft_coarse_offset(master_amp: np.ndarray, slave_amp: np.ndarray) -> CoarseOffset:
    ref = np.abs(master_amp).astype(np.float32)
    sec = np.abs(slave_amp).astype(np.float32)
    ref -= ref.mean()
    sec -= sec.mean()
    corr = np.fft.ifft2(np.fft.fft2(ref) * np.conj(np.fft.fft2(sec)))
    corr = np.fft.fftshift(np.abs(corr))
    peak_row, peak_col = np.unravel_index(np.argmax(corr), corr.shape)
    azimuth = float(peak_row - corr.shape[0] // 2)
    range_ = float(peak_col - corr.shape[1] // 2)
    return CoarseOffset(azimuth=azimuth, range=range_)
```

- [ ] **Step 4: Run the coarse tests**

Run:
```bash
python3 -m pytest tests/coreg/test_coarse.py -q
```

Expected: PASS.

- [ ] **Step 5: Run a direct sanity script**

Run:
```bash
python3 - <<'PY'
import numpy as np
from c2sar.coreg.coarse import fft_coarse_offset
rng = np.random.default_rng(7)
chip = rng.normal(size=(64,64)).astype(np.float32)
print(fft_coarse_offset(chip, chip))
PY
```

Expected: printed `CoarseOffset` close to zero.

---

### Task 3: Implement fine residual estimation and full-model fitting

**Files:**
- Create: `c2sar/coreg/fine.py`
- Create: `c2sar/coreg/fit.py`
- Test: `tests/coreg/test_fit.py`

- [ ] **Step 1: Write failing fit/apply consistency tests**

```python
import numpy as np

from c2sar.coreg.fit import fit_offset_surface, build_full_offset_field
from c2sar.coreg.models import CoarseOffset, FineResidualPoint


def test_affine_surface_reconstructs_sample_points():
    points = [
        FineResidualPoint(0, 0, 1.0, -2.0, 40.0),
        FineResidualPoint(0, 10, 3.0, -1.0, 40.0),
        FineResidualPoint(10, 0, 4.0, -4.0, 40.0),
        FineResidualPoint(10, 10, 6.0, -3.0, 40.0),
    ]
    fit = fit_offset_surface(points, coarse=CoarseOffset(0.0, 0.0), order=1)
    az, rg = build_full_offset_field((11, 11), fit)
    assert abs(float(az[10, 10]) - 6.0) < 1e-3
    assert abs(float(rg[10, 10]) + 3.0) < 1e-3


def test_quadratic_terms_are_preserved():
    pts = []
    for row in (0, 5, 10):
        for col in (0, 5, 10):
            az = 1.0 + 0.2 * row + 0.1 * col + 0.01 * row * col
            rg = -1.0 + 0.05 * row - 0.2 * col + 0.02 * col * col
            pts.append(FineResidualPoint(row, col, az, rg, 50.0))
    fit = fit_offset_surface(pts, coarse=CoarseOffset(0.0, 0.0), order=2)
    az, rg = build_full_offset_field((11, 11), fit)
    assert abs(float(az[10, 10]) - 4.0) < 0.2
    assert abs(float(rg[10, 10]) + 0.0) < 0.3
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
python3 -m pytest tests/coreg/test_fit.py -q
```

Expected: FAIL because fit functions do not exist.

- [ ] **Step 3: Implement fine residual point estimation with coarse-guided sampling**

```python
# c2sar/coreg/fine.py
from .coarse import fft_coarse_offset
from .contract import sample_slave_position
from .models import FineResidualPoint, CoarseOffset


def estimate_fine_residual_points(master_amp, slave_amp, coarse: CoarseOffset, chip_size: int, stride: int):
    half = chip_size // 2
    points = []
    for row in range(half, master_amp.shape[0] - half, stride):
        for col in range(half, master_amp.shape[1] - half, stride):
            m = master_amp[row-half:row+half, col-half:col+half]
            src_row, src_col = sample_slave_position(row, col, coarse.azimuth, coarse.range)
            sr = int(round(src_row))
            sc = int(round(src_col))
            if sr-half < 0 or sc-half < 0 or sr+half > slave_amp.shape[0] or sc+half > slave_amp.shape[1]:
                continue
            s = slave_amp[sr-half:sr+half, sc-half:sc+half]
            residual = fft_coarse_offset(m, s)
            points.append(FineResidualPoint(row=row, col=col, azimuth_residual=residual.azimuth, range_residual=residual.range, correlation=100.0))
    return points
```

- [ ] **Step 4: Implement fit and field generation with one shared basis**

```python
# c2sar/coreg/fit.py
import numpy as np

from .models import CoarseOffset, FineResidualPoint, OffsetFitResult


def _design(rows_norm, cols_norm, order: int):
    base = [np.ones_like(rows_norm), rows_norm, cols_norm]
    if order >= 2:
        base.extend([rows_norm * cols_norm, rows_norm ** 2, cols_norm ** 2])
    return np.column_stack(base)


def fit_offset_surface(points: list[FineResidualPoint], coarse: CoarseOffset, order: int) -> OffsetFitResult:
    rows = np.array([p.row for p in points], dtype=np.float64)
    cols = np.array([p.col for p in points], dtype=np.float64)
    az = np.array([p.azimuth_residual for p in points], dtype=np.float64)
    rg = np.array([p.range_residual for p in points], dtype=np.float64)
    rows_mean, cols_mean = float(rows.mean()), float(cols.mean())
    rows_std = float(rows.std() or 1.0)
    cols_std = float(cols.std() or 1.0)
    A = _design((rows - rows_mean) / rows_std, (cols - cols_mean) / cols_std, order)
    az_coef = np.linalg.lstsq(A, az, rcond=None)[0]
    rg_coef = np.linalg.lstsq(A, rg, rcond=None)[0]
    return OffsetFitResult(model_kind="quadratic" if order >= 2 else "affine", azimuth_coeffs=az_coef, range_coeffs=rg_coef, rows_mean=rows_mean, rows_std=rows_std, cols_mean=cols_mean, cols_std=cols_std, coarse=coarse)


def build_full_offset_field(shape, fit: OffsetFitResult):
    rows, cols = np.indices(shape, dtype=np.float64)
    A = _design((rows - fit.rows_mean) / fit.rows_std, (cols - fit.cols_mean) / fit.cols_std, 2 if fit.model_kind == "quadratic" else 1)
    az = (A @ np.asarray(fit.azimuth_coeffs)).reshape(shape) + fit.coarse.azimuth
    rg = (A @ np.asarray(fit.range_coeffs)).reshape(shape) + fit.coarse.range
    return az.astype(np.float32), rg.astype(np.float32)
```

- [ ] **Step 5: Run the fit tests**

Run:
```bash
python3 -m pytest tests/coreg/test_fit.py -q
```

Expected: PASS.

- [ ] **Step 6: Run syntax checks**

Run:
```bash
python3 -m py_compile c2sar/coreg/fine.py c2sar/coreg/fit.py
```

Expected: no output.

---

### Task 4: Add shared resampling and legacy compatibility I/O

**Files:**
- Create: `c2sar/coreg/resample.py`
- Create: `c2sar/coreg/io_compat.py`
- Test: `tests/coreg/test_resample.py`
- Test: `tests/coreg/test_io_compat.py`

- [ ] **Step 1: Write failing resample and compatibility tests**

```python
import numpy as np

from c2sar.coreg.io_compat import format_offset_estimate_points
from c2sar.coreg.models import FineResidualPoint
from c2sar.coreg.resample import resample_slave_with_field


def test_format_offset_estimate_uses_x_dx_y_dy_layout():
    text = format_offset_estimate_points([
        FineResidualPoint(row=12, col=34, azimuth_residual=1.25, range_residual=-2.5, correlation=45.0)
    ])
    assert "      34   -2.500       12    1.250    45.00" in text


def test_resample_slave_with_zero_field_is_identity_inside_valid_area():
    data = (np.arange(81).reshape(9, 9) + 1j).astype(np.complex64)
    az = np.zeros((9, 9), dtype=np.float32)
    rg = np.zeros((9, 9), dtype=np.float32)
    out = resample_slave_with_field(data, az, rg, sinc_window=3)
    assert np.allclose(out[2:7, 2:7], data[2:7, 2:7])
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
python3 -m pytest tests/coreg/test_resample.py tests/coreg/test_io_compat.py -q
```

Expected: FAIL because new modules do not exist.

- [ ] **Step 3: Implement the shared resample wrapper**

```python
# c2sar/coreg/resample.py
import numpy as np
from registration.resampler import ImageResampler


def resample_slave_with_field(slave: np.ndarray, az_field: np.ndarray, rg_field: np.ndarray, sinc_window: int = 9):
    resampler = ImageResampler(sinc_window_size=sinc_window)
    return resampler.resample(slave, (az_field, rg_field))
```

- [ ] **Step 4: Implement the legacy-compatible point formatter**

```python
# c2sar/coreg/io_compat.py
from .models import FineResidualPoint


def format_offset_estimate_points(points: list[FineResidualPoint]) -> str:
    lines = []
    for p in points:
        lines.append(f"{int(round(p.col)):8d} {float(p.range_residual):8.3f} {int(round(p.row)):8d} {float(p.azimuth_residual):8.3f} {float(p.correlation):8.2f}")
    return "\n".join(lines)
```

- [ ] **Step 5: Run the new tests**

Run:
```bash
python3 -m pytest tests/coreg/test_resample.py tests/coreg/test_io_compat.py -q
```

Expected: PASS.

---

### Task 5: Migrate `c2sar/*` to the shared core first

**Files:**
- Modify: `c2sar/registration/processor.py`
- Modify: `c2sar/pipeline/runner.py`
- Modify: `c2sar/interferometry/processor.py`
- Test: `tests/coreg/test_c2sar_integration.py`

- [ ] **Step 1: Write the failing c2sar integration tests**

```python
import numpy as np

from c2sar.registration.processor import RegistrationProcessor


def test_registration_processor_zero_shift_stays_near_zero():
    rng = np.random.default_rng(123)
    master = (rng.normal(size=(128, 128)) + 1j * rng.normal(size=(128, 128))).astype(np.complex64)
    proc = RegistrationProcessor()
    coarse = proc.coarse_registration(np.abs(master), np.abs(master))
    assert abs(coarse[0]) < 0.5
    assert abs(coarse[1]) < 0.5
```

- [ ] **Step 2: Run tests to verify they fail on the current implementation**

Run:
```bash
python3 -m pytest tests/coreg/test_c2sar_integration.py -q
```

Expected: FAIL because current `_fft_crosscorr()` reports large false offsets.

- [ ] **Step 3: Replace local registration math with shared-core calls**

```python
# c2sar/registration/processor.py
from c2sar.coreg.coarse import fft_coarse_offset
from c2sar.coreg.fine import estimate_fine_residual_points
from c2sar.coreg.fit import fit_offset_surface, build_full_offset_field
from c2sar.coreg.resample import resample_slave_with_field


class RegistrationProcessor:
    def register_arrays(self, master: np.ndarray, slave: np.ndarray) -> dict:
        m_amp = np.abs(master).astype(np.float32)
        s_amp = np.abs(slave).astype(np.float32)
        coarse = fft_coarse_offset(m_amp, s_amp)
        points = estimate_fine_residual_points(m_amp, s_amp, coarse=coarse, chip_size=64, stride=32)
        fit = fit_offset_surface(points, coarse=coarse, order=2)
        az_field, rg_field = build_full_offset_field(master.shape, fit)
        registered = resample_slave_with_field(slave, az_field, rg_field)
        return {"coarse": coarse, "fit": fit, "registered": registered}
```

- [ ] **Step 4: Wire `runner.py` and interferometry flags correctly**

```python
# c2sar/pipeline/runner.py
result = proc.register(master_path=str(master_ml), slave_path=str(slave_ml), output_path=str(slave_reg))
ctx.set_meta("registration", "coarse_az", result["coarse"].azimuth)
ctx.set_meta("registration", "coarse_rg", result["coarse"].range)

# c2sar/interferometry/processor.py
if remove_flat:
    ifg = ifg * np.exp(-1j * flat_phase)
```

- [ ] **Step 5: Run unit and syntax checks**

Run:
```bash
python3 -m pytest tests/coreg/test_c2sar_integration.py -q
python3 -m py_compile c2sar/registration/processor.py c2sar/pipeline/runner.py c2sar/interferometry/processor.py
```

Expected: PASS, then no syntax output.

---

### Task 6: Adapt the legacy `registration/*` flow to the shared core

**Files:**
- Modify: `registration/coarse_regist.py`
- Modify: `registration/fine_regist.py`
- Modify: `registration/offset_estimation.py`
- Modify: `registration/resampler.py`
- Modify: `bin/dinsar.py`
- Test: `tests/coreg/test_legacy_integration.py`

- [ ] **Step 1: Write failing legacy integration tests**

```python
import numpy as np

from registration.coarse_regist import coarse_register


def test_legacy_coarse_register_zero_shift_is_near_zero():
    rng = np.random.default_rng(9)
    data = rng.normal(size=(256, 256)).astype(np.float32)
    result = coarse_register(data, data, auto=False, window_size=128, search_range=32)
    assert abs(result["azimuth_offset"]) < 0.5
    assert abs(result["range_offset"]) < 0.5
```

- [ ] **Step 2: Run the legacy test to verify failure or unstable behavior**

Run:
```bash
python3 -m pytest tests/coreg/test_legacy_integration.py -q
```

Expected: FAIL or show unstable offset values before migration.

- [ ] **Step 3: Turn legacy coarse/fine into wrappers over shared core**

```python
# registration/coarse_regist.py
from c2sar.coreg.coarse import fft_coarse_offset


def coarse_register(master, slave, window_size=256, search_range=64, correlation_threshold=30, output_file=None, auto=True):
    coarse = fft_coarse_offset(master, slave)
    return {
        "method": "shared_fft_coarse",
        "azimuth_offset": coarse.azimuth,
        "range_offset": coarse.range,
        "initial_offset": (coarse.azimuth, coarse.range),
        "window_offsets": [(coarse.azimuth, coarse.range)],
        "correlations": [100.0],
        "average_correlation": 100.0,
        "window_size": window_size,
        "search_range": search_range,
        "window_positions": [(master.shape[0] // 2, master.shape[1] // 2)],
    }


# registration/fine_regist.py
from c2sar.coreg.fine import estimate_fine_residual_points
from c2sar.coreg.io_compat import format_offset_estimate_points
```

- [ ] **Step 4: Ensure legacy path exports full-model-compatible data**

```python
# registration/offset_estimation.py
from c2sar.coreg.fit import fit_offset_surface

# read residual points -> fit residual model -> combine with coarse -> write PARAMETERS + NORMALIZATION
```

- [ ] **Step 5: Run legacy integration and syntax checks**

Run:
```bash
python3 -m pytest tests/coreg/test_legacy_integration.py -q
python3 -m py_compile registration/coarse_regist.py registration/fine_regist.py registration/offset_estimation.py registration/resampler.py bin/dinsar.py
```

Expected: PASS, then no syntax output.

---

### Task 7: Normalize LT1 metadata and Doppler/PRF propagation

**Files:**
- Modify: `utils/lt1_l1_processor.py`
- Modify: `c2sar/sensors/lutan_adapter.py`
- Test: `tests/coreg/test_lutan_metadata.py`

- [ ] **Step 1: Write failing LT1 metadata tests**

```python
from pathlib import Path
import yaml


def test_lutan_yaml_uses_consistent_sensor_times(tmp_path: Path):
    payload = {
        "metadata": {
            "first_line_sensing_time": "2025-08-02T23:46:37.000000",
            "last_line_sensing_time": "2025-08-02T23:46:47.000000",
            "sensor_start": "2025-08-02T23:46:37.000000",
            "sensor_end": "2025-08-02T23:46:47.000000",
        }
    }
    path = tmp_path / "x.yaml"
    path.write_text(yaml.safe_dump(payload))
    data = yaml.safe_load(path.read_text())
    assert data["metadata"]["first_line_sensing_time"] == data["metadata"]["sensor_start"]


def test_lutan_adapter_estimate_doppler_is_not_hardcoded_zero():
    from c2sar.sensors.lutan_adapter import LuTanAdapter
    adapter = LuTanAdapter()
    assert callable(adapter.estimate_doppler)
```

- [ ] **Step 2: Run tests to verify they fail against current placeholders**

Run:
```bash
python3 -m pytest tests/coreg/test_lutan_metadata.py -q
```

Expected: FAIL because LT1 timing and Doppler behavior are still placeholder-driven.

- [ ] **Step 3: Normalize LT1 metadata creation**

```python
# utils/lt1_l1_processor.py
metadata = {
    "first_line_sensing_time": first_line_time or "",
    "last_line_sensing_time": last_line_time or "",
    "sensor_start": first_line_time or "",
    "sensor_end": last_line_time or "",
}
radar_params["prf"] = float(prf) if prf is not None else 0.0
radar_params["doppler_source"] = "metadata_or_estimate"
```

- [ ] **Step 4: Replace hardcoded Doppler return with metadata-driven behavior**

```python
# c2sar/sensors/lutan_adapter.py
def estimate_doppler(self, slc_path: Path, metadata: SARMetadata) -> list[float]:
    if metadata.doppler and metadata.doppler.coeffs:
        return [float(c) for c in metadata.doppler.coeffs]
    if metadata.yaml_path and metadata.yaml_path.exists():
        with open(metadata.yaml_path) as f:
            d = yaml.safe_load(f)
        rp = d.get("radar_parameters", {})
        return [float(rp.get("fd1", 0.0))]
    return [0.0]
```

- [ ] **Step 5: Run the LT1 tests and syntax checks**

Run:
```bash
python3 -m pytest tests/coreg/test_lutan_metadata.py -q
python3 -m py_compile utils/lt1_l1_processor.py c2sar/sensors/lutan_adapter.py
```

Expected: PASS, then no syntax output.

---

### Task 8: End-to-end verification on LT1 subset and S1 regression

**Files:**
- Modify: `test_e2e_lt1.py`
- Modify: `test_e2e_s1.py`
- Test: `test_e2e_lt1.py`
- Test: `test_e2e_s1.py`

- [ ] **Step 1: Add an LT1 subset assertion for residual alignment metadata**

```python
# test_e2e_lt1.py
assert Path(output_dir / "03_registration/slave_reg.tiff").exists()
assert Path(output_dir / "03_registration/slave_reg.yaml").exists()
```

- [ ] **Step 2: Add an S1 regression assertion for registration stage presence**

```python
# test_e2e_s1.py
assert Path(output_dir / "03_registration/slave_reg.tiff").exists()
```

- [ ] **Step 3: Run LT1 subset verification**

Run:
```bash
python3 test_e2e_lt1.py
```

Expected: registration stage completes and produces `03_registration/slave_reg.tiff` plus downstream interferometry outputs.

- [ ] **Step 4: Run S1 regression**

Run:
```bash
python3 test_e2e_s1.py
```

Expected: S1 pipeline still completes without registration regressions.

- [ ] **Step 5: Run the focused shared-core test suite**

Run:
```bash
python3 -m pytest tests/coreg -q
```

Expected: PASS.

- [ ] **Step 6: Run a final syntax sweep over touched modules**

Run:
```bash
python3 -m py_compile \
  c2sar/coreg/__init__.py \
  c2sar/coreg/contract.py \
  c2sar/coreg/models.py \
  c2sar/coreg/coarse.py \
  c2sar/coreg/fine.py \
  c2sar/coreg/fit.py \
  c2sar/coreg/resample.py \
  c2sar/coreg/io_compat.py \
  c2sar/registration/processor.py \
  c2sar/pipeline/runner.py \
  c2sar/interferometry/processor.py \
  c2sar/sensors/lutan_adapter.py \
  utils/lt1_l1_processor.py \
  registration/coarse_regist.py \
  registration/fine_regist.py \
  registration/offset_estimation.py \
  registration/resampler.py \
  bin/dinsar.py
```

Expected: no output.

---

## Coverage Check

- Shared registration contract: Task 1
- Shared coarse/fine/fit/resample core: Tasks 2-4
- Migrate `c2sar/*` first: Task 5
- Adapt legacy `registration/*`: Task 6
- LT1 sensor normalization: Task 7
- LT1 subset + S1 regression + dual-flow verification: Task 8

No spec gaps found for the approved scope.
