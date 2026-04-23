# c2sar/core/constants.py
"""物理与几何常数 — WGS84, 光速, 大气参数等。"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# WGS84 椭球参数
# ---------------------------------------------------------------------------
WGS84_MAJOR_SEMI_AXIS = 6378137.0  # meters (a)
WGS84_MAJOR_SEMI_AXIS_F = 298.257223563  # inverse flattening (1/f)
WGS84_ECCENTRICITY_SQUARED = 6.69437999014e-3  # e² = f(2-f)
WGS84_ECCENTRICITY = 8.1819190842622e-2  # e
WGS84_FIRST_ECCENTRICITY_SQUARED = WGS84_ECCENTRICITY_SQUARED

# 地球自转角速度 (rad/s)
EARTH_ANGULAR_VELOCITY = 7.292115e-5  # rad/s (ω)

# 地球质量乘积 (GM) — 用于轨道传播
EARTH_GM = 3.986004418e14  # m³/s² (GM)

# ---------------------------------------------------------------------------
# 物理常数
# ---------------------------------------------------------------------------
SPEED_OF_LIGHT = 299792458.0  # m/s (c)

# 真空介电常数
VACUUM_PERMITTIVITY = 8.8541878128e-12  # F/m (ε₀)

# 真空磁导率
VACUUM_PERMEABILITY = 1.25663706212e-6  # H/m (μ₀)

# 万有引力常数 (CODATA 2018)
GRAVITATIONAL_CONSTANT = 6.67430e-11  # m³/(kg·s²) (G)

# 标准重力加速度 (m/s²)
STANDARD_GRAVITY = 9.80665  # m/s² (g₀)

# ---------------------------------------------------------------------------
# 大气参数 (标准大气)
# ---------------------------------------------------------------------------
# 对流层顶高度 (m)
TROPOPAUSE_HEIGHT = 85000.0  # m (≈ 18 km at mid-latitudes, varies)

# 标准大气压 (Pa)
STANDARD_ATMOSPHERIC_PRESSURE = 101325.0  # Pa

# 标准海平面温度 (K)
STANDARD_TEMPERATURE_SEA_LEVEL = 288.15  # K (15°C)

# 干燥空气气体常数 (J/(kg·K))
DRY_AIR_GAS_CONSTANT = 287.058  # J/(kg·K) (R_d)

# 干空气定压比热容 (J/(kg·K))
DRY_AIR_SPECIFIC_HEAT_AT_CONSTANT_PRESSURE = 1004.0  # J/(kg·K) (c_p)

# 干空气定容比热容比 (γ = c_p / c_v)
DRY_AIR_GAMMA = 1.4

# 水汽气体常数 (J/(kg·K))
WATER_VAPOR_GAS_CONSTANT = 461.495  # J/(kg·K) (R_v)

# ---------------------------------------------------------------------------
# 电离层与无线电
# ---------------------------------------------------------------------------
# 电子电荷 (C)
ELECTRON_CHARGE = 1.602176634e-19  # C (e)

# 电子质量 (kg)
ELECTRON_MASS = 9.1093837015e-31  # kg (m_e)

# 电子荷质比 (C/kg)
ELECTRON_CHARGE_TO_MASS = -1.758820012e11  # C/kg (e/m_e)

# 电子密度 (TEC 单位: 10^16 el/m³ ≈ 1 TECU)
# 典型值: 10^17 - 10^18 el/m³ (白天), 10^16 - 10^17 (夜间)
DEFAULT_TEC = 1e17  # el/m³ — 默认电子密度

# 4610 MHz 时 1 TECU 的相位延迟 (mm)
TECU_TO_PHASE_DELAY_4610_MHZ = 0.0968  # mm

# 常数用于计算等离子体频率 (f_p ∝ √N_e)
PLASMA_FREQUENCY_CONSTANT = 8980.0  # f_p(Hz) = CONST × √N_e(m^-3)

# ---------------------------------------------------------------------------
# SAR 特定参数
# ---------------------------------------------------------------------------
# 典型星载 SAR 轨道高度 (m)
TYPICAL_SAR_ORBIT_ALTITUDE = 7.5e5  # m (~ 750 km, e.g., Sentinel-1)

# 典型星载 SAR 轨道周期 (s)
TYPICAL_SAR_ORBIT_PERIOD = 6000.0  # s (~ 100 min, LEO)

# c/2 — 用于距离分辨率换算 (m)
HALF_SPEED_OF_LIGHT = SPEED_OF_LIGHT / 2.0  # m/s

# L波段中心频率 (Hz) — 用于大气相位屏
L_BAND_CENTER_FREQUENCY = 1.257e9  # Hz (≈ 24 cm)

# C波段中心频率 (Hz) — Sentinel-1
C_BAND_CENTER_FREQUENCY = 5.405e9  # Hz (≈ 5.55 cm)

# X波段中心频率 (Hz)
X_BAND_CENTER_FREQUENCY = 9.650e9  # Hz (≈ 3.1 cm)

# ---------------------------------------------------------------------------
# 干涉测量
# ---------------------------------------------------------------------------
# SIGMA-0 阈值 — 低于此值的点被认为是噪声/无效
DEFAULT_SIGMA0_THRESHOLD = -25.0  # dB

# 相干性阈值 — 用于掩膜
DEFAULT_COHERENCE_THRESHOLD = 0.1

# 多视视数默认值 (range × azimuth)
DEFAULT_MULTILOOK_FACTOR_RG = 5
DEFAULT_MULTILOOK_FACTOR_AZ = 11

# ---------------------------------------------------------------------------
# 数值容差
# ---------------------------------------------------------------------------
# 角度容差 (度)
ANGLE_TOLERANCE_DEG = 1e-8

# 距离容差 (m)
DISTANCE_TOLERANCE_M = 1e-6

# 时间容差 (s)
TIME_TOLERANCE_S = 1e-9
