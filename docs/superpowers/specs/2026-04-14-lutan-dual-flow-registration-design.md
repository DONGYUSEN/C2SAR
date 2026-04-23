# LuTan 双流程配准修复设计

> **日期**: 2026-04-14  
> **状态**: 已评审草案  
> **目标**: 保留旧流程与新流程两个入口，同时统一其内部配准数学核心，修复 LT1 配准错误与由此引发的干涉图异常。

---

## 1. 背景与目标

当前仓库中存在两套 LuTan / DInSAR 处理流程：

1. **旧流程**：`bin/dinsar.py` → `registration/*`
2. **新流程**：`c2sar.pipeline.Pipeline` → `c2sar/*`

用户要求长期保留两套流程，但接受以下兼容边界：

- 保留两套入口
- 保留主要输出目录结构与主要文件名
- 不要求维持当前错误的数值结果
- 允许内部中间实现升级

本设计的核心目标不是“同时维护两套独立配准实现”，而是：

> 建立一个共享的 registration math core，使两套流程仅保留入口与产物组织差异，不再各自维护一套偏移定义、拟合方程和重采样规则。

---

## 2. 当前问题总结

### 2.1 旧流程 `registration/*`

旧流程整体更接近传统 InSAR 流程，但存在关键链路断裂：

- `fine_regist.py` 内部计算了 `real_az` / `real_rg`，但写出的主要是 `azimuth_local` / `range_local`
- `offset_estimation.py` 后续拟合的对象与 `resampler.py` 真正需要的 full offset field 语义不完全一致
- `fine_regist.py` 中 master/slave window 的 coarse-guided 抽样参考系存在歧义
- 因此问题更接近 **residual offset 与 full offset 混用**，而不是单纯多项式拟合公式错误

### 2.2 新流程 `c2sar/*`

新流程当前问题更严重，属于数学和约定层面的不一致：

- `_fft_crosscorr()` 的零频中心处理错误，导致 identical chip 也可能返回大偏移
- coarse registration 的返回 `(dx, dy)` 与上层 `(azimuth, range)` 命名/消费存在错位风险
- `fit_polynomial()` 与 `generate_offset_grid()` 的坐标基底不一致
- 拟合过程中包含的二次项在应用阶段被丢弃
- fine offset estimation 未正确利用 coarse offset 引导 slave chip 搜索

因此新流程需要视为 **方程定义、拟合、应用三者同时修正**。

### 2.3 传感器层问题

LT1 ingest / adapter 中还存在与配准质量相关的上游问题：

- PRF 仅被解析和记录，未形成明确的 PRF/DC 归一化处理步骤
- Doppler/DC 当前基本等价于未正确进入 LT1 配准路径
- YAML 中时间字段存在不一致风险（如 `first_line_sensing_time` 与实际 scene 时间不一致）

这些问题不应散落在 registration 数学实现中，而应在 sensor adapter / metadata normalization 层处理。

---

## 3. 设计原则

### 3.1 总原则

1. **双入口保留，数学内核统一**
2. **先修正 offset contract，再修正各模块实现**
3. **先证明 registration 正确，再验证 interferogram 改善**
4. **传感器特定逻辑与配准数学逻辑分层**

### 3.2 非目标

本轮不追求：

- 删除任一流程
- 保持旧错误结果兼容
- 一次性重构全部 geometry / baseline / unwrap 模块
- 在未修正 registration contract 前直接“调参数碰运气”

---

## 4. 统一 registration contract

这是整个改造的地基。

### 4.1 坐标与方向约定

- `row` = azimuth
- `col` = range
- `az_offset` = 在 master 网格某点处，应沿 azimuth 方向去 slave 采样的位移
- `rg_offset` = 在 master 网格某点处，应沿 range 方向去 slave 采样的位移

统一采样定义：

```text
给定 master 网格点 (row, col)
slave 采样点 = (row + az_offset(row, col), col + rg_offset(row, col))
```

### 4.2 四类对象

1. **CoarseOffset**
   - 全局常数偏移 `(azimuth, range)`

2. **FineResidualPoint**
   - 在给定 grid point 上估计到的局部 residual
   - 字段：`row`, `col`, `azimuth_residual`, `range_residual`, `correlation`

3. **FullOffsetModel**
   - `coarse_constant + fitted_residual_surface`
   - 是最终给 resampler 使用的完整偏移模型

4. **OffsetField**
   - 在整幅图上离散化后的 `(az_field, rg_field)`

### 4.3 必须禁止的语义混淆

- residual 当 full offset 用
- dx/dy 与 az/range 互换
- fit 方程与 apply 方程基底不同
- coarse offset 仅用于日志，不参与 full model 构建

---

## 5. 目标文件结构

新增共享核心目录：

```text
c2sar/coreg/
├── contract.py
├── models.py
├── coarse.py
├── fine.py
├── fit.py
├── resample.py
└── io_compat.py
```

### 5.1 文件职责

#### `contract.py`
- 定义 offset 语义、坐标方向、采样规则
- 作为两套流程的唯一语义来源

#### `models.py`
- 定义：
  - `CoarseOffset`
  - `FineResidualPoint`
  - `OffsetFitResult`
  - `OffsetField`

#### `coarse.py`
- 实现共享 coarse registration
- 修复 FFT correlation 零频中心与符号约定
- 输出稳定的 `(azimuth, range)`

#### `fine.py`
- 实现 coarse-guided fine registration
- 明确 master/slave 窗口采样关系
- 仅输出 residual points，不输出混合语义

#### `fit.py`
- 拟合 residual surface
- 明确 affine / quadratic 模型
- 保证 fit basis 与 apply basis 完全同构
- 负责将 coarse 常数项与 residual surface 合成为 full model

#### `resample.py`
- 从 full offset model 或 offset field 执行 slave 重采样
- 不允许自行推断 offset 语义

#### `io_compat.py`
- 兼容读写旧 `offset_estimate.txt`
- 在需要时导出 legacy-friendly 格式

---

## 6. 两套流程如何接入共享核心

### 6.1 旧流程 `registration/*`

保留：

- `bin/dinsar.py`
- `registration/coarse_regist.py`
- `registration/fine_regist.py`
- `registration/offset_estimation.py`
- `registration/resampler.py`

但其角色调整为：

- 参数解析层
- 兼容入口层
- 旧格式导出层
- 对共享核心的适配层

也就是说：

> 旧流程保留对外接口，不再保留独立数学真相源。

### 6.2 新流程 `c2sar/*`

保留：

- `c2sar/pipeline/runner.py`
- `c2sar/registration/processor.py`
- `c2sar/interferometry/processor.py`

但 `c2sar/registration/processor.py` 中当前自带的：

- `_fft_crosscorr`
- `fit_polynomial`
- `generate_offset_grid`
- 局部 coarse/fine 逻辑

都将被共享核心替换或薄包装。

目标是：

- pipeline stage 不变
- stage 输出路径不变
- registration 数学只保留一份实现

---

## 7. 迁移顺序

### Phase 1：先定义 contract

先冻结：

- coarse offset 定义
- fine residual 定义
- full offset model 定义
- resampler 采样方向定义

在 contract 未固定前，不进入大规模修补。

### Phase 2：先替换新流程 `c2sar/*`

原因：

- 当前 LT1 验证主要使用这条路径
- 当前这条路径问题最严重
- 修复收益最高

目标：

- 让 `c2sar.pipeline.Pipeline` 先达到“数学正确”

### Phase 3：旧流程改为调用共享核心

目标：

- `bin/dinsar.py` 继续可用
- legacy 输出继续可读
- 内部数学与新流程收敛

### Phase 4：双流程一致性验证

在相同输入、相同 subset、相同参数下比较：

- coarse offset
- fine residual RMS
- fitted offset field
- resampled slave 残余 shift
- interferogram 质量指标

要求是 **数值合理接近**，而不是逐字节完全一致。

---

## 8. LT1 专项设计

### 8.1 放置位置

LT1 的 PRF / Doppler / metadata normalization 应该放在：

- `c2sar/sensors/lutan_adapter.py`
- `utils/lt1_l1_processor.py`
- 或未来统一的 sensor metadata normalization 层

不应散落在 coarse/fine/fit/resample 模块中。

### 8.2 本轮至少完成的事项

1. 校正 LT1 sensing time 元数据一致性
2. 明确 PRF 来源与传播路径
3. 给 DC / Doppler 留出真实估计接口，而不是固定为 0
4. 保证 master/slave YAML 时间、轨道、像元间距字段不串台

### 8.3 本轮不强制完成的事项

- LT1 专用高阶 Doppler 建模
- 更复杂的 burst-aware / segment-aware 配准模型
- 基于 ESD 的 LT1 残余 azimuth 校正（如数据本身不支持）

---

## 9. 验证策略

验证按四层进行。

### 9.1 Layer A：单元数学验证

用合成数据验证：

- zero shift
- constant shift
- affine shift
- quadratic shift

必须确认：

- identical chip 不返回错误大偏移
- fit 与 apply 完全同构
- quadratic 项不会丢失

### 9.2 Layer B：注册链路验证

只验证：

- coarse → fine → fit → resample

不引入 interferogram、unwrap、geocode。

成功标准：

- resampled slave 与 master 的残余 shift 接近 0

### 9.3 Layer C：InSAR 产品验证

在注册正确的前提下再看：

- wrapped phase
- coherence
- remove_flat 行为
- topo 去除行为

### 9.4 Layer D：双流程一致性验证

同一 LT1 subset、同一参数下比较两套流程：

- coarse offset 接近
- residual field 接近
- full offset field 接近
- interferogram 质量同量级

---

## 10. 必须固定的回归点

以下回归测试必须永久保留：

1. identical chips 时 coarse offset 接近 0
2. az/range 不交换
3. residual offset 不会被当 full offset 直接应用
4. quadratic fit 在 generate offset field 时不会降阶
5. `remove_flat` 配置会真实影响 interferogram 行为
6. 旧流程和新流程都能运行并产出主要输出

---

## 11. 完成判据

本设计实施完成的标志是：

1. 共享 `c2sar/coreg/*` 核心建立完成
2. 新流程已切到共享核心并通过 LT1 subset 注册验证
3. 旧流程已切到共享核心且输出保持可用
4. 两套流程对同一数据得到合理一致的配准结果
5. S1 不回归
6. LT1 干涉图质量较当前坏结果有明确改善

---

## 12. 风险与控制

### 风险 1：旧流程兼容层过薄，导致旧工具读取失败
控制：保留 `offset_estimate.txt` 兼容导出，并增加 golden sample 对比。

### 风险 2：先修 interferogram 表象，掩盖 registration 根因
控制：强制先过 Layer A / B，再进入 interferogram 验证。

### 风险 3：LT1 元数据问题与 registration 数学问题互相污染
控制：将 LT1 归一化逻辑限制在 sensor adapter / metadata 层处理。

### 风险 4：双流程再次分叉
控制：共享核心成为唯一数学实现；两个入口只保留编排与兼容输出。

---

## 13. 下一步

本设计确认后，下一步进入实现计划编写，输出内容包括：

- 具体修改文件列表
- 按阶段的最小可验证任务切分
- 每阶段的测试命令与通过标准
- 新旧流程切换的回归检查点
