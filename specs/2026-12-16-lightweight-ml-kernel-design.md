# MI1602 底层算法内核轻量模型化设计文档（方案 A：人床分离与时序动作双模型）

- **日期**：2026-12-16
- **状态**：已获用户审批（2026-12-16 确认：支持「固定双模全功能」与「便捷纯红外零标定假服务」双形态，训练重点倾斜床侧墙标准装法）
- **适用范围**：`ts` 底层感知与动作算法内核（`src/thermal_kit/analytics/`）、ONNX Runtime 纯 CPU 推理封装、仓内轻量训练/伪标注/人工微调与 ONNX 导出工具链（`scripts/ml_train/`）、离线 A/B 对比评测及内部调试台最小化人床分离可视化。
- **配套采集文档**：[MI1602_轻量模型实拍采集清单_标准款与便捷款.md](../../MI1602_轻量模型实拍采集清单_标准款与便捷款.md)

---

## 1. 背景与意图（Intent & Why）

在 MI1602（160×120 LWIR 长波红外）长护险监管系统中，当前底层算法完全依赖纯几何与手工温度阈值规则（[detector.py](../../../src/thermal_kit/analytics/detector.py) 与 [behavior.py](../../../src/thermal_kit/analytics/behavior.py)），在实测与仿真回归中暴露出三类瓶颈：

1. **人 / 床热像边界粘连与低温失真**：
   - 人员离床后，床垫与被褥在 30~90 秒内残留 `21°C ~ 27°C` 余温；若尚未标定精确 `BedROI` 或室温偏冷，纯温度/背景差阈值容易把床垫余温吸进人框，甚至把刚离床的余温团块误判为人；
   - 冬季低温房间（如 `14°C` 农村卧室）下，人员穿厚冬衣、盖厚被时，裸露头部与伸出的手常因衣物隔热在纯阈值掩码上断连，被误拆成“2 个人”，触发反假服务/多人计数干扰。
2. **多人贴身粘连拆分脆弱**：
   - 护理员俯身紧贴卧床老人照护时，两人热轮廓连通；当前基于局部温度峰值与各向异性 Voronoi 几何拆框（`_split_if_multi_person`）对俯角变化、遮挡和眼镜/头发冷区高度敏感。
3. **姿态分类与跌倒判据过度依赖外接框几何**：
   - `classify_posture` 与 `FallDetector` 主要依靠单帧或短窗的外接矩形宽高比、PCA 主轴倾角和手工透视短缩分支；在顶拍/高俯拍下，“床边坐起”与“俯身护理”边界模糊，实测 `ASH01202_20261216_1011_1031`（`top_down` 口径）上出现 372 次原始单帧姿态切换抖动，同时存在盖厚被漏检与单双人拆并出错。

**核心意图**：在 `ts` 底层算法内核中引入两个原生针对 `160×120` 分辨率设计的超轻量 ONNX 模型，用**数据驱动的像素级人床分离与实例拆分 + 轨迹级时序动作识别**替换纯几何手工检测/轮廓过滤/拆框与纯几何姿态/跌倒评分，实现：
- 每帧清晰分离**背景（含灯/暖气等非活体静态干扰）、床（床垫/被褥/余温）、每个独立人体实例**；
- 稳定识别 4 类姿态与跌倒/照护动作，同时**完整保留**下游确定性跟踪器（`MultiPersonTracker`）、在离床状态机（`BedOccupancyEngine`）、跌倒安全护栏（在床豁免 + 丢帧不累计 + 倒地滞留确认）与长护险“三假”合规稽核引擎（`LtcTriFraudEngine` / `compliance.py` / `fusion.py`）。

> **关键红外物理前提**：在 LWIR 热成像下，**完全冷却且无人躺过、与室温达到热平衡的空床**几乎没有温度轮廓特征。因此模型不能只看单帧温度，而必须输入包含背景差、帧间变化、**慢速卧床热记忆场（`bed_memory`）**及可选已标定床先验的 **6 通道物理时空特征张量**，从而在有或无人工标定床区时都能持续稳定地将“床/余温”与“人体”分开。

---

## 2. 目标、非目标与反目标（Goals / Non-Goals / Anti-Goals）

### 2.1 目标（Goals）
1. **像素级人/床分离与学习式多人拆框（`ThermalSceneNet`）**：
   - 原生 `160×120` 输入 6 通道物理时空特征，同步输出 `背景 / 床与余温 / 人体` 3 类语义分割概率、人体中心与头点热图、像素偏移投票场（用于贴身多人拆分与断连肢体归并）；
   - 输出与既有 `Detection` 完全兼容，并向流水线、抠图器与自动标床器提供干净的 `person_prob_map` 与 `bed_prob_map / bed_mask`。
2. **轨迹级时序姿态与跌倒动作模型（`ThermalActionNet`）**：
   - 基于每条 `Track` 最近 16 帧轨迹时空特征（含人床分离特征与运动学特征），通过因果 1D-TCN 输出 4 类姿态概率（`STANDING / SITTING / LYING_IN_BED / LYING_FLOOR`）与 3 类动作概率（`fall_impact / fall_down / bed_care`），替换 `behavior.py` 中的纯几何姿态分类和跌倒启发式打分。
3. **下游模块无感复用与纯净人像联动**：
   - `person_matte.py` 优先使用 `person_prob_map` 作为人体软先验，彻底剥离床垫余温与吊顶灯晕；
   - `bed_calibrator.py` 可选吸收 `ml_bed_prob` 增强斜床与余温轮廓拟合；
   - `tracker.py`、`BedOccupancyEngine`、`LtcTriFraudEngine`、`compliance.py`、`fusion.py` 接口与合规逻辑保持确定性兼容。
4. **纯 CPU 低延迟与一键切换/回退**：
   - 运行时仅依赖 `onnxruntime` CPU 单线程推理，整条流水线中位耗时控制在 **≤ 12 ms/帧**；
   - 支持 `perception_backend = "auto" | "ml" | "heuristic"`，可在线/离线一键 A/B 对比，缺权重或缺 `onnxruntime` 时安全降级为纯几何内核。
5. **仓内训练、弱监督自举与后续公司微调闭环 + v1 成品权重交付**：
   - 在仓库提供完整的隔离训练环境方案（Python 3.12 + CPU PyTorch）、物理增强序列仿真器、无泄漏的实拍 `.bin` 弱监督伪标签生成（`1011_1031` 与 `135110` 域适配，`135208` 严格留出零样本测试）、预标导出/人工标注微调工具链与 A/B 对比评测脚本；
   - 本轮直接训练、导出并交付可开箱运行的 `thermal_scene_v1.onnx` 与 `thermal_action_v1.onnx` 第一版权重，并在 3 段真实录像与 5 套仿真场景上完成定量与可视化验收。

### 2.2 非目标（Non-Goals）
- 不替换 `MultiPersonTracker` 匈牙利关联、`BedOccupancyEngine` 状态机、`LtcTriFraudEngine` “三假”业务判定、`compliance.py` 确定性合规门禁或 `fusion.py` 雷达融合逻辑。
- 不在 `ts` 内自研重型 Web 多边形标注编辑器（通过导出标准 `PNG 掩码 + JSON 元数据` 预标包配合通用看图/涂改工具完成后续 300~500 帧标注，并支持导回重训）。
- 不引入 GPU 训练要求或线上 GPU 推理依赖。
- 不增加 Web 顶部工具栏 `.stage-actions` 按钮数量（严格保留既有 5 个核心控制按钮）。

### 2.3 反目标（Anti-Goals）
- **绝不破坏既有接口与 99 个单元测试**：旧 `AnalyticsConfig` / `analytics_configs.json` / `BedROI` 序列化及 `ThermalHumanDetector` 独立调用必须 100% 向后兼容；在开启默认 `perception_backend="auto"` 下，既有全部端到端场景与反例测试必须继续通过。
- **绝不把训练依赖带入线上交付包**：`scripts/build_linux.py` 打包产物与主项目运行路径绝不引入 `torch`、`torchvision` 等训练期包。
- **绝不削弱跌倒安全护栏**：模型只能替代“纯几何姿态判断与下坠/姿态特征打分”，绝不允许绕过 `bed_overlap >= bed_enter_overlap` 卧床豁免、`missed_frames > 0` 滑行冻结、单帧步长封顶（`fall_max_immobile_step_s`）与 `fall_confirm_s` 滞留确认。
- **绝不虚构或夸大 v1 初始权重泛化度**：v1 权重基于物理增强仿真 + 现有 3 段未标注实拍弱监督自举训练，面对新装机角度/特殊强热干扰需配合公司补充 300~500 帧人工改错微调（工具链同轮交付）。

---

## 3. 工程约束（Constraints）

* **原生分辨率**：`160 × 120`（`HEIGHT = 120, WIDTH = 160`），绝不上采样至 `320×320` 或 `640×640`。
* **Python 与运行时依赖**：
  * `src/thermal_kit/` 严格保持 Python 3.11+ 语法兼容（禁止 Python 3.12+ PEP 701 同引号/反斜杠 f-string）；
  * `requirements.txt` 已含 `onnxruntime>=1.18`，线上推理仅新增 `onnxruntime`（单线程 CPU `intra_op_num_threads=1, inter_op_num_threads=1`）；若运行环境未安装 `onnxruntime` 或模型文件缺失，自动静默记录状态并回退到 `heuristic`；
  * Web 前端 `src/thermal_kit/web/app.js` 须兼容现有反代与语法基线：请求均使用无前导 `/` 相对路径，禁用可选链 `?.` 与空值合并 `??`。
* **隔离训练环境**：
  * 本机默认 `python` 为 Python 3.14（尚无官方 PyTorch wheel），本机已预装 Python 3.12（`D:\software\Python312\python.exe`）与 `uv`；
  * 训练依赖（CPU 版 `torch`、`onnx`、`onnxscript`）全部安装在项目根目录隔离虚拟环境 `.venv-train`（基于 Python 3.12），并将 `.venv-train/` 与训练中间数据/checkpoint 目录加入 `.gitignore`，不污染主环境与 Git 仓库。
* **模型体积与延迟硬预算**：
  * `thermal_scene_v1.onnx`：FP32 文件体积 **≤ 2.0 MB**，单线程 CPU 推理 **≤ 6.0 ms/帧**；
  * `thermal_action_v1.onnx`：FP32 文件体积 **≤ 0.5 MB**，单线程 CPU 推理 **≤ 0.5 ms/帧**；
  * `ThermalAnalyticsPipeline.process_frame(..., extract_matte=False)`（含特征提取、SceneNet、Tracker、ActionNet、行为/三假引擎）CPU 单线程中位耗时 **≤ 12.0 ms/帧**。
* **Web 契约约束**：严格遵守 [test_viewer.py](../../../tests_unit/test_viewer.py) 契约——顶部 `.stage-actions` 保持 5 个按钮，`app.js` 须通过 `node --check`。

---

## 4. 方案对比与决策（Approaches）

| 维度 | **方案 A（已选定）**：原生 160×120 超轻量时空双模型 | **方案 B**：通用检测分割框架（YOLO11n-seg） | **方案 C**：分步渐进混合（仅像素分割 + 动作，拆框靠旧几何） |
| :--- | :--- | :--- | :--- |
| **输入形态** | 原生 160×120 × 6 通道物理时空张量 | 放大到 320×320 伪彩 RGB 3 通道单帧 | 原生 160×120 多通道 |
| **人/床/多人拆分** | 3 类语义分割 + 学习式偏移中心拆框（一次完成） | 实例分割直接出多实例掩码 | 仅像素 3 类分割，粘连多人仍依赖旧头峰几何切分 |
| **CPU 推理耗时** | **~5–8 ms/帧**（全流水线 ≤12 ms） | ~25–50 ms/帧（并发掉至约 1/5） | ~4–6 ms/帧 |
| **公司启动与标注成本** | **可立即出 v1**；量产微调约 300~500 帧预标改错 | 必须先人工精细描边 1,500+ 帧后才能训 | 可立即出 v1；微调约 150~300 帧 |
| **硬件依赖** | 全程纯 CPU 可训可推 | 训练需独立 GPU，部署成本显著上升 | 全程纯 CPU |
| **决策结论** | **选定** | 淘汰（CPU 吞吐与单帧热物理适应性不达标） | 不作主方案（未能根治多人贴身拆框脆弱性） |

---

## 5. 详细技术架构与模块设计

### 5.1 文件清单与职责边界

#### 新增运行时模块（`src/thermal_kit/analytics/`）
1. `ml_features.py`：`ThermalFeatureExtractor`（统一 6 通道物理时空前端 + 3×3 中值去噪 + 自适应时域降噪 + 贴脸屏蔽 + `bed_memory` / `bg` / `static_hot_age` 状态更新）。
2. `ml_runtime.py`：ONNX Runtime 惰性会话管理器（单线程 `SessionOptions`、模块级缓存、缺失依赖/模型优雅降级、`backend_status()` 健康自检）。
3. `ml_detector.py`：`MlThermalDetector`（`ThermalSceneNet` 推理、人/床概率分离、5×5 中心峰 NMS + 学习式偏移向量实例分配、头点定位、`ml_bed_overlap` 计算与 `Detection` 构造）。
4. `ml_action.py`：`MlActionClassifier`（`Track` 16 帧历史滑窗打包、18 维轨迹时空特征归一化、`ThermalActionNet` 批量推理、4 类姿态与 3 类动作概率产出）。
5. `models/`：
   - `thermal_scene_v1.onnx`
   - `thermal_action_v1.onnx`
   - `model_manifest.json`（记录模型版本号、输入/输出张量 shape 与字段名、SHA-256、训练数据组成、验证指标、导出时间）。

#### 既有模块改造点（最小侵入、保持向后兼容）
1. `config.py`：新增 `perception_backend: str = "auto"`（`"auto" | "ml" | "heuristic"`）、`device_profile: str = "fixed_dual_modal"`（`"fixed_dual_modal" | "portable_ir_service"`，后者面向纯红外便捷款，免手标 `BedROI`、聚焦人床分离与反假服务/评估过程核验、可自动跳过跌倒与动作模型以降低 CPU 延迟）、`ml_person_thresh: float = 0.45`、`ml_bed_thresh: float = 0.40`、`ml_center_thresh: float = 0.35`；`from_dict()` 做合法枚举钳制；现有 `AnalyticsConfig` 默认值下与历史配置文件完全兼容。
2. `detector.py`：保留 `ThermalHumanDetector` 完整不变；仅在 `Detection` dataclass 末尾新增带默认值的 `ml_bed_overlap: float = 0.0`（`to_dict()` 仅在 `ml_bed_overlap > 0` 或显式需要时保持与既有单元测试兼容——*设计决定*：`Detection.to_dict()` 默认保持现有键集合或额外附带 `"ml_bed_overlap"` 不影响既有断言，检查现有 `test_analytics.py` 未对 `Detection.to_dict()` 做全字典相等断言，可安全附带 `round(self.ml_bed_overlap, 3)`）。
3. `tracker.py`：
   - `TrackSample` 末尾新增带默认值字段：`ml_bed_overlap: float = 0.0`、`ambient_c: float = 20.0`、`is_hit: bool = True`；
   - `Track` 末尾新增带默认值字段：`ml_bed_overlap: float = 0.0`、`posture_probs: dict[str, float] | None = None`、`action_probs: dict[str, float] | None = None`；
   - `MultiPersonTracker.update(..., ambient_c: float = 20.0)` 在匹配更新与新建轨迹时写入上述字段（默认参数保证直接调用 `tracker.update(dets, dt_s)` 的旧测试零改动）。
4. `behavior.py`：
   - `update_track_posture(track, cfg, dt_s, ml_posture_probs=None)`：传入 `ml_posture_probs` 时先将其写入 `track.posture_probs`，取最高概率类作为 `raw_posture`，再经过原 `posture_debounce_s` 与 `missed_frames > 0` 保护得到 `track.posture`；为 `None` 时 100% 走原有几何 `classify_posture`。
   - `FallDetector._eval_track`：当 `tr.action_probs` 与 `tr.posture_probs` 存在时，以模型输出的 `fall_impact`、`fall_down` 与 `posture_probs["LYING_FLOOR"]` 驱动跌倒线索评分，同时**原封不动保留** `missed_frames > 0` 滑行冻结、`bed_overlap >= bed_enter_overlap` 在床硬豁免、`was_upright_or_bed` 先前直立/在床门槛、`fall_confirm_s` 与 `fall_min_confirm_hits` 滞留确认及 `fall_recovery_s` 站起恢复；当模型输出为 `None` 时 100% 走原有几何线索。
5. `person_matte.py`：在 `extract()` 中检测 `getattr(detector, "last_person_prob_map", None)`；若存在且非 `None`，优先结合 `person_prob_map >= cfg.ml_person_thresh` 与 `last_confirmed_human_mask` 构造种子与软边界权重（再叠加密闭洞填充 `fill_binary_holes` 与防拖影时序门控），自动隔离床垫余温与吊顶灯晕。
6. `bed_calibrator.py`：`AutoBedAccumulator.observe(...)` 新增可选参数 `ml_bed_prob: np.ndarray | None = None`；`_scan_indexed_frames` 可按 `config.perception_backend` 构建检测器（同时默认保持现有无模型调用兼容）。
7. `pipeline.py`：
   - 同时持有懒加载的 `_ml_detector / _ml_action` 与 `_heuristic_detector`，通过统一的 `self.detector` 属性（或随配置切换同步指向当前激活检测器）暴露标准检测器状态属性，确保 `server.py`、`person_matte.py` 与 `evaluation.py` 直接读取 `pipe.detector.*` 时永远命中当前激活前端；
   - 运行时通过 `update_config()` 动态切换 `perception_backend` 时自动重绑定 `self.detector` 并重置对应状态缓存；
   - `process_frame()` 返回新增 `"engine_backend": "ml" | "heuristic"` 与 `"scene_separation"` 字段（含 `person_pixels`、`bed_pixels`、`bed_area_pct`、`bed_bbox` 及供 Web 可视化叠加的紧凑压缩 `40×30` 分离缩略掩码）。
8. `server.py`、`web/index.html`、`web/app.js`、`web/styles.css`：
   - `compact_live_analytics` 透传轻量 `engine_backend` 与 `scene_separation`（仅约 +0.5~1.0 KB，不突破实时 WebSocket 帧包预算）；
   - 在右侧「调参抽屉 -> 参数标定」卡片新增 `感知内核` 下拉选择（`自动(优先轻量模型) / 轻量模型 / 纯几何规则`）及 `人床分离叠加` 开关；在画布渲染层支持用青色半透明区显示模型分离出的床与余温区域、高亮描边纯净人体掩码，方便直观核验“人床分离”效果。
9. `scripts/build_linux.py`：将 `ml_features.py`、`ml_runtime.py`、`ml_detector.py`、`ml_action.py` 及 `models/thermal_scene_v1.onnx`、`models/thermal_action_v1.onnx`、`models/model_manifest.json` 加入打包列表，并在生成的包内 `requirements.txt` 增补 `onnxruntime>=1.18`。

#### 新增离线训练、预标与评测工具链（`scripts/ml_train/`）
- `models_torch.py`：PyTorch 定义 `ThermalSceneNet` 与 `ThermalActionNet`。
- `synth_generator.py`：物理增强时序热像仿真引擎（输出逐帧温度图 + 精确像素类别真值 + 实例 ID + 头点/中心 + 轨迹姿态/跌倒标签）。
- `real_pseudo_labels.py`：从实拍 `.bin` 目录生成带 `ignore_index=-100` 边界掩码的弱监督序列数据。
- `export_prelabels.py`：导出公司人工核对/改错预标包（`raw_vis.png`、`mask.png`、`meta.json`）及 `data/ml_annotations/` 人工真值数据集读取器。
- `train_scene.py`：训练 `ThermalSceneNet`、导出 `thermal_scene_v1.onnx`、校验 PyTorch vs ORT 数值一致性（`max_abs_diff < 1e-4`）并更新 `model_manifest.json`。
- `train_action.py`：训练 `ThermalActionNet`、导出 `thermal_action_v1.onnx`、校验数值一致性并更新 `model_manifest.json`。
- `benchmark_ab.py`：在 5 套仿真场景、`run_algorithm_stress_suite()` 与 3 段真实 12/16 `.bin` 上执行 `heuristic` vs `ml` 全维度 A/B 对比，输出 `reports/ml_kernel_v1_ab_benchmark.md` 与四联对比可视化拼图 PNG。

---

### 5.2 共享 6 通道物理时空特征前端（`ml_features.py`）

为保持“特征定义在训练与线上推理之间逐字节一致”，`ThermalFeatureExtractor` 同时被 `MlThermalDetector` 与 `scripts/ml_train/` 离线数据集构造器直接调用。

1. **前置滤波与近距贴脸保护**（复用 `detector.py` 同源物理原语）：
   - 对输入 `(120, 160)` 摄氏度矩阵执行 `median_filter_3x3` 得 `t_med`；
   - 计算室温基准 `t_amb = percentile(t_med, 25)`；
   - 执行近距手持贴脸保护（`(t_med >= 29.0).mean() >= cfg.camera_handling_hot_frac` 时触发 `last_camera_handling = True`，冻结背景/记忆更新并返回空检测）；
   - 执行与 `ThermalHumanDetector` 一致的 raw MAD 噪声估计与自适应时域 EMA（仅在硬件滤波未开启、`noise >= 0.70°C` 时启用运动自适应 EMA，避免 1.57°C 雪花噪点干扰同时不拖影）。
2. **6 通道特征张量 `x: float32[6, 120, 160]`**：

| 通道 | 名称 | 计算公式 / 更新规则 | 物理作用 |
| :--- | :--- | :--- | :--- |
| `ch0` | `rel_ambient` | `clip((t_med - t_amb) / 16.0, -0.5, 1.5)` | 消除季节/室温基线漂移（14°C 冬季与 26°C 夏季统一对齐） |
| `ch1` | `delta_bg` | `clip((t_med - bg) / 10.0, -0.5, 1.5)` | 凸显相对房间静态墙面/地板的前景温升 |
| `ch2` | `frame_diff_signed` | `clip((t_med - prev_t_med) / 4.0, -1.0, 1.0)` | 有符号帧间变化：活人边界存在快变正负梯度，离床床垫呈缓慢均匀降温，恒温灯接近零 |
| `ch3` | `bed_memory` | `[0.0, 1.0]` 慢速卧床热记忆场 | 在低运动温热像素及上一帧预测为床/卧姿的区域慢速累积，无人时按半衰期 `~60 s` 衰减，使翻身/离床余温期间“床区概念”稳定延续 |
| `ch4` | `static_hot_age_norm` | `clip(static_hot_age / 30.0, 0.0, 1.0)` | 静态非人高温/恒温区累积时长提示，帮助模型果断抑制吊顶灯、路由器、面板暖气 |
| `ch5` | `bed_prior` | 已标定 `BedROI` 时为 `bed_mask.astype(float32)`，否则全 `0.0` | 当用户已标定床区时注入几何先验；训练时以 50% 概率随机置零并施加轻微仿射/边界抖动，保证无 `bed_prior` 时模型依然可独立分人分床 |

3. **推理后自适应状态更新（`update_state(t_med, t_amb, frame_diff, person_prob, bed_prob, dt_s)`）**：
   - `protected_human = dilate_3x3(dilate_3x3(person_prob >= 0.35))`；
   - `bed_zone = (bed_prob >= 0.40)`（或叠加 `bed_mask`）；
   - **选择性背景模型 `bg`**：仅在 `~protected_human` 像素上更新；在 `bed_zone` 内背景更新目标严格封顶于 `t_amb + 2.8°C` 且学习率降为 `0.25 * alpha`，彻底杜绝久卧老人或被窝热迹被背景模型吸收；
   - **静态干扰老化 `static_hot_age`**：仅在非保护区且帧间静止（`|frame_diff| < 0.55°C`）的温热像素上累积；
   - **慢速热记忆 `bed_memory`**：`active_bed_cue = maximum(bed_prob, clip((t_med - t_amb - 1.5) / 6.0, 0, 1) * ((|frame_diff| < 0.7) & ~protected_human_edge))`，以长上升时间常数（`tau_up ≈ 2.5 s`）和长冷却衰减常数（`tau_down ≈ 60.0 s`）更新，使离床余温床垫在冷却期内持续保留强床记忆。

---

### 5.3 模型 1：`ThermalSceneNet` 与 `MlThermalDetector`（`ml_detector.py`）

#### 网络结构（PyTorch & ONNX）
- 纯卷积 Depthwise-Separable 4 级编码器-解码器（通道宽度 `[16, 32, 48, 64]`）：
  - 编码器：`Stage1(6→16, 120×160)` → `Stage2(16→32, 60×80)` → `Stage3(32→48, 30×40)` → `Stage4(48→64, 15×20)`；每个 Stage 由 2 个 `DWConv3×3 + BN + ReLU + PWConv1×1 + BN + ReLU` 构成，下采样用 `stride=2` 深度卷积；
  - 轻量上下文桥：`15×20` 瓶颈处接空洞深度卷积（`dilation=2`）扩大感受野以覆盖整张床和完整躺姿人体；
  - 解码器：双线性上采样 + `1×1` 特征对齐 + 残差拼接至 `60×80` 与 `120×160`；
  - 三个并行任务头：
    1. **语义头（`120×160`）**：输出 `sem_logits: float32[1, 3, 120, 160]`（类别 `0=背景/干扰`, `1=床/被褥/余温`, `2=人体`）；
    2. **关键点中心热图头（`60×80`）**：输出 `center_logits: float32[1, 2, 60, 80]`（通道 `0=人体质心中心`, `1=人体头点热峰`）；
    3. **实例偏移投票头（`60×80`）**：输出 `offset_map: float32[1, 2, 60, 80]`，预测每个位置指向所属人体中心的偏移 `(dx_norm, dy_norm)`，定义为全分辨率像素偏移 `(cx - x, cy - y) / 40.0`。

#### ONNX I/O 精确契约
- 输入：`x` — `float32[1, 6, 120, 160]`
- 输出 1：`sem_logits` — `float32[1, 3, 120, 160]`
- 输出 2：`center_logits` — `float32[1, 2, 60, 80]`
- 输出 3：`offset_map` — `float32[1, 2, 60, 80]`

#### 后处理解码与实例拆框流程
1. **人 / 床互斥掩码生成**：
   - 在 `sem_logits` 沿通道维度做 Softmax 得 `bg_prob, bed_prob, person_prob`（形状均为 `(120, 160)`）；
   - `person_mask = (person_prob >= cfg.ml_person_thresh) & (person_prob >= bed_prob) & (t_med <= cfg.human_temp_max_c)`；
   - `bed_mask = (bed_prob >= cfg.ml_bed_thresh) & (~person_mask)`；
   - 对 `person_mask` 执行一次轻量孔洞填充或最小面积过滤（`< cfg.min_blob_area` 丢弃）。
2. **学习式中心提取与多人体实例分配**：
   - 坐标映射约定：60×80 网格单元 `(hx, hy)` 对应全分辨率中心坐标 `(x_full = hx * 2.0 + 0.5, y_full = hy * 2.0 + 0.5)`；`offset_map[:, hy, hx]` 的真值与解码定义为 `(dx_norm, dy_norm) = ((cx_full - x_full) / 40.0, (cy_full - y_full) / 40.0)`；
   - 对 `center_prob = sigmoid(center_logits[0, 0])` 做 `5×5` 最大池化 NMS（峰值 ≥ `cfg.ml_center_thresh`、且对应全分辨率 `2×2` 窗口邻域存在 `person_mask` 支持），全图按得分降序取局部极大值峰并施加最小中心间距 `>= 10 px` 抑制，最多保留 6 个人体中心 `centers`；
   - **漏峰兜底**：对 `person_mask` 做 `connected_components_rle`，若存在面积 `>= cfg.min_blob_area` 的连通域内没有任何被选中的中心峰，则取该连通域的热加权质心追加为候选中心（防止单人或边缘遮挡漏框）；
   - **学习式像素投票归属**：对 `person_mask` 内像素 `(x, y)`，取 `offset_map[:, y // 2, x // 2] * 40.0` 得到偏移 `(dx, dy)` 与投票中心 `(x + dx, y + dy)`，计算到所有候选中心的欧氏距离，归入最近中心且距离 `<= 55 px`（避免跨房间极远碎片合并；同连通域内部仅按距离归入域内中心）。
   - 该机制同时解决两类传统痛点：**护理员俯身紧贴老人**（有两个中心峰，偏移场分别指向各自中心，清晰拆框）与**冬衣头+伸出的手断连**（手部偏移指向同一人体中心，自动并回同一人）。
3. **头点坐标与 `ml_bed_overlap` 语义**：
   - 在每个实例掩码内读取 `head_prob = sigmoid(center_logits[0, 1])` 上采样/映射最高响应位置作为 `(head_x, head_y)`；若峰值 `< 0.25` 则回退实例内部平滑温度峰值；
   - **`bed_overlap` 与 `ml_bed_overlap` 分工（设计决定）**：
     - `Detection.bed_overlap` 严格按既有约定计算：当 `cfg.bed_roi is not None` 时为 `(inst_mask & bed_roi_mask).sum() / area`，当 `cfg.bed_roi is None` 时固定为 `0.0`（确保 `BedOccupancyEngine`、`FallDetector` 与 `LtcTriFraudEngine` 对“未标定床区 -> `NO_BED_ROI`”的业务规则不被破坏）；
     - `Detection.ml_bed_overlap` 始终记录人体实例与模型预测床区的接触/包围度：由于在像素分类上 `person_mask` 与 `bed_mask` 互斥（人躺上去遮挡了正下方床垫），将 `bed_support = fill_binary_holes(dilate_3x3(dilate_3x3(bed_mask)))` 作为“床垫空间包络”，计算 `ml_bed_overlap = float((inst_mask & bed_support).sum() / area)`，并结合 `bed_memory` 均值融合得到 `[0, 1]` 稳定在床度。
4. **状态兼容暴露**：`MlThermalDetector` 完整暴露 `last_t_med`、`bg`、`last_ambient_c`、`last_frame_diff`、`last_confirmed_human_mask`、`last_person_prob_map`、`last_bed_prob_map`、`last_bed_mask`、`last_camera_handling`、`last_estimated_noise_c`、`last_sw_denoise_active`、`last_rejected_contour_count`。

---

### 5.4 模型 2：`ThermalActionNet` 与 `MlActionClassifier`（`ml_action.py`）

#### 网络结构（PyTorch & ONNX）
- **轨迹级因果扩张 1D-TCN**：
  - 输入投影：`Conv1d(18 → 32, kernel_size=1) + ReLU`
  - 3 层残差因果扩张 Depthwise-Separable Conv1d：`dilations = [1, 2, 4]`, `kernel_size = 3`, `channels = 32`, `ReLU`（有效时间感受野覆盖 15~16 帧，即 5 FPS 下约 3.2 秒、2 FPS 下约 8 秒动作演变）
  - 时序汇聚：取末帧隐藏向量 `h[:, -1]` 与有效帧均值池化向量拼接（64 维）
  - 双任务头：
    - `posture_head`：`Linear(64 → 32) + ReLU + Linear(32 → 4)` → 4 类姿态：`("STANDING", "SITTING", "LYING_IN_BED", "LYING_FLOOR")`
    - `action_head`：`Linear(64 → 32) + ReLU + Linear(32 → 3)` → 3 类独立 Sigmoid 动作概率：`("fall_impact", "fall_down", "bed_care")`

#### ONNX I/O 精确契约
- 输入：`seq` — `float32[N, 16, 18]`（`N` 为动态 batch 大小，等于当前活跃轨迹数；当 `N == 0` 时跳过推理）
- 输出 1：`posture_logits` — `float32[N, 4]`
- 输出 2：`action_logits` — `float32[N, 3]`

#### 18 维单步轨迹特征构造（`ml_action.py`）
对于每条轨迹最近 `16` 个历史切片（`Track.history` 不足 16 帧时左侧以最早一帧填充并置 `valid_hit = 0.0`；当前处于短时滑行丢失 `missed_frames > 0` 时，不把滑行帧视作新真实观测，`valid_hit = 0.0`）：

1. `cx / 160.0`、`cy / 120.0`、`head_x / 160.0`、`head_y / 120.0`
2. `width / 160.0`、`height / 120.0`、`log1p(area) / 9.0`
3. `log(clip(aspect_ratio, 0.2, 5.0))`、`orientation_deg / 90.0`
4. `clip(vx / 40.0, -3.0, 3.0)`、`clip(vy_px_s / 40.0, -3.0, 3.0)`、`clip(speed_px_s / 40.0, 0.0, 3.0)`
5. `bed_overlap`、`ml_bed_overlap`、`clip(dist_to_bed / 100.0, 0.0, 2.0)`（无 `bed_roi` 时取 `1.0 - ml_bed_overlap`）
6. `clip((max_temp_c - ambient_c) / 20.0, -0.5, 1.5)`
7. `1.0 if mount_mode == "top_down" else 0.0`、`1.0 if is_hit else 0.0`

#### 与 `behavior.py` 安全状态机融合规则（设计决定）
1. **姿态防抖与独立性**：`MlActionClassifier` 批量计算所有活跃轨迹的 `posture_probs` 与 `action_probs` 并写入 `Track`；`update_track_posture` 以 `argmax(posture_probs)` 作为 `raw_posture`，继续走 `posture_debounce_s` 防抖窗口（同时 `FallDetector` 直接读取即时 `action_probs` 与 `posture_probs`，不受姿态防抖延迟掩盖）。`action_probs["bed_care"]` 作为辅助床边照护交互概率写入 `Track` 供诊断与后续演进使用，不改变现有 `LtcTriFraudEngine` 的确定性距离/运动规则。
2. **`FallDetector` 融合**：
   - 保留原有全部硬安全护栏：`missed_frames > 0` 滑行不累计时间、`cfg.bed_roi is not None and tr.bed_overlap >= cfg.bed_enter_overlap` 在床绝对豁免、`was_upright_or_bed` 先验检查（防止首帧已躺地面误报）、`fall_confirm_s` 与 `fall_min_confirm_hits` 倒地滞留确认、单帧 `fall_max_immobile_step_s` 步长封顶、`fall_recovery_s` 站起恢复；
   - 线索替换：在 `tr.action_probs` 与 `tr.posture_probs` 存在时：
     - `inst_descent = float(tr.action_probs["fall_impact"])`
     - `posture_score = float(max(tr.action_probs["fall_down"], tr.posture_probs["LYING_FLOOR"]))`
     - `floor_score = 1.0 if (cfg.mount_mode == "top_down" and tr.bed_overlap < 0.15) else min(1.0, 0.65 * tr.posture_probs["LYING_FLOOR"] + 0.35 * tr.action_probs["fall_down"])`（当有 `BedROI` 时结合不接触床区约束）；
     - 状态转换、置信度合成与事件详情完全沿用现有结构并附带 `"ml_backend": True` 标记，确保前端告警卡片、合规报告与既有事件格式零差异。

---

### 5.5 流水线路由、回退策略与前端最小化调试联动

1. **后端选择与回退策略（设计决定）**：
   - `perception_backend == "heuristic"`：始终使用 `ThermalHumanDetector` + 纯几何 `classify_posture` / `FallDetector`；
   - `perception_backend == "auto"`（默认）：若 `ml_runtime.is_available()` 为真（`onnxruntime` 可导入且 `thermal_scene_v1.onnx` 与 `thermal_action_v1.onnx` 均校验存在），启用 ML 双模型内核；否则无感回退 `heuristic`；
   - `perception_backend == "ml"`：优先尝试启用 ML；若部署环境缺失 `onnxruntime` 或权重文件，不崩溃中断实时流，在返回 `engine_backend = "heuristic"` 的同时写入警告日志与状态提示，保证线上服务可用性。
2. **双形态产品运行模式与零标定假服务联动（已确认）**：
   - `device_profile == "fixed_dual_modal"`（默认，固定床侧墙红外 + K6 雷达全功能）：运行完整 `ThermalSceneNet + MultiPersonTracker + ThermalActionNet + BedOccupancy + FallDetector + LtcTriFraud + DualModalFusion`；
   - `device_profile == "portable_ir_service"`（便捷款纯红外，随放随用，聚焦反假服务/评估过程）：运行 `ThermalSceneNet + MultiPersonTracker`；当 `cfg.bed_roi is None` 且存在模型预测 `bed_mask` 时，允许 `LtcTriFraudEngine` 的近床照护判定使用模型分离出的 `bed_mask` 空间包络（实现**放下即用、零手画床区核验假服务**），并跳过跌倒与 `ThermalActionNet` 推理以进一步压低纯 CPU 耗时。
3. **共享实时探测接口**：`ThermalAnalyticsPipeline.detector` 属性动态指向当前激活的 `MlThermalDetector` 或 `ThermalHumanDetector`，保证外部调用（`server.py` 的 `_observe_install_check`、`person_matte.py`、`evaluation.py`）无需关心底层切换。
3. **Web 调试台最小化人床分离展示**：
   - 保持顶部 `.stage-actions` 严格只有 5 个按钮（不触发 `test_viewer.py` DOM 契约失败）；
   - 在右侧「调参抽屉 -> 参数标定 (`#tabPaneParams`)」的 `.settings-fields` 内新增：
     - `感知内核` 下拉（`自动 (ML 优先)` / `轻量模型 (ML)` / `纯几何规则`），通过既有 `saveAnalyticsConfigPatch({ perception_backend: ... })` 持久化与热切换；
     - `显示人床分离层` 勾选开关（纯本地视图开关），开启时在 `drawAnalyticsOverlays` 中渲染 `scene_separation` 传回的 `40×30` 掩码图（青色半透明区 = 模型识别床区/余温、高亮轮廓 = 模型纯净人体），并可在界面顶部状态徽标旁极简显示当前内核模式（`ML` / `规则`）。
   - **设计决定**：`scene_separation` 压缩掩码采用 **40×30（1,200 字节）三值图（`0=bg, 1=bed, 2=person`）经 Base64 编码的轻量字符串**（仅约 1.6 KB，只在 `process_frame` 中以最近邻下采样 4×4 生成，耗时 `< 0.05 ms`，仅在 `compact_live_analytics` 按需透传），在保持低带宽的同时能让浏览器端清晰叠加人床分离预览。

---

### 5.6 仓内训练、弱监督自举与后续公司人工微调闭环

#### 实拍基准数据集权威口径与防泄漏留出策略（设计决定）
为确保伪标签提取与 Section 7 离线 A/B 验收使用完全一致的几何口径并杜绝数据泄漏，三段 `20261216` 实拍录像的权威视角、床区及训练/验证角色严格锁定如下：

| 数据集 ID | 权威 `mount_mode` | 权威 `BedROI`（160×120） | 实测过程基准（已通过拼图与报告核验） | 训练/评测角色 |
| :--- | :--- | :--- | :--- | :--- |
| `ASH01202_20261216_1011_1031`（11,297 帧） | **`top_down`**（依据 `session.json` 与 `after_v1_fix`） | 斜床多边形 `[[90, 21], [123, 57], [53, 119], [20, 84]]` | `10:11:47~58` 贴脸装机；`10:12~10:20` 单人卧/坐/盖厚被；`10:20~10:27:33` 护理员入场照护；`10:27:33~10:31` 空房冷却余温；**0 次真实跌倒** | 仅其高置信静态/余温/单双人片段用于 `ThermalSceneNet` 实拍域适配（**按时间段留出独立验证切片**）；不用于 `ThermalActionNet` 训练 |
| `ASH01202_20261216_135110`（581 帧） | **`side_angled`** | `BedROI(28, 22, 81, 115)` | `0~50s` 单人静卧在床；`52~59.5s` 第 2 人从右侧入场床边照护；**0 次真实跌倒** | 同上（留出验证段，不用于 `ThermalActionNet` 训练） |
| `ASH01202_20261216_135208`（4,281 帧） | **`side_angled`** | `BedROI(28, 22, 81, 115)` | 多时段单人卧床（原纯几何版存在露脚误拆与厚被漏检）+ **`13:58:03~13:58:23`（`t≈360~380s`）离床并向右侧地面纵深跌倒后起身**（唯一真实跌倒样本） | **100% 严格零样本留出测试集（Holdout）**：绝不进入 `ThermalSceneNet` 或 `ThermalActionNet` 任何训练流程，专门用于验证跨片段泛化、真实跌倒召回与人床分离净度 |

#### 训练数据构建与训练-推理对齐
1. **物理增强时序仿真数据（`synth_generator.py`）**：
   - 在现有 `simulator.py` 基础上扩展出覆盖真实复杂场景的多序列数据集（约 120~180 段、每段 50~90 帧，共约 8,000~12,000 帧，带精确像素级掩码 `0/1/2`、实例 ID、中心/头点及每帧轨迹姿态/跌倒标签）：
     - **视角与床型配比（已确认重点）**：以**床侧墙标准装法（`side_angled`，占 ~70%，含 ±15cm 安装高度误差、±5° 俯角误差、±25° 斜床与水平镜像翻转）**为主训练集核心，叠加约 **15% 便携款灵活摆放视角（无 `BedROI` 先验的贴身多人护理/防误拆/余温场景）**与 **15% 顶拍/高俯拍斜床（`top_down`，保持兼容 `1011_1031`）**；
     - **核心人床分离难点**：无人躺过冷床、**人离床后 5~90s 缓慢衰减的床垫余温印记**（关键正负样本！）、人卧床翻身被褥温度变化（22~28°C 厚被衰减）、冬季 13~18°C 冷房环境与 24~29°C 常温环境；
     - **多人拆分难点**：护理员从门口走近并俯身紧贴卧床老人（多角度部分遮挡）、冬衣露头+露手断连（单人不可误拆）、两人在床边并行站立；
     - **非人静态与活体干扰**：吊顶灯条、吸顶射灯、壁挂暖气/路由器、**电热毯/热水袋假冒在床热块**（静卧但无活体微动且可配无人体轮廓扰动样本）；
     - **跌倒正负样本**：侧向跌倒、沿摄像头纵深轴的透视短缩跌倒、床边滑坠、以及**弯腰捡拖鞋后 1s 内站起（硬负样本）**、**首帧即地面静卧（硬负样本）**、**在床翻身（豁免样本）**；
     - **传感器退化增强**：模拟 MI48 硬件滤波开启（`0.22°C` 白噪）与硬件滤波关闭（`1.45°C` 强雪花噪点 + 列 FPN）、随机丢帧/降帧（`2~10 FPS`）、`bed_prior` 随机遮蔽（50% 置零 + 边界抖动）。
   - **特征前端状态对齐**：逐帧按时间顺序喂入 `ThermalFeatureExtractor`，在离线构造 `ThermalSceneNet` 训练集时以真实像素掩码（叠加随机边界抖动与小概率缺失噪声）驱动 `update_state()`，确保训练期的 `bg`、`static_hot_age` 与 `bed_memory` 分布与线上闭环推理一致；
   - 训练/验证严格**按独立序列（sequence-level）切分 85% / 15%**，避免相邻帧泄露。
2. **实拍 `.bin` 弱监督自举（`real_pseudo_labels.py`，仅用于 `ThermalSceneNet` 域适配）**：
   - 仅从 `1011_1031` 与 `135110` 的独立时间片段抽取（`135208` 严格排除在外），按权威 `mount_mode` 与 `BedROI` 生成弱监督伪标签；
   - 剔除开机手持贴脸片段，对每段高置信稳定帧生成带不确定掩码的伪标签：
     - **确定人类核心**（温度与运动/轮廓高置信处）标为 `2`；
     - **确定空房背景与静态天花板热源**标为 `0`；
     - **床内非人余温/离床后 90s 内床垫温升区**标为 `1`；
     - **人床交界不确定 2px 过渡带及边界低对比度像素**统一打 `ignore_index = -100`，使交叉熵损失跳过不确定边界，让模型既学到真机噪点分布和人体热像质感，又不被伪标签毛刺误导。

#### 损失函数与训练/导出流水线
- `train_scene.py`：
  - 语义分割：`CrossEntropyLoss(ignore_index=-100)`（含类别权重平衡床/人少像素） + Soft Dice Loss（仅作用于有效像素）；
  - 中心与头点热图：Focal / BCEWithLogitsLoss；
  - 实例偏移场：仅在有实例归属的人体像素上计算 Smooth L1 Loss；
  - 导出的 `thermal_scene_v1.onnx` 使用 opset 17/18 静态/半静态 shape 并自动跑 PyTorch vs ORT 最大绝对误差校验（`max_abs_diff < 1e-4`）。
- `train_action.py`（**纯仿真端到端轨迹训练，保持 3 段实拍为零样本测试** — *设计决定*）：
  - 为避免 `135208` 唯一真实跌倒发生泄漏、以及旧几何规则在 `top_down` 模式下缺少 `"SITTING"` 且自带 372~456 次抖动污染伪标签，`ThermalActionNet` v1 **严格使用物理增强仿真序列**（覆盖 `side_angled` 与 `top_down` 四姿态、`bed_care` 照护动作、透视/侧向跌倒与硬负样本），**先通过已冻结的 `ThermalSceneNet + MlThermalDetector + MultiPersonTracker` 提取真实检测框与 `TrackSample` 滑窗**，再将轨迹按 IoU/质心匹配到仿真帧级真值标签进行训练；
  - 姿态头使用带类别均衡的 `CrossEntropyLoss`，动作头使用 `BCEWithLogitsLoss`（对稀少跌倒帧加正样本权重）；
  - 按独立序列切分验证集评估 4 类姿态 Macro-F1 与跌倒检测召回率/误报率，导出 `thermal_action_v1.onnx` 并校验 ORT 数值一致性。
  - 若未来公司补充了经人工核对动作标签的真实片段（`data/ml_annotations/`），`train_action.py` 预留 `--real-annotations` 参数可直接并入微调。

#### 后续公司低成本人工微调闭环（`export_prelabels.py`）
1. 现场新录多场景 `.bin` 后，运行：
   `python scripts/ml_train/export_prelabels.py --input data/samples/<新场景> --out data/ml_annotations/<批次回次> --stride 10`
2. 脚本自动跳过贴脸帧并用现有 `v1` 模型生成预标包（每帧包含直观伪彩对比图 `raw_vis.png`、单通道类别掩码 `mask.png` 颜色约定 `0=黑(背景), 1=青(床), 2=红(人)`、实例与动作 `meta.json`）。
3. 公司标注同事只需在常规画图/标注工具里花 **1~2 人天**对预标出错的 **300~500 帧**擦改掩码与勾选动作，执行同一条重训命令即可覆盖更新 `models/*.onnx`，业务代码一行不改。

---

## 6. 留给实现者自行决策的细节（Left to the Builder）

以下细节不影响对外契约、安全护栏与验收指标，实现者可在开发阶段按实测表现自行微调：
* `ThermalSceneNet` 与 `ThermalActionNet` 的具体学习率调度（如 CosineAnnealingLR）、Batch Size、Epoch 数、各损失子项权重配比及数据增强具体概率；
* `ThermalSceneNet` 实例投票偏移归属中，小面积孤立边缘碎片清理与最小像素门槛微调；
* `scripts/ml_train/` 内部训练日志格式、检查点目录管理（须确保写入 `.gitignore` 覆盖路径或临时目录，不把大 checkpoint 留在 Git 跟踪树内）；
* Web 画布上 `人床分离叠加层` 的青色/高亮轮廓配色、透明度与面板控件排版 CSS 细节（需遵循 `styles.css` 现有深色控制台风格）。

---

## 7. 验收与验证标准（Verification）

1. **既有测试 100% 零回归**：
   - `python -m pytest tests_unit/` 原有 99 项单元测试在默认配置下全部通过（含 `test_analytics.py`、`test_bed_calibrator.py`、`test_evaluation_and_fixes.py` 中的 `run_algorithm_stress_suite()`、`test_install_check.py`、`test_radar_fusion.py`、`test_viewer.py`）。
2. **新增 ML 内核单元测试全绿（`tests_unit/test_ml_kernel.py`）**：
   - `ThermalFeatureExtractor` 6 通道输出维度/数值范围、冷房适配、贴脸帧拦截与 `bed_memory` 慢衰减验证；
   - `ml_runtime` ONNX 加载校验、缺失 `onnxruntime` 或模型文件时的优雅回退 `heuristic` 验证；
   - `MlThermalDetector`：离床后余温床垫不误检为人（分离进 `bed_mask`）、吊顶灯不误检为人、近距双人粘连拆分、冬衣头+手不误拆；
   - `MlActionClassifier` + `FallDetector`：4 类姿态识别稳定性、地面跌倒确认、卧床豁免、弯腰负样本不误报、缺检滑行帧不误确认；
   - `person_matte` 接入 `person_prob_map` 剔除床余温、`AnalyticsConfig` 配置持久化（`perception_backend` 等）、`server` 与 `compact_live_analytics` 响应格式、`build_linux.py` 成功打包并包含模型与 `onnxruntime` 依赖。
3. **模型体积、数值一致与纯 CPU 耗时门禁**：
   - `thermal_scene_v1.onnx` ≤ 2.0 MB，`thermal_action_v1.onnx` ≤ 0.5 MB；
   - PyTorch 与 ONNX Runtime 推理数值偏差 `max_abs_diff < 1e-4`；
   - CPU 单线程（`intra_op_num_threads=1`）下 `ThermalAnalyticsPipeline.process_frame(..., extract_matte=False)` 中位耗时 **≤ 12.0 ms/帧**。
4. **离线 A/B 对比实测验收（生成 `reports/ml_kernel_v1_ab_benchmark.md` 与可视化拼图 PNG）**：
   - 在 5 套仿真场景 + 6 项反例压测（`run_algorithm_stress_suite()`）上，`ml` 模式全部通过；
   - 在 3 段真实 12/16 数据集上按 **5.6 节权威 `mount_mode` 与 `BedROI` 口径**对比 `heuristic` vs `ml`：
     - `1011_1031`（`top_down`）与 `135110`（`side_angled`）确认跌倒误报为 `0`，`135208`（严格留出零样本测试，`side_angled`）在 `13:58:03~13:58:23` 区间真实跌倒稳定检出且误报为 `0`；
     - 原始姿态抖动次数较纯几何基线显著下降，在 `1011_1031` 的厚被漏检、单双人拆并错及 `135208` 的露脚误拆/空房余温误检上明显改善；
     - 输出直观四联可视化拼图（**原始热像 / 模型预测床与余温掩码 / 模型预测纯净人体掩码 / 实例框+姿态动作**），供用户目视确认“人物与床已明确分开”。
