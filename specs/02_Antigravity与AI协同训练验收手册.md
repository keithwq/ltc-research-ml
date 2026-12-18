# 固定款 Antigravity 与 AI 协同训练验收手册

- **适用范围**：接收现场交接的 `YYYYMMDD_固定款测试数据包` 后，基于 **`D:\dev\research\mi1602-ltc-ml`**（数据与实验仓）+ **`D:\dev\code\train-workbench`**（本地标注与训练工作台 `http://127.0.0.1:8769`），完成数据体检、床区与关键点/动作标注、模型微调、6 门禁 A/B 验收与权重发布。
- **使用原则**：图形化标注与后台训练均可在本地工作台 `:8769` 完成，也可直接把下方对应阶段的 CLI 指令发给 AI 执行；留出测试集 `holdout_eval/` 在接口与脚本两级强制物理隔离（读写接口返回 HTTP `403` / 抛出异常）。

---

## 一、接包入库检查（发指令前先核 4 件事）

收到现场交接的 `YYYYMMDD_固定款测试数据包` 后，按以下规则放好文件：

1. `□` 确认包内包含 `01_常规测试采集集`、`02_独立留出测试集`、`03_纸质记录表拍照` 三个子目录；
2. `□` 将 `01_常规测试采集集\` 下的各条录像文件夹复制到：`D:\dev\research\mi1602-ltc-ml\datasets\train_batches\`；
3. `□` 将 `02_独立留出测试集\` 下的各条录像文件夹单独复制到：`D:\dev\research\mi1602-ltc-ml\datasets\holdout_eval\`（**硬红线：绝不可放入 `train_batches\` 或 `annotations\`**）；
4. `□` 将 `03_纸质记录表拍照\` 复制到 `D:\dev\research\mi1602-ltc-ml\experiments\YYYYMMDD_batch\paper_records\` 留档备查，并在 `D:\dev\research\mi1602-ltc-ml\datasets\DATASET_REGISTRY.md` 补齐台账。

---

## 二、五步标准执行流（直接复制指令发给 AI）

### 第 1 步：启动工作台完成数据体检与 BedROI 标定

1. 启动本地训练与标注工作台（仅监听回环地址 `127.0.0.1:8769`）：
   ```powershell
   D:\dev\code\train-workbench\.venv\Scripts\python.exe D:\dev\code\train-workbench\scripts\run_workbench.py --open-browser
   ```
2. 在 **Tab 1（数据集与床区 BedROI）** 逐个选中 `train_batches/` 下的新批次：
   - 点击 **`体检 (CRC/噪点)`**，确认 `CRC` 无报错、有效帧数完整、时域底噪健康；
   - 拖动热像帧条，用矩形或多边形工具贴合实际床面划定 **`BedROI`**，选定 `mount_mode`（`top_down` / `side_angled`）与 `device_profile`（`fixed_dual_modal` / `portable_ir_service`），点击 **`保存数据集配置`**（写入 `D:\dev\research\mi1602-ltc-ml\datasets\dataset_configs.json`）。
3. `holdout_eval/` 下的留出集可只读预览帧图与跑健康体检，**严禁配置写入、抽帧或参与训练**（系统会自动拦截返回 403）。

---

### 第 2 步：场景分割 + 双人头肩点 + 动作时序标注

1. **场景分割与头肩关键点（Tab 2）**：
   - 在 Tab 1 点击 **`抽取 6ch 关键帧去标注`**（或在 Tab 4 运行批量抽帧），工作台会按状态时序生成包含 6 通道时序特征包 `features.npz` 的样本目录到 `D:\dev\research\mi1602-ltc-ml\datasets\annotations\scene\`；
   - 在 Tab 2 使用画笔/多边形/矩形修正像素掩码（`0=背景`、`1=床铺(蓝)`、`2=人体(橙)`），并针对贴身护理（D1/D3）或单人画面用 **`P1/P2 中心/头部 [4-7]`** 标定双人中心与头部点位，按 `Ctrl+S` 保存并标记核验。
2. **动作时序与边角 SOP 标注（Tab 3）**：
   - 在 Tab 3 选中非留出训练集，点击 **`扫描追踪 ID`**（可填 `0` 匹配单人全局轨迹）；
   - 拖动播放器起止帧添加 **姿态区间**（`STANDING` / `SITTING` / `LYING_IN_BED` / `LYING_FLOOR`）与 **瞬时事件锚点**（`fall_impact` / `fall_down` / `bed_care`），勾选边角动作 SOP Checklist，点击 **`保存动作标注 JSON`**（写入 `D:\dev\research\mi1602-ltc-ml\datasets\annotations\actions\`）。

---

### 第 3 步：一键训练双模型并导出至候选目录

可在 **Tab 4（训练控制台）** 依次点击训练，或复制以下 CLI 指令发给 AI（候选产物统一输出到 `D:\dev\code\train-workbench\artifacts\candidate_models\`，不直接污染线上模型）：

```text
请使用 D:\dev\code\train-workbench\.venv\Scripts\python.exe 执行固定款双模型微调与 ONNX 导出（候选权重输出到 D:\dev\code\train-workbench\artifacts\candidate_models\）：
1. 运行 D:\dev\code\train-workbench\src\ml_train\train_scene.py --samples-root D:\dev\research\mi1602-ltc-ml\datasets\train_batches --real-annotations D:\dev\research\mi1602-ltc-ml\datasets\annotations\scene --out-model D:\dev\code\train-workbench\artifacts\candidate_models\thermal_scene_v1.onnx --manifest D:\dev\code\train-workbench\artifacts\candidate_models\model_manifest.json；
2. 场景模型通过后，运行 D:\dev\code\train-workbench\src\ml_train\train_action.py --scene-model D:\dev\code\train-workbench\artifacts\candidate_models\thermal_scene_v1.onnx --real-annotations D:\dev\research\mi1602-ltc-ml\datasets\annotations\actions --out-model D:\dev\code\train-workbench\artifacts\candidate_models\thermal_action_v1.onnx --manifest D:\dev\code\train-workbench\artifacts\candidate_models\model_manifest.json；
3. 完成后汇报 model_manifest.json 中的 6ch features.npz 使用数、真实动作时序窗数、模型体积与 ORT 误差。
```

**你的核对点**：
- `thermal_scene_v1.onnx` 体积 **`≤ 2.0 MB`**；`thermal_action_v1.onnx` 体积 **`≤ 0.5 MB`**；无外部 `.onnx.data` 侧车文件；
- 数值误差均 **`< 1e-4`**，`holdout_real_leakage = 0`。

---

### 第 4 步：执行 6 门禁 A/B 对比评测与全量回归

在 **Tab 4** 点击 **`启动 A/B 全量评测`**，或让 AI 执行：

```text
请执行第 4 步全量验收与 A/B 对比：
1. 使用 D:\dev\code\train-workbench\.venv\Scripts\python.exe 运行 D:\dev\code\train-workbench\src\ml_train\benchmark_ab.py --models-dir D:\dev\code\train-workbench\artifacts\candidate_models --exp-id <日期>_eval（自动扫描 datasets\holdout_eval\ 全部独立留出集并输出 eval_report.json 与 4 列对比图组）；
2. 运行全量单元测试：python -m unittest discover -s D:\dev\code\ts\tests_unit -v 与 D:\dev\code\train-workbench\.venv\Scripts\python.exe -m unittest discover -s D:\dev\code\train-workbench\tests_unit -v。
```

---

### 第 5 步：按 6 项硬门禁拍板（工作台核验签字或丢弃候选）

打开工作台 **Tab 5（A/B 评测与门禁发布）**（或在 `D:\dev\research\mi1602-ltc-ml\experiments\<日期>_eval\` 打开 `eval_report.json` 与四列图组），逐项核对以下 **6 条一票否决项**（未满足 Gate 1~5 或未勾选 Gate 6 人工签字时，发布按钮保持锁定）：

| 序号 | 验收硬门禁 | 合格标准 | 核对 |
| :---: | :--- | :--- | :---: |
| 1 | `Gate 1` 导出体积与 ORT 校验 | Scene `≤ 2.0 MB`、Action `≤ 0.5 MB`、无 `.onnx.data`、ORT 推理通过 | `□` |
| 2 | `Gate 2` 确定性压测与单测 | `run_algorithm_stress_suite` ≥ Heuristic 且全 PASS，三仓单测 100% 通过 | `□` |
| 3 | `Gate 3` 零样本留出集实测 | `holdout_eval/`（含 `135208` 与新增留出集）跌倒准确检出且人床分离正常 | `□` |
| 4 | `Gate 4` 全流水线 CPU 延迟预算 | `median ≤ 25.0 ms/帧`、`p95 ≤ 45.0 ms/帧`（单线程目标中位 `≤ 12.0 ms/帧`） | `□` |
| 5 | `Gate 5` 留出集物理隔离零泄漏 | `manifest.holdout_real_leakage == 0` 且 `annotations/` 零留出集引用 | `□` |
| 6 | `Gate 6` 四列分离图组人工抽检 | 勾选确认无大面积“人床反转”、无吊顶灯/冷却余温误标为人 | `□` |

- **6 项全部通过 → 在 Tab 5 勾选确认后点击 `发布候选 ONNX 至 ts 与 sanjia`**（或运行 `publish_models.py --src-models-dir D:\dev\code\train-workbench\artifacts\candidate_models`），生成 `summary.md` 并按 `AGENTS.md` 提交 Git（严禁提交 `.venv`、`.bin`、`*.npz` 与 `artifacts/`）。
- **任意 1 项未通过 → 保持未发布状态**，留存 `experiments/<日期>_eval/` 报告并定位需补标的片段。

---

## 三、版本迭代留档模板（由 AI 生成后存入 `experiments/<日期>_eval/summary.md`）

```markdown
# 固定款模型迭代记录：EXP-YYYYMMDD-01

- **日期 / 负责人**：YYYY-MM-DD / ________
- **对应现场数据包**：`YYYYMMDD_固定款测试数据包`
- **Git Commit（`research` / `train-workbench` / `ts`）**：`________`
- **本次新增数据**：常规录像 ____ 条 / 人工改错 `datasets/annotations/` ____ 帧 / 独立留出集 ____ 条
- **留出集隔离确认**：[x] 已核验未进入训练与预标注

## 核心指标对比（改前基线 vs 本次新版）

| 评测项 | 改前基线 | 本次新版 | 结论 |
| :--- | :---: | :---: | :---: |
| 11 项确定性压测 | 11 / 11 | __ / 11 | |
| 全量单元测试 (`unittest`) | 通过 | | |
| 全流水线中位延迟 (ms/帧) | | | |
| `1011_1031` 跌倒误报 | 0 | | |
| `135208` 留出跌倒确认帧 | 3637 | | |
| 新增独立留出集表现 | | | |

## 最终结论
- [ ] 通过门禁，已发布到 `code/ts` 并同步 `code/sanjia`
- [ ] 未通过门禁，未发布（原因与下轮行动：________________）
```
