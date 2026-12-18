# 固定款 Antigravity 与 AI 协同训练验收手册

- **适用范围**：接收现场交接的 `YYYYMMDD_固定款测试数据包` 后，基于 **`D:\dev\research\mi1602-ltc-ml`**（数据与实验仓）+ **`D:\dev\code\train-workbench`**（训练工作台仓）借助 AI 助手完成数据体检、预标注挑错、模型微调、A/B 验收与权重发布。
- **使用原则**：所有命令行与训练脚本均交由 AI 助手执行；你只需按以下 5 步**放好文件 → 复制标准指令发给 AI → 按验收红线拍板**。

---

## 一、接包入库检查（发指令前先核 4 件事）

收到现场交接的 `YYYYMMDD_固定款测试数据包` 后，按以下规则放好文件：

1. `□` 确认包内包含 `01_常规测试采集集`、`02_独立留出测试集`、`03_纸质记录表拍照` 三个子目录；
2. `□` 将 `01_常规测试采集集\` 下的各条录像文件夹复制到：`D:\dev\research\mi1602-ltc-ml\datasets\train_batches\`；
3. `□` 将 `02_独立留出测试集\` 下的各条录像文件夹单独复制到：`D:\dev\research\mi1602-ltc-ml\datasets\holdout_eval\`（**硬红线：绝不可放入 `train_batches\` 或 `annotations\`**）；
4. `□` 将 `03_纸质记录表拍照\` 复制到 `D:\dev\research\mi1602-ltc-ml\experiments\YYYYMMDD_batch\paper_records\` 留档备查，并在 `D:\dev\research\mi1602-ltc-ml\datasets\DATASET_REGISTRY.md` 补齐台账。

---

## 二、五步标准执行流（直接复制指令发给 AI）

### 第 1 步：数据体检与基线跑批

把下方指令复制到 Antigravity 对话框发给 AI（把 `<日期>` 换成当天日期，如 `20261217`）：

```text
请对本次新入库的固定款测试数据执行第 1 步体检：
1. 对 D:\dev\research\mi1602-ltc-ml\datasets\train_batches\ 中新增目录和 D:\dev\research\mi1602-ltc-ml\datasets\holdout_eval\ 运行 D:\dev\code\ts\scripts\inspect_data.py，检查每条录像的帧数、38720B 完整性、CRC 通过率和丢帧情况；
2. 用当前默认算法对新增数据跑 D:\dev\code\ts\scripts\diagnose_dataset.py --auto-bed --mode auto，报告输出到 D:\dev\research\mi1602-ltc-ml\experiments\<日期>_check\；
3. 汇总一份简洁清单告诉我：哪些录像合格可用、哪些属于废片需要剔除或补拍、当前版本在哪些录像上出现了余温误检/多人粘连/跌倒误漏报。
```

**你的动作**：
- 看 AI 返回的废片清单：如果有坏帧/贴脸/时长不够的废片，让 AI 直接移出 `datasets\train_batches\`，并通知现场补拍。

---

### 第 2 步：导出错帧预标注包并完成人工改错

把下方指令发给 AI：

```text
请执行第 2 步预标注导出（严禁包含任何 holdout_eval 和 135208 留出集数据）：
1. 使用 D:\dev\code\train-workbench\.venv\Scripts\python.exe 运行 D:\dev\code\train-workbench\scripts\export_prelabels.py，优先从第 1 步出现余温误检、厚被漏检、贴身多人粘连的常规录像中抽取关键帧，导出到 D:\dev\code\train-workbench\artifacts\prelabels\；
2. 导出完成后告诉我样本总数和文件夹路径。
```

**你的动作**：
1. 打开 `D:\dev\code\train-workbench\artifacts\prelabels\`，浏览各样本里的 **`overlay_preview.png`**（蓝色 = 床与余温，橙色 = 人体）；
2. 挑出画错的样本，修改对应 **`mask.png`**（硬边无抗锯齿，像素值仅允许 `0`=背景、`1`=床与余温、`2`=人体；如需改图工具或批量辅助修正，可直接让 AI 协助处理）；
3. 将改好核对无误的样本目录复制到 **`D:\dev\research\mi1602-ltc-ml\datasets\annotations\`**。

> **校验指令（放入 `datasets\annotations\` 后发给 AI）**：
> ```text
> 请检查 D:\dev\research\mi1602-ltc-ml\datasets\annotations\ 下所有样本：确认分辨率均为 160x120、mask.png 像素值仅包含 {0,1,2}、且绝对没有混入任何留出集数据。如有异常直接列出目录名。
> ```

---

### 第 3 步：一键训练固定款双模型并导出 ONNX

确认第 2 步校验全通过后，复制下方指令发给 AI：

```text
请使用 D:\dev\code\train-workbench\.venv\Scripts\python.exe 执行固定款双模型微调与 ONNX 导出（候选权重输出到 D:\dev\code\train-workbench\artifacts\models\）：
1. 运行 D:\dev\code\train-workbench\scripts\train_scene.py --samples-root D:\dev\research\mi1602-ltc-ml\datasets\train_batches --real-annotations D:\dev\research\mi1602-ltc-ml\datasets\annotations（确保所有留出集不参与训练）；
2. 场景模型导出通过后，接着运行 D:\dev\code\train-workbench\scripts\train_action.py；
3. 完成后汇报 D:\dev\code\train-workbench\artifacts\models\model_manifest.json 中的模型体积、PyTorch vs ONNX 最大误差、单线程 CPU 延迟和训练耗时。
```

**你的核对点**：
- `thermal_scene_v1.onnx` 体积 **`≤ 2.0 MB`**，单线程延迟 **`≤ 6.0 ms`**；
- `thermal_action_v1.onnx` 体积 **`≤ 0.5 MB`**；
- 两个模型的数值误差均 **`< 1e-4`**。

---

### 第 4 步：执行 A/B 对比评测与全量回归

复制下方指令发给 AI：

```text
请执行第 4 步全量验收与 A/B 对比：
1. 使用 D:\dev\code\train-workbench\.venv\Scripts\python.exe 运行 D:\dev\code\train-workbench\scripts\benchmark_ab.py（输出到 D:\dev\research\mi1602-ltc-ml\experiments\<日期>_eval\）；
2. 在 D:\dev\research\mi1602-ltc-ml\datasets\holdout_eval\ 中的独立留出集上，分别用 heuristic 和新版 ml 跑对比评测；
3. 运行全量单元测试：python -m unittest discover -s D:\dev\code\ts\tests_unit -v 与 D:\dev\code\train-workbench\.venv\Scripts\python.exe -m unittest discover -s D:\dev\code\train-workbench\tests_unit -v；
4. 将本轮 A/B 对比表、新增留出集结果和人床分离对比拼图整理到 D:\dev\research\mi1602-ltc-ml\experiments\<日期>_eval\，并按验收门禁逐项列出“通过/不通过”。
```

---

### 第 5 步：按硬门禁拍板（发布入库或丢弃候选）

打开 AI 给出的评测表与人床分离拼图，逐项核对以下 **6 条一票否决项**：

| 序号 | 验收硬门禁 | 合格标准 | 核对 |
| :---: | :--- | :--- | :---: |
| 1 | 11 项确定性压测 | `11 / 11` 全部通过 | `□` |
| 2 | 全量单元测试 | `ts` + `train-workbench` + `sanjia` 单测 100% 通过 | `□` |
| 3 | 全流水线单线程延迟 | 中位耗时 **`≤ 12.0 ms/帧`** | `□` |
| 4 | 固定款原留出集表现 | `135208` 跌倒准确检出与恢复；`1011_1031` 跌倒误报 **`= 0`** | `□` |
| 5 | 新增独立留出集表现 | 跌倒/离床/多人拆框整体优于或持平改前基线，无严重新误报 | `□` |
| 6 | 人床分离拼图肉眼抽检 | 无大面积“人床反转”，吊顶灯/暖气未被标成人，离床余温未被标成人 | `□` |

- **6 项全部打勾 → 发指令一键发布到 `ts` / `sanjia` 并归档**：
  ```text
  本轮验收全部通过。请运行 D:\dev\code\train-workbench\.venv\Scripts\python.exe D:\dev\code\train-workbench\scripts\publish_models.py 把通过门禁的 ONNX 权重与 model_manifest.json 发布到 code/ts 并同步 code/sanjia，复跑三仓全量单测，并生成 D:\dev\research\mi1602-ltc-ml\experiments\<日期>_eval\summary.md 迭代记录表后提交各仓 Git（不要提交 .venv 或 .bin 文件）。
  ```
- **任意 1 项未通过 → 发指令留存失败报告、不污染代码仓**：
  ```text
  本轮验收未通过（不通过项：____）。不要发布候选权重到 code/ts；保留 D:\dev\research\mi1602-ltc-ml\experiments\<日期>_eval\ 失败报告，并列出主要失败片段和下一轮需要补充改错的方向。
  ```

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
