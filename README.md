# `mi1602-ltc-ml` — 热成像长护险模型研究与实验仓库

本仓库位于 `d:\dev\research\mi1602-ltc-ml`，专门承接 MI1602 + K6 雷达长护险算法的 **采集规范、分级数据集、人工真值标注与多轮实验验收账本**。

## 目录结构

```text
research/mi1602-ltc-ml/
├── specs/                        # 现场测试与录制执行手册 (01 / 01B)、协同训练验收 SOP (02)、90 条实拍清单与 ML 规格书
├── datasets/
│   ├── DATASET_REGISTRY.md       # 数据集台账（机位模式、BedROI、训练集/留出集边界登记）
│   ├── train_batches/            # 常规采集批次（严禁混入留出集；本地 .bin 不入 Git）
│   ├── holdout_eval/             # 独立留出测试集（硬隔离目录，严禁用于训练或预标注）
│   └── annotations/              # 人工修正掩码与动作区间真值（raw_vis/mask/meta）
└── experiments/                  # 历次数据体检报告、v1 A/B 对比评测与迭代 summary 归档
```

## 关联代码仓

- 训练与导出工具链：`d:\dev\code\train-workbench`
- 现场采集与推理运行时：`d:\dev\code\ts`
- 对外演示与三方核验平台：`d:\dev\code\sanjia`
