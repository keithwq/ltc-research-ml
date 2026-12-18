# 人工真值标注目录（`datasets/annotations/`）

本目录存放经人工核对修改后的标准训练真值包。

## 场景分割与人体中心标注包规范
每个样本以 `<dataset_id>_<frame_idx:05d>` 命名子目录，包含：
- `raw_vis.png`：160×120 灰度参考图
- `mask.png`：160×120 单通道 `uint8` 掩码（**硬边无抗锯齿**，像素值仅允许 `0` = 背景、`1` = 床与余温、`2` = 人体）
- `overlay_preview.png`：人工目视叠加预览图
- `meta.json`：包含 `dataset_name`、`mount_mode`、`frame_idx` 等元信息

> **硬红线**：此目录下绝不可出现来自 `holdout_eval/` 或包含 `135208` 的样本目录。
