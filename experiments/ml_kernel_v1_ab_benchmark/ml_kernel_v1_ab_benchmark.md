# MI1602 Lightweight ML Kernel v1 — Heuristic vs ML A/B Benchmark

Generated: `2026-12-16T15:33:11.240573+00:00`

## 1. Deterministic Algorithm Stress Suite (`run_algorithm_stress_suite`)

| Backend | All Passed | Passed / Total Cases |
|---|---|---|
| `heuristic` | `True` | 11 / 11 |
| `ml` (ONNX v1) | `True` | 11 / 11 |

## 2. Real Dataset A/B Benchmark (Including 100% Zero-Shot Holdout `135208`)

| Dataset | Mode / SKU | Backend | Frames | Median ms | P95 ms | Falls | Bed Occ % | Avg ML Bed px | Service Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `ASH01202_20261216_1011_1031` | `top_down / fixed_dual_modal` | `heuristic` | 11297 | 4.42 | 6.95 | 1 | 65.8% | 0 | `VERIFIED_GENUINE` |
| `ASH01202_20261216_1011_1031` | `top_down / fixed_dual_modal` | `ml` | 11297 | 11.19 | 14.15 | 0 | 62.7% | 4026 | `VERIFIED_GENUINE` |
| `ASH01202_20261216_135110` | `side_angled / fixed_dual_modal` | `heuristic` | 581 | 4.38 | 7.00 | 0 | 98.9% | 0 | `SUSPECT_FAKE_SERVICE_SHORT_VISIT` |
| `ASH01202_20261216_135110` | `side_angled / fixed_dual_modal` | `ml` | 581 | 10.98 | 13.73 | 0 | 98.9% | 4852 | `SUSPECT_FAKE_SERVICE_SHORT_VISIT` |
| `ASH01202_20261216_135110` | `side_angled / portable_ir_service` | `ml` | 581 | 10.12 | 12.84 | 0 | 0.0% | 5357 | `SUSPECT_FAKE_SERVICE_SHORT_VISIT` |
| `ASH01202_20261216_135208` | `side_angled / fixed_dual_modal` | `heuristic` | 4281 | 4.24 | 6.52 | 1 | 69.1% | 0 | `SUSPECT_FAKE_SERVICE_NO_CAREGIVER` |
| `ASH01202_20261216_135208` | `side_angled / fixed_dual_modal` | `ml` | 4281 | 10.82 | 13.48 | 1 | 67.7% | 5572 | `SUSPECT_FAKE_SERVICE_NO_CAREGIVER` |

### Holdout `ASH01202_20261216_135208` Fall Event Timestamps

- **`heuristic`**: `[{'event_type': 'FALL_SUSPECTED', 'frame_index': 3592, 'wall_time': '13:58:06', 'timestamp_s': 364.7, 'detail': '目标 ID#25 出现快速下坠与倒地姿态（下坠评分 1.00，姿态 0.71）'}, {'event_type': 'FALL_CONFIRMED', 'frame_index': 3632, 'wall_time': '13:58:10', 'timestamp_s': 368.7, 'detail': '目标 ID#25 跌倒后在地面滞留 2.1s 未起身（综合置信度 95%，长宽比 0.37→0.73）'}, {'event_type': 'FALL_RECOVERED', 'frame_index': 3742, 'wall_time': '13:58:21', 'timestamp_s': 380.0, 'detail': '目标 ID#25 已连续直立恢复 2.0s'}]`
- **`ml`**: `[{'event_type': 'FALL_SUSPECTED', 'frame_index': 3592, 'wall_time': '13:58:06', 'timestamp_s': 364.7, 'detail': '目标 ID#35 出现快速下坠与倒地姿态（下坠评分 0.75，姿态 0.87）'}, {'event_type': 'FALL_CONFIRMED', 'frame_index': 3637, 'wall_time': '13:58:11', 'timestamp_s': 369.2, 'detail': '目标 ID#35 跌倒后在地面滞留 2.1s 未起身（综合置信度 81%，长宽比 0.38→0.72）'}, {'event_type': 'FALL_RECOVERED', 'frame_index': 3742, 'wall_time': '13:58:21', 'timestamp_s': 380.0, 'detail': '目标 ID#35 已连续直立恢复 2.0s'}]`

## 3. Visual Person / Bed Separation Contact Sheets

- `separation_contact_sheet_1011_topdown.png` (`top_down` canonical polygon)
- `separation_contact_sheet_135110_portable.png` (`portable_ir_service` zero-ROI)
- `separation_contact_sheet_135208_holdout_fall.png` (`135208` zero-shot fall holdout)
