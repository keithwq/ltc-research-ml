# Lightweight ML Kernel (Person/Bed Separation & Temporal Action) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the pure-geometry human detection/splitting and posture/fall heuristics in `src/thermal_kit/analytics/` with two native `160×120` ONNX Runtime CPU models (`ThermalSceneNet` for pixel-level background/bed/person separation + learned instance splitting, and `ThermalActionNet` for track-level 4-class posture + fall/care recognition), ship runnable v1 `.onnx` weights via an isolated Python 3.12 training pipeline, support both `fixed_dual_modal` (IR+K6 bedside-wall) and `portable_ir_service` (IR-only zero-calibration anti-fake-service) profiles, and verify zero regression across all 99 existing tests plus quantitative & visual A/B benchmarks.

**Architecture:** A shared pure-NumPy 6-channel spatiotemporal feature frontend (`ml_features.py`) feeds `ThermalSceneNet` (`ml_detector.py`, Tiny Depthwise-Separable UNet + Center/Head/Offset heads) to produce mutually exclusive `person_mask` / `bed_mask` and `Detection` instances with `ml_bed_overlap`. Confirmed `Track` histories feed `ThermalActionNet` (`ml_action.py`, 3-layer causal dilated 1D-TCN over `16×18` windows) to supply posture and fall probabilities into existing deterministic safety state machines (`behavior.py`, `compliance.py`, `fusion.py`). Runtime inference uses single-threaded `onnxruntime` CPU with automatic fallback to `ThermalHumanDetector` (`heuristic`), while training runs in an isolated `.venv-train` (Python 3.12 + CPU PyTorch) with sequence-level anti-leakage splits keeping `ASH01202_20261216_135208` 100% held out.

**Tech Stack:** Python 3.11+ runtime (`numpy`, `onnxruntime>=1.18`, `aiohttp`, `pillow`), isolated Python 3.12 training env (`.venv-train` via `uv`: CPU `torch`, `onnx`, `onnxscript`), vanilla JS/HTML/CSS (`Canvas 2D`), `pytest` / `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-16-lightweight-ml-kernel-design.md`

## Global Constraints

- Native sensor resolution is fixed at `160 × 120` (`HEIGHT = 120, WIDTH = 160`); never upsample inputs to `320×320` or `640×640`.
- Runtime code under `src/thermal_kit/` must stay Python 3.11+ compatible (no PEP 701 f-strings with reused quotes/backslashes) and must never import `torch` or training-only packages.
- Single-threaded CPU inference (`intra_op_num_threads=1, inter_op_num_threads=1`); FP32 weight caps: `thermal_scene_v1.onnx <= 2.0 MB`, `thermal_action_v1.onnx <= 0.5 MB`; PyTorch vs ONNX Runtime parity `max_abs_diff < 1e-4`; pipeline `process_frame(..., extract_matte=False)` median CPU latency `<= 12.0 ms/frame`.
- All 99 existing tests in `tests_unit/` must remain green under default `perception_backend="auto"`, and `Detection.bed_overlap` remains strictly computed against `cfg.bed_roi` (`0.0` when `bed_roi is None`).
- `FallDetector` deterministic safety guards (`missed_frames > 0` coasting freeze, `bed_overlap >= bed_enter_overlap` in-bed exclusion, `was_upright_or_bed`, `fall_confirm_s`, `fall_min_confirm_hits`, `fall_max_immobile_step_s`, `fall_recovery_s`) must never be bypassed.
- `ASH01202_20261216_135208` is strictly held out (0 frames used in training `ThermalSceneNet` or `ThermalActionNet`); `ThermalActionNet` v1 trains only on synthetic trajectories run through frozen `ThermalSceneNet + MlThermalDetector + MultiPersonTracker`.
- Frontend `src/thermal_kit/web/app.js` must forbid optional chaining `?.` and nullish coalescing `??`, use relative URLs without leading `/`, pass `node --check`, and keep `.stage-actions` at exactly 5 buttons (`tests_unit/test_viewer.py`).
- `.venv-train/` and training checkpoints (`scripts/ml_train/_work/`) must be gitignored and excluded from `scripts/build_linux.py`.

## Review Focus

1. **Mid-stream backend & profile switching (`update_config`)**: switching `perception_backend` (`ml` ↔ `heuristic`) or `device_profile` (`fixed_dual_modal` ↔ `portable_ir_service`) on a live pipeline must cleanly rebind `pipe.detector` and produce valid outputs without stale state crashes. *(Pinned in Task 3)*
2. **Missing/corrupted ONNX weights or absent `onnxruntime`**: under both `perception_backend="auto"` and `"ml"`, `ThermalAnalyticsPipeline` must never crash; it must gracefully fall back to `heuristic` and report `engine_backend == "heuristic"`. *(Pinned in Task 2 & Task 3)*
3. **Cooling mattress residual warmth with `bed_roi=None` (portable zero-calibration mode)**: vacated warm mattress must separate into `bed_mask` (`bed_pixels > 0`) and produce `person_count == 0` instead of a ghost person or fake caregiver. *(Pinned in Task 2 & Task 5)*
4. **Short-history cold start (`hits < 16`) & coasting frames (`missed_frames > 0`) in `ThermalActionNet`**: left-padding with `valid_hit=0.0` and freezing `FallDetector` immobility timers on coasting frames must keep `CF1_FALL_COASTING_GUARD` passing without NaNs or early confirmation. *(Pinned in Task 2 & Task 3)*
5. **Rotated / horizontally flipped Web canvas rendering of `40×30` `scene_separation` overlay**: sensor-space mask rendering must respect `rotation` and `flipH` while keeping `.stage-actions` at 5 buttons and zero `?.` / `??` syntax. *(Pinned in Task 6)*

---

## File Map

- **Create (runtime):**
  - `src/thermal_kit/analytics/ml_features.py` — 6-channel spatiotemporal physical feature frontend (`ThermalFeatureExtractor`)
  - `src/thermal_kit/analytics/ml_runtime.py` — lazy single-thread ONNX Runtime session loader & manifest verifier
  - `src/thermal_kit/analytics/ml_detector.py` — `MlThermalDetector` (`ThermalSceneNet` inference, person/bed separation, learned offset instance splitting)
  - `src/thermal_kit/analytics/ml_action.py` — `MlActionClassifier` (`16×18` track window packer & `ThermalActionNet` batch inference)
  - `src/thermal_kit/analytics/models/thermal_scene_v1.onnx`, `thermal_action_v1.onnx`, `model_manifest.json`
- **Modify (runtime & build):**
  - `.gitignore`
  - `src/thermal_kit/analytics/config.py`
  - `src/thermal_kit/analytics/detector.py`
  - `src/thermal_kit/analytics/tracker.py`
  - `src/thermal_kit/analytics/behavior.py`
  - `src/thermal_kit/analytics/person_matte.py`
  - `src/thermal_kit/analytics/bed_calibrator.py`
  - `src/thermal_kit/analytics/pipeline.py`
  - `src/thermal_kit/analytics/__init__.py`
  - `src/thermal_kit/server.py`
  - `src/thermal_kit/web/index.html`, `src/thermal_kit/web/app.js`, `src/thermal_kit/web/styles.css`
  - `scripts/build_linux.py`
- **Create (training & benchmark):**
  - `scripts/ml_train/__init__.py`
  - `scripts/ml_train/models_torch.py`
  - `scripts/ml_train/synth_generator.py`
  - `scripts/ml_train/real_pseudo_labels.py`
  - `scripts/ml_train/export_prelabels.py`
  - `scripts/ml_train/train_scene.py`
  - `scripts/ml_train/train_action.py`
  - `scripts/ml_train/benchmark_ab.py`
- **Create (tests):**
  - `tests_unit/test_ml_kernel.py`

---

### Task 1: Config Extensions, Dataclass Fields & 6-Channel Feature Frontend

**Files:**
- Modify: `.gitignore`
- Modify: `src/thermal_kit/analytics/config.py:195-315`
- Modify: `src/thermal_kit/analytics/detector.py:24-72`
- Modify: `src/thermal_kit/analytics/tracker.py:15-129,242-436`
- Create: `src/thermal_kit/analytics/ml_features.py`
- Test: `tests_unit/test_ml_kernel.py`

**Interfaces:**
- Consumes: `median_filter_3x3`, `binary_dilate_3x3` from `detector.py`; `HEIGHT`, `WIDTH` from `protocol.py`; `AnalyticsConfig`, `BedROI` from `config.py`.
- Produces:
  - `VALID_PERCEPTION_BACKENDS = ("auto", "ml", "heuristic")` and `VALID_DEVICE_PROFILES = ("fixed_dual_modal", "portable_ir_service")` in `config.py`.
  - `AnalyticsConfig` fields: `perception_backend: str = "auto"`, `device_profile: str = "fixed_dual_modal"`, `ml_person_thresh: float = 0.45`, `ml_bed_thresh: float = 0.40`, `ml_center_thresh: float = 0.35`.
  - `Detection.ml_bed_overlap: float = 0.0`
  - `TrackSample` fields: `ml_bed_overlap: float = 0.0`, `ambient_c: float = 20.0`, `is_hit: bool = True`
  - `Track` fields: `ml_bed_overlap: float = 0.0`, `posture_probs: dict[str, float] | None = None`, `action_probs: dict[str, float] | None = None`
  - `MultiPersonTracker.update(detections: list[Detection], dt_s: float, *, ambient_c: float = 20.0) -> list[Track]`
  - `FeaturePacket` dataclass & `ThermalFeatureExtractor(config: AnalyticsConfig)` in `ml_features.py` with:
    - `extract(temp_c: np.ndarray, dt_s: float = 0.2, *, bed_prior_override: np.ndarray | None = None) -> FeaturePacket` (`tensor: float32[6, 120, 160]`, `t_med`, `t_amb`, `frame_diff`, `camera_handling`, `bed_mask`)
    - `update_state(pkt: FeaturePacket, person_prob: np.ndarray, bed_prob: np.ndarray, dt_s: float) -> None`
    - `reset()`, `update_config(config)`, and state properties `bg`, `bed_memory`, `static_hot_age`, `last_t_med`, `last_ambient_c`, `last_frame_diff`, `last_estimated_noise_c`, `last_sw_denoise_active`, `last_camera_handling`.

- [ ] **Step 1: Write failing unit tests in `tests_unit/test_ml_kernel.py`**

```python
def test_config_ml_fields_validation_and_persistence():
    cfg = AnalyticsConfig.from_dict({
        "perception_backend": "ml",
        "device_profile": "portable_ir_service",
        "ml_person_thresh": 0.5,
    })
    assert cfg.perception_backend == "ml"
    assert cfg.device_profile == "portable_ir_service"
    assert abs(cfg.ml_person_thresh - 0.5) < 1e-6
    # Unknown enum values normalize safely to defaults
    bad = AnalyticsConfig.from_dict({"perception_backend": "bogus", "device_profile": "unknown"})
    assert bad.perception_backend == "auto"
    assert bad.device_profile == "fixed_dual_modal"

def test_feature_extractor_6ch_bounds_closeup_guard_and_bed_memory_decay():
    cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=BedROI(12, 54, 76, 108))
    fe = ThermalFeatureExtractor(cfg)
    # 1. Close-up camera handling guard must not initialize bg
    closeup = np.full((120, 160), 34.0, dtype=np.float32)
    closeup[:20, :20] = 18.0
    pkt_ch = fe.extract(closeup, dt_s=0.2)
    assert pkt_ch.camera_handling is True
    assert fe.bg is None
    # 2. Normal 14C cold room with warm human + bed prior -> (6, 120, 160) float32 within expected ranges
    room = np.full((120, 160), 14.0, dtype=np.float32)
    room[60:95, 25:65] = 28.0
    pkt = fe.extract(room, dt_s=0.2)
    assert pkt.tensor.shape == (6, 120, 160) and pkt.tensor.dtype == np.float32
    assert pkt.camera_handling is False
    assert pkt.tensor[5].sum() == cfg.bed_roi.area
    # 3. update_state builds bed_memory & protects bg inside bed_zone
    bed_prob = np.zeros((120, 160), dtype=np.float32)
    bed_prob[54:109, 12:77] = 0.9
    person_prob = np.zeros((120, 160), dtype=np.float32)
    person_prob[60:90, 25:55] = 0.9
    for _ in range(15):
        pkt = fe.extract(room, dt_s=0.2)
        fe.update_state(pkt, person_prob, bed_prob, dt_s=0.2)
    mem_peak = float(fe.bed_memory[70, 40])
    assert mem_peak > 0.4
    assert float(fe.bg[70, 40]) < 17.5
    # 4. After cooling empty room for 10s, bed_memory decays slowly (half-life ~60s)
    empty = np.full((120, 160), 14.0, dtype=np.float32)
    zeros = np.zeros((120, 160), dtype=np.float32)
    for _ in range(50):
        pkt_e = fe.extract(empty, dt_s=0.2)
        fe.update_state(pkt_e, zeros, zeros, dt_s=0.2)
    assert 0.25 < float(fe.bed_memory[70, 40]) < mem_peak
```

- [ ] **Step 2: Run failing tests**

Run: `python -m pytest tests_unit/test_ml_kernel.py -v`
Expected: FAIL (`ImportError` / missing fields)

- [ ] **Step 3: Update `.gitignore`, `config.py`, `detector.py`, `tracker.py`, and create `ml_features.py`**

- Append `.venv-train/` and `scripts/ml_train/_work/` to `.gitignore`.
- Add `VALID_PERCEPTION_BACKENDS`, `VALID_DEVICE_PROFILES`, and the 5 config fields with enum clamping in `AnalyticsConfig.from_dict()` in `src/thermal_kit/analytics/config.py`.
- Add `ml_bed_overlap: float = 0.0` to `Detection` (and include `round(self.ml_bed_overlap, 3)` in `to_dict()`) in `src/thermal_kit/analytics/detector.py`.
- Add `ml_bed_overlap`, `ambient_c`, `is_hit` to `TrackSample`, `ml_bed_overlap`, `posture_probs`, `action_probs` to `Track`, and optional `ambient_c: float = 20.0` to `MultiPersonTracker.update` in `src/thermal_kit/analytics/tracker.py`.
- Implement `FeaturePacket` and `ThermalFeatureExtractor` in `src/thermal_kit/analytics/ml_features.py` matching Section 5.2 exact 6-channel formulas (`rel_ambient`, `delta_bg`, `frame_diff_signed`, `bed_memory`, `static_hot_age_norm`, `bed_prior`) and post-inference `update_state` (`bg` capped at `t_amb + 2.8` inside `bed_zone`, `tau_up = 2.5s`, `tau_down = 60.0s`).

- [ ] **Step 4: Run tests and verify full regression suite**

Run: `python -m pytest tests_unit/test_ml_kernel.py tests_unit/test_analytics.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add .gitignore src/thermal_kit/analytics/config.py src/thermal_kit/analytics/detector.py src/thermal_kit/analytics/tracker.py src/thermal_kit/analytics/ml_features.py tests_unit/test_ml_kernel.py
git commit -m "feat(analytics): add ML config fields, track metadata, and 6-ch feature frontend"
```

---

### Task 2: ONNX Runtime Manager, `MlThermalDetector`, and `MlActionClassifier`

**Files:**
- Create: `src/thermal_kit/analytics/ml_runtime.py`
- Create: `src/thermal_kit/analytics/ml_detector.py`
- Create: `src/thermal_kit/analytics/ml_action.py`
- Test: `tests_unit/test_ml_kernel.py`

**Interfaces:**
- Consumes: `ThermalFeatureExtractor`, `FeaturePacket` from `ml_features.py`; `Detection`, `connected_components_rle`, `gaussian_smooth_5x5`, `max_filter_2d`, `binary_dilate_3x3`, `_compute_orientation_deg` from `detector.py`; `fill_binary_holes` from `person_matte.py`; `Track`, `TrackSample` from `tracker.py`.
- Produces:
  - `ml_runtime.py`:
    - `MODELS_DIR: Path` (`src/thermal_kit/analytics/models`)
    - `DEFAULT_SCENE_MODEL_PATH`, `DEFAULT_ACTION_MODEL_PATH`, `DEFAULT_MANIFEST_PATH`
    - `is_ml_available(scene_path=None, action_path=None, require_action=True) -> bool`
    - `load_ort_session(model_path: Path) -> Any | None` (cached single-thread `CPUExecutionProvider` `InferenceSession`, `intra_op_num_threads=1, inter_op_num_threads=1`, returns `None` safely on import/load failure)
    - `get_ml_runtime_status() -> dict[str, Any]`
  - `ml_detector.py`:
    - `MlThermalDetector(config: AnalyticsConfig, *, scene_session: Any | None = None, model_path: Path | None = None)`
    - Methods: `detect(temp_c: np.ndarray, dt_s: float = 0.2) -> list[Detection]`, `reset()`, `update_config(config)`
    - Duck-typed attributes matching `ThermalHumanDetector`: `bg`, `last_t_med`, `last_ambient_c`, `last_frame_diff`, `last_confirmed_human_mask`, `last_fg_pixel_count`, `last_rejected_contour_count`, `last_estimated_noise_c`, `last_sw_denoise_active`, `last_camera_handling`
    - Additional ML attributes: `last_person_prob_map: np.ndarray | None`, `last_bed_prob_map: np.ndarray | None`, `last_bed_mask: np.ndarray | None`, `last_scene_separation: dict[str, Any] | None` (contains `person_pixels`, `bed_pixels`, `bed_area_pct`, `bed_bbox`, `mask_40x30_b64`).
  - `ml_action.py`:
    - `ACTION_WINDOW_LEN = 16`, `ACTION_FEATURE_DIM = 18`
    - `ACTION_POSTURE_CLASSES = ("STANDING", "SITTING", "LYING_IN_BED", "LYING_FLOOR")`
    - `ACTION_EVENT_NAMES = ("fall_impact", "fall_down", "bed_care")`
    - `build_track_sequence(track: Track, cfg: AnalyticsConfig) -> np.ndarray` (`float32[16, 18]`)
    - `MlActionClassifier(config: AnalyticsConfig, *, action_session: Any | None = None, model_path: Path | None = None)`
    - `predict_tracks(tracks: list[Track]) -> dict[int, tuple[dict[str, float], dict[str, float]]]`

- [ ] **Step 1: Write failing unit tests in `tests_unit/test_ml_kernel.py`**

Add tests pinning Review Focus #2, #3, #4 plus instance decoding:
```python
def test_ml_runtime_graceful_fallback_when_models_missing(tmp_path):
    assert is_ml_available(scene_path=tmp_path / "missing.onnx", action_path=tmp_path / "a.onnx") is False
    assert load_ort_session(tmp_path / "missing.onnx") is None

def test_ml_detector_separates_bed_warmth_and_splits_two_touching_people_via_offsets():
    # Use a deterministic mock session returning exact sem_logits (bed + 2 touching person blobs),
    # 2 center peaks in center_logits, and offset vectors pointing each half to its center.
    # Verify:
    # 1) Cooling mattress pixels with class 1 -> bed_mask > 0, excluded from detections (0 ghost person)
    # 2) Touching 2-person mask splits into 2 Detection objects sorted left-to-right
    # 3) Detection.bed_overlap == 0.0 when cfg.bed_roi is None, while Detection.ml_bed_overlap > 0.2
    # 4) last_scene_separation contains valid base64 40x30 (1200-byte) tri-value mask (values in {0,1,2})

def test_ml_action_sequence_packing_padding_coasting_and_batch_inference():
    # Track with only 3 samples + missed_frames=2 coasting:
    # Verify seq shape == (16, 18), finite float32, left-padded steps have valid_hit==0.0,
    # and mock action session yields valid normalized posture_probs & sigmoid action_probs.
```

- [ ] **Step 2: Run failing tests**

Run: `python -m pytest tests_unit/test_ml_kernel.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `ml_runtime.py`, `ml_detector.py`, and `ml_action.py`**

- `ml_runtime.py`: lazy import `onnxruntime`, enforce `SessionOptions` (`intra_op_num_threads=1`, `inter_op_num_threads=1`, `graph_optimization_level=ORT_ENABLE_ALL`), cache sessions by `(resolved_path, mtime_ns)`.
- `ml_detector.py`: implement exact Section 5.3 decoding:
  - Softmax over `sem_logits[0]` -> `bg_prob, bed_prob, person_prob`;
  - Mutually exclusive `person_mask` & `bed_mask`;
  - `5×5` NMS on `sigmoid(center_logits[0, 0])` (`>= ml_center_thresh`, `min_center_dist >= 10 px`, max 6 centers) + connected-component fallback center;
  - Learned offset assignment (`dx, dy = offset_map[:, y // 2, x // 2] * 40.0`, assign to nearest center within `<= 55 px`);
  - Head peak from `sigmoid(center_logits[0, 1])` inside instance mask (fallback to thermal smooth peak);
  - `ml_bed_overlap`: compute `bed_support = fill_binary_holes(binary_dilate_3x3(binary_dilate_3x3(bed_mask)))`, combine `0.65 * overlap(inst_mask, bed_support) + 0.35 * mean(bed_memory[inst_mask])`;
  - Strict `Detection.bed_overlap` computed ONLY against `cfg.bed_roi` (`0.0` if `None`);
  - Downsample `4×4` (`::4, ::4`) tri-value `(30, 40)` uint8 mask (`0=bg, 1=bed, 2=person`) encoded via `base64.b64encode` into `last_scene_separation`;
  - Call `self.features.update_state(pkt, person_prob, bed_prob, dt)`.
- `ml_action.py`: implement exact Section 5.4 `16×18` packing and batched `InferenceSession.run` returning `{track_id: (posture_probs_dict, action_probs_dict)}`.

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests_unit/test_ml_kernel.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/thermal_kit/analytics/ml_runtime.py src/thermal_kit/analytics/ml_detector.py src/thermal_kit/analytics/ml_action.py tests_unit/test_ml_kernel.py
git commit -m "feat(analytics): add ONNX runtime manager, ML scene detector, and action classifier"
```

---

### Task 3: Integrate ML Backend into Behavior, Matte, Bed Calibrator & Pipeline

**Files:**
- Modify: `src/thermal_kit/analytics/behavior.py:103-135,546-885,1090-1180`
- Modify: `src/thermal_kit/analytics/person_matte.py:174-305`
- Modify: `src/thermal_kit/analytics/bed_calibrator.py:162-272`
- Modify: `src/thermal_kit/analytics/pipeline.py:30-440`
- Modify: `src/thermal_kit/analytics/__init__.py`
- Test: `tests_unit/test_ml_kernel.py`

**Interfaces:**
- Consumes: `MlThermalDetector` from `ml_detector.py`; `MlActionClassifier` from `ml_action.py`; `is_ml_available` from `ml_runtime.py`.
- Produces:
  - `update_track_posture(track: Track, cfg: AnalyticsConfig, dt_s: float, *, ml_posture_probs: dict[str, float] | None = None) -> str`
  - `FallDetector._eval_track`: ML cue branch when `tr.action_probs` & `tr.posture_probs` are populated (retaining ALL hard guards: `missed_frames > 0`, `bed_overlap >= bed_enter_overlap`, `was_upright_or_bed`, `fall_confirm_s`, `fall_min_confirm_hits`, `fall_max_immobile_step_s`, `fall_recovery_s`).
  - `LtcTriFraudEngine.update(..., ml_bed_mask: np.ndarray | None = None)`: when `cfg.device_profile == "portable_ir_service"` and `cfg.bed_roi is None` and `ml_bed_mask is not None` and `ml_bed_mask.any()`, compute bedside distance to `ml_bed_mask` bounding/support envelope so portable zero-calibration anti-fake-service works without manual `BedROI`.
  - `PersonMatteExtractor.extract`: uses `getattr(detector, "last_person_prob_map", None)` as soft human foreground prior when available.
  - `AutoBedAccumulator.observe(..., ml_bed_prob: np.ndarray | None = None)`: optionally blends `ml_bed_prob` into `warm_imprint` when `person_count == 0` or low-motion.
  - `ThermalAnalyticsPipeline`:
    - `self.detector` dynamically points to active `MlThermalDetector` or `ThermalHumanDetector`;
    - `self.active_backend: str` (`"ml" | "heuristic"`);
    - `process_frame()` returns `"engine_backend"`, `"device_profile"`, and `"scene_separation"`;
    - In `device_profile == "portable_ir_service"`, skips `MlActionClassifier` and forces fall state `"NORMAL"` (`fall_enabled` effectively off for portable service SKU).

- [ ] **Step 1: Write failing tests in `tests_unit/test_ml_kernel.py`**

Add tests pinning Review Focus #1, #2, #4 plus portable zero-BedROI anti-fake-service and matte rejection:
```python
def test_pipeline_backend_fallback_and_midstream_update_config_switch():
    # When models are missing, perception_backend="auto" and "ml" both fall back cleanly to "heuristic"
    # and report engine_backend=="heuristic". Switching perception_backend via update_config() rebinds
    # pipe.detector cleanly and continues processing frames without errors.

def test_fall_detector_ml_branch_respects_bed_exclusion_and_coasting_guard():
    # Track with action_probs={"fall_impact": 0.95, "fall_down": 0.95, "bed_care": 0.0},
    # posture_probs={"STANDING": 0.0, "SITTING": 0.0, "LYING_IN_BED": 0.0, "LYING_FLOOR": 0.95}:
    # 1) Inside BedROI (bed_overlap >= 0.34) -> NEVER enters FALL_SUSPECTED / FALL_CONFIRMED
    # 2) Outside BedROI after being upright -> enters FALL_SUSPECTED; coasting frames (missed_frames>0)
    #    do NOT advance immobile_s; fresh hits confirm FALL_CONFIRMED with cues["ml_backend"] is True.

def test_portable_ir_service_profile_verifies_care_without_manual_bed_roi():
    # With cfg = AnalyticsConfig(device_profile="portable_ir_service", bed_roi=None) and a mock
    # MlThermalDetector returning bed_mask + 2 tracks (patient on bed + caregiver near bed),
    # service_order verifies VERIFIED_GENUINE while fall stays NORMAL and action model is skipped.

def test_person_matte_uses_ml_person_prob_map_to_reject_warm_mattress():
    # Warm mattress (26C) + person (31C): when detector.last_person_prob_map marks only person,
    # PersonMatteExtractor produces alpha_u8 == 0 on mattress pixels and >200 on person pixels.
```

- [ ] **Step 2: Run failing tests**

Run: `python -m pytest tests_unit/test_ml_kernel.py -v`
Expected: FAIL

- [ ] **Step 3: Implement changes in `behavior.py`, `person_matte.py`, `bed_calibrator.py`, `pipeline.py`, and `__init__.py`**

Keep all existing public signatures 100% backward-compatible with defaulted keyword-only parameters. Export new ML classes (`ThermalFeatureExtractor`, `MlThermalDetector`, `MlActionClassifier`, `is_ml_available`, `get_ml_runtime_status`) from `src/thermal_kit/analytics/__init__.py`.

- [ ] **Step 4: Run full unit test suite (all 99 existing + new ML kernel tests)**

Run: `python -m pytest tests_unit/ -v`
Expected: ALL PASS (99 existing + new tests)

- [ ] **Step 5: Commit**

```bash
git add src/thermal_kit/analytics/behavior.py src/thermal_kit/analytics/person_matte.py src/thermal_kit/analytics/bed_calibrator.py src/thermal_kit/analytics/pipeline.py src/thermal_kit/analytics/__init__.py tests_unit/test_ml_kernel.py
git commit -m "feat(analytics): wire ML perception & action backend, portable zero-ROI mode, and matte fusion"
```

---

### Task 4: Isolated Training Env, PyTorch Models, Physics Sequence Generator & Pseudo-Label Toolchain

**Files:**
- Create: `scripts/ml_train/__init__.py`
- Create: `scripts/ml_train/models_torch.py`
- Create: `scripts/ml_train/synth_generator.py`
- Create: `scripts/ml_train/real_pseudo_labels.py`
- Create: `scripts/ml_train/export_prelabels.py`
- Test: `tests_unit/test_ml_kernel.py` (data & prelabel schema tests runnable in main Python)

**Interfaces:**
- Consumes: `ThermalFeatureExtractor` from `src/thermal_kit/analytics/ml_features.py`; `parse_spi_frame`, `HEIGHT`, `WIDTH` from `protocol.py`; `sort_bin_files` from `recorder.py`; `BedROI`, `AnalyticsConfig` from `config.py`.
- Produces:
  - Isolated training venv `.venv-train` created with `uv venv .venv-train --python D:\software\Python312\python.exe` + CPU `torch` (`--index-url https://download.pytorch.org/whl/cpu`) + `onnx` + `onnxscript` + `numpy` + `pillow`.
  - `models_torch.py`:
    - `ThermalSceneNet(in_ch=6, widths=(16, 32, 48, 64))` -> `(sem_logits[B,3,120,160], center_logits[B,2,60,80], offset_map[B,2,60,80])`
    - `ThermalActionNet(in_dim=18, channels=32, num_postures=4, num_actions=3)` -> `(posture_logits[B,4], action_logits[B,3])`
  - `synth_generator.py`:
    - `generate_training_sequences(num_sequences: int, seed: int) -> list[SynthSequence]`
    - Distribution: ~70% `side_angled` bed-side standard (+ ±15cm height / ±5° tilt / ±25° oblique bed / horizontal flip), ~15% portable IR-only angles (no `bed_prior`, leaning care + solo exposed-limb + cooling bed), ~15% `top_down` oblique bed; includes 0.22°C & 1.45°C snow noise, cooling mattress imprints (30–90s), thick winter coats/quilts, ceiling LED bars/downlights/heaters, electric blankets, sideways + foreshortened falls, bend-down/squat/static-floor negatives.
    - Drives `ThermalFeatureExtractor` chronologically per sequence with mildly perturbed GT masks in `update_state()` for train/inference state parity.
  - `real_pseudo_labels.py`:
    - `REAL_CANONICAL_CONFIGS`: exact Table 5.6 configs (`1011_1031` `top_down` polygon `[[90,21],[123,57],[53,119],[20,84]]`; `135110` & `135208` `side_angled` `BedROI(28,22,81,115)`).
    - `extract_real_scene_samples(samples_root: Path, ...) -> tuple[list[dict], list[dict]]` — strictly skips `ASH01202_20261216_135208` (raises if mistakenly requested for training!), masks 2px uncertain transitions with `ignore_index=-100`, splits by contiguous time blocks.
  - `export_prelabels.py`:
    - CLI to export keyframe annotation packs (`raw_vis.png`, `mask.png` with `0=bg, 1=bed, 2=person`, `meta.json`) and `load_manual_annotations(root: Path)` for future company 250–500 frame fine-tuning.

- [ ] **Step 1: Set up isolated `.venv-train` (Python 3.12 + CPU PyTorch + ONNX)**

Run:
```powershell
uv venv .venv-train --python "D:\software\Python312\python.exe"
uv pip install --python ".venv-train\Scripts\python.exe" --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python ".venv-train\Scripts\python.exe" onnx onnxscript onnxruntime numpy pillow
.venv-train\Scripts\python.exe -c "import torch, onnx, onnxruntime; print(torch.__version__, onnx.__version__, onnxruntime.__version__)"
```
Expected: prints installed CPU `torch`, `onnx`, `onnxruntime` versions cleanly without touching system Python 3.14.

- [ ] **Step 2: Write failing tests for synthetic generator, holdout guard & prelabel round-trip**

Add tests in `tests_unit/test_ml_kernel.py` verifying:
- `synth_generator` emits `(6, 120, 160)` features, valid `{0, 1, 2}` pixel masks, center/head heatmaps, offset targets, and posture/fall labels across `side_angled` & `top_down` & cooling-bed sequences.
- `real_pseudo_labels.extract_real_scene_samples` never includes `135208` in train/val outputs.
- `export_prelabels` exports and reloads `mask.png` + `meta.json` cleanly in a temporary directory.

- [ ] **Step 3: Implement `scripts/ml_train/models_torch.py`, `synth_generator.py`, `real_pseudo_labels.py`, and `export_prelabels.py`**

Also verify inside `.venv-train` that `ThermalSceneNet` parameter count is ~150K–300K (≤ 2.0 MB FP32) and `ThermalActionNet` parameter count is ~15K–40K (≤ 0.5 MB FP32).

- [ ] **Step 4: Run tests & PyTorch forward smoke check**

Run:
```powershell
python -m pytest tests_unit/test_ml_kernel.py -v
.venv-train\Scripts\python.exe -c "import sys; sys.path.insert(0, 'scripts'); from ml_train.models_torch import ThermalSceneNet, ThermalActionNet; import torch; m1=ThermalSceneNet(); m2=ThermalActionNet(); print('scene_params', sum(p.numel() for p in m1.parameters()), 'action_params', sum(p.numel() for p in m2.parameters())); o1=m1(torch.randn(1,6,120,160)); o2=m2(torch.randn(2,16,18)); print([t.shape for t in o1], [t.shape for t in o2])"
```
Expected: PASS, exact output shapes `[(1,3,120,160), (1,2,60,80), (1,2,60,80)]` and `[(2,4), (2,3)]`.

- [ ] **Step 5: Commit**

```bash
git add scripts/ml_train/__init__.py scripts/ml_train/models_torch.py scripts/ml_train/synth_generator.py scripts/ml_train/real_pseudo_labels.py scripts/ml_train/export_prelabels.py tests_unit/test_ml_kernel.py
git commit -m "feat(ml-train): add PyTorch scene/action models, physics sequence generator, and prelabel tools"
```

---

### Task 5: Train & Export v1 ONNX Weights (`train_scene.py`, `train_action.py`) and Verify Full Regression

**Files:**
- Create: `scripts/ml_train/train_scene.py`
- Create: `scripts/ml_train/train_action.py`
- Create (generated): `src/thermal_kit/analytics/models/thermal_scene_v1.onnx`
- Create (generated): `src/thermal_kit/analytics/models/thermal_action_v1.onnx`
- Create (generated): `src/thermal_kit/analytics/models/model_manifest.json`
- Test: `tests_unit/test_ml_kernel.py`

**Interfaces:**
- Consumes: `models_torch.py`, `synth_generator.py`, `real_pseudo_labels.py`, `export_prelabels.py`; runtime `MlThermalDetector`, `MultiPersonTracker`, `build_track_sequence` for aligned `ThermalActionNet` training.
- Produces:
  - Runnable CLI `train_scene.py` (with `--real-annotations` optional flag for future company fine-tuning) -> exports `thermal_scene_v1.onnx`, checks PyTorch vs ORT `max_abs_diff < 1e-4` and size ≤ 2.0 MB, updates `model_manifest.json`.
  - Runnable CLI `train_action.py` (strictly synthetic trajectories run through frozen `thermal_scene_v1.onnx` + `MlThermalDetector` + `MultiPersonTracker`, optional `--real-annotations` flag for future fine-tuning) -> exports `thermal_action_v1.onnx`, checks PyTorch vs ORT `max_abs_diff < 1e-4` and size ≤ 0.5 MB, updates `model_manifest.json`.

- [ ] **Step 1: Implement `scripts/ml_train/train_scene.py` and `scripts/ml_train/train_action.py`**

- `train_scene.py`: sequence-level 85/15 split; loss = weighted `CrossEntropyLoss(ignore_index=-100)` + Soft Dice + Focal/BCE on center & head heatmaps + masked Smooth L1 on `offset_map`; supports horizontal flip augmentation (properly negating `offset_dx` and flipping bed/person masks & centers!) and 50% `bed_prior` dropout; fuses BN into Conv at ONNX export (`opset_version=17` or `18`, dynamo/legacy verified for single-file self-contained `.onnx` without external `.data` sidecar!).
- `train_action.py`: generates diverse synthetic trajectories covering all 5 LTC scenarios, foreshortened falls, sideways falls, bend-down/squat/static-floor negatives, sitting on bed/chair, bedside care, and `top_down` + `side_angled`; runs them end-to-end through `MlThermalDetector` (loaded with exported `thermal_scene_v1.onnx`) + `MultiPersonTracker` to build real `16×18` windows; trains `ThermalActionNet` with balanced CE + weighted BCE; exports self-contained `thermal_action_v1.onnx` (dynamic batch axis `N`).

- [ ] **Step 2: Run training & ONNX export in `.venv-train`**

Run:
```powershell
.venv-train\Scripts\python.exe scripts/ml_train/train_scene.py
.venv-train\Scripts\python.exe scripts/ml_train/train_action.py
```
Expected: both scripts finish cleanly, log val mIoU / posture Macro-F1 / fall recall, pass `max_abs_diff < 1e-4`, and produce self-contained `thermal_scene_v1.onnx` (≤ 2.0 MB) and `thermal_action_v1.onnx` (≤ 0.5 MB) + `model_manifest.json`.

- [ ] **Step 3: Add end-to-end live-ONNX tests in `tests_unit/test_ml_kernel.py`**

Test against the actual shipped `models/*.onnx`:
- Both files exist, sizes within budget (`<= 2.0 MB` and `<= 0.5 MB`), `is_ml_available() is True`;
- Cooling mattress after bed exit with `bed_roi=None` yields `bed_pixels > 0` and `person_count == 0` (Review Focus #3);
- Ceiling lamp empty room yields `person_count == 0`;
- Two closely standing/leaning people split cleanly into 2 detections;
- CPU single-thread median `process_frame(..., extract_matte=False)` latency `<= 12.0 ms/frame`.

- [ ] **Step 4: Run ALL unit tests (99 existing + all ML tests) with real ONNX weights active**

Run: `python -m pytest tests_unit/ -v`
Expected: ALL PASS (if any edge case in the 5 LTC scenarios or 6 counterfactuals fails under ML weights, refine synthetic coverage / threshold calibration and re-train until 100% green!).

- [ ] **Step 5: Commit**

```bash
git add scripts/ml_train/train_scene.py scripts/ml_train/train_action.py src/thermal_kit/analytics/models/thermal_scene_v1.onnx src/thermal_kit/analytics/models/thermal_action_v1.onnx src/thermal_kit/analytics/models/model_manifest.json tests_unit/test_ml_kernel.py
git commit -m "feat(ml): train and ship v1 lightweight ONNX scene & action weights"
```

---

### Task 6: Server Wire Payload, Web Minimalist Person/Bed Overlay & Linux Bundle

**Files:**
- Modify: `src/thermal_kit/server.py:203-265,1785-1820`
- Modify: `src/thermal_kit/web/index.html:500-525`
- Modify: `src/thermal_kit/web/app.js` (config sync, `drawAnalyticsOverlays` rotated/flipped `40×30` mask overlay, no `?.`/`??`)
- Modify: `src/thermal_kit/web/styles.css`
- Modify: `scripts/build_linux.py`
- Test: `tests_unit/test_viewer.py`, `tests_unit/test_ml_kernel.py`

**Interfaces:**
- Consumes: `engine_backend`, `device_profile`, `scene_separation` from `ThermalAnalyticsPipeline.process_frame()`.
- Produces:
  - `compact_live_analytics` forwards `engine_backend`, `device_profile`, and `scene_separation` (`person_pixels`, `bed_pixels`, `bed_area_pct`, `bed_bbox`, `mask_40x30_b64`).
  - `#tabPaneParams .settings-fields` adds `#selectPerceptionBackend` (`auto | ml | heuristic`), `#selectDeviceProfile` (`fixed_dual_modal | portable_ir_service`), and `#chkShowSceneSeparation` (local view toggle).
  - `scripts/build_linux.py` includes `ml_features.py`, `ml_runtime.py`, `ml_detector.py`, `ml_action.py`, `models/thermal_scene_v1.onnx`, `models/thermal_action_v1.onnx`, `models/model_manifest.json`, and `onnxruntime>=1.18` in generated `requirements.txt`.

- [ ] **Step 1: Write failing tests in `tests_unit/test_ml_kernel.py` and verify `test_viewer.py`**

Add tests checking:
- `compact_live_analytics` preserves `engine_backend` and `scene_separation`;
- `POST /api/analytics/config` persists and applies `perception_backend` and `device_profile`;
- `index.html` contains `#selectPerceptionBackend`, `#selectDeviceProfile`, `#chkShowSceneSeparation`, `.stage-actions` STILL has exactly 5 buttons, and `app.js` contains zero `?.` or `??` operators and passes `node --check`;
- `scripts/build_linux.py` produces a tarball containing both `.onnx` files and `onnxruntime>=1.18` in its bundled `requirements.txt`.

- [ ] **Step 2: Run failing tests**

Run: `python -m pytest tests_unit/test_ml_kernel.py tests_unit/test_viewer.py -v`
Expected: FAIL on new assertions

- [ ] **Step 3: Implement `server.py`, `web/index.html`, `web/app.js`, `web/styles.css`, and `scripts/build_linux.py`**

- Bump static query version `?v=...` in `index.html` per repo deployment rules.
- In `app.js`: render `40×30` base64 tri-value mask through an offscreen canvas mapped via the exact `rotation` & `flipH` transform before drawing tracks and `BedROI`, so person/bed separation aligns at `0°/90°/180°/270°` and mirrored views (Review Focus #5). Keep ES2019-compatible syntax (no `?.` or `??`).
- Update `scripts/build_linux.py` file whitelist & dependency check (`aiohttp>=`, `numpy>=`, `pillow>=`, `onnxruntime>=`).

- [ ] **Step 4: Run tests and build Linux bundle**

Run:
```powershell
python -m pytest tests_unit/test_viewer.py tests_unit/test_ml_kernel.py tests_unit/test_protocol.py -v
python scripts/build_linux.py
```
Expected: ALL PASS and tarball + `.sha256` built cleanly.

- [ ] **Step 5: Commit**

```bash
git add src/thermal_kit/server.py src/thermal_kit/web/index.html src/thermal_kit/web/app.js src/thermal_kit/web/styles.css scripts/build_linux.py dist/mi1602-viewer-linux.tar.gz dist/mi1602-viewer-linux.tar.gz.sha256 tests_unit/test_ml_kernel.py
git commit -m "feat(web,build): add ML backend switcher, person/bed separation overlay, and ONNX Linux bundle"
```

---

### Task 7: Quantitative & Visual A/B Benchmark (`heuristic` vs `ml`) & Final Verification

**Files:**
- Create: `scripts/ml_train/benchmark_ab.py`
- Create (generated): `reports/ml_kernel_v1_ab_benchmark/ml_kernel_v1_ab_benchmark.md`
- Create (generated): `reports/ml_kernel_v1_ab_benchmark/benchmark_summary.json`
- Create (generated): `reports/ml_kernel_v1_ab_benchmark/separation_contact_sheet_*.png`

**Interfaces:**
- Consumes: `ThermalAnalyticsPipeline`, `run_algorithm_stress_suite`, `diagnose_bin_directory`, `REAL_CANONICAL_CONFIGS`.
- Produces: reproducible A/B report + 4-panel visual separation contact sheets (`Raw Thermal | Model Bed/Imprint Mask | Model Clean Person Mask | Instances + Actions`) across `1011_1031` (`top_down`), `135110` (`side_angled`), and zero-shot holdout `135208` (`side_angled`), plus portable zero-ROI test results.

- [ ] **Step 1: Implement `scripts/ml_train/benchmark_ab.py`**

Run both `perception_backend="heuristic"` and `perception_backend="ml"` on:
1. `run_algorithm_stress_suite()` (5 LTC scenarios × 2 FPS + 6 counterfactuals);
2. `ASH01202_20261216_1011_1031` (`top_down`, canonical polygon), `ASH01202_20261216_135110` (`side_angled`, `BedROI(28,22,81,115)`), and 100% zero-shot holdout `ASH01202_20261216_135208` (`side_angled`, `BedROI(28,22,81,115)`), plus `135110` in `portable_ir_service` (`bed_roi=None`) mode;
3. Generate 4-panel visual PNG contact sheets highlighting key frames (blanket lying, exposed limb, leaning 2-person care, vacated cooling mattress, and `135208` real fall window `13:58:00~13:58:25`).

- [ ] **Step 2: Run A/B benchmark & verify all Section 7 acceptance gates**

Run:
```powershell
python scripts/ml_train/benchmark_ab.py
python -m pytest tests_unit/ -v
```
Expected:
- All unit tests pass (99 existing + all new tests);
- `ml` mode passes 100% of `run_algorithm_stress_suite()`;
- `1011_1031` & `135110`: 0 false falls; `135208` (zero-shot holdout): real fall detected around `13:58:03~13:58:23` with 0 false falls;
- Median single-thread CPU latency ≤ 12.0 ms/frame;
- Visually inspect the generated 4-panel contact sheet PNGs via `read_file` to confirm person & bed are cleanly separated!

- [ ] **Step 3: Commit benchmark script and report**

```bash
git add scripts/ml_train/benchmark_ab.py reports/ml_kernel_v1_ab_benchmark/
git commit -m "chore(ml): add heuristic vs ML A/B benchmark and visual separation report"
```
