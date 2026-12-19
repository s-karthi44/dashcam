# Dashcam Pipeline — Complete Project Status & Asset Inventory

**Workspace:** `d:\dashcam_pipeline`  
**Repository:** https://github.com/s-karthi44/dashcam_pipeline  
**Status Summary:** End-to-end pipeline, self-supervised low-light enhancement (**NeuroLux-v2** + **HATRE-Dehaze**), tracking, ego-motion stabilization, 37-channel feature extraction, risk/hysteresis engine, Streamlit UI, CVAT pre-annotation tools, and **43/43 automated `pytest` tests** are implemented and verified.

---

## 1. What We Have Built (Completed Modules & Features)

### A. Low-Light Video Enhancement (`src/enhancement/`)
1. **HATRE-Dehaze v2 (`src/enhancement/hatre.py`) — Current Default (`configs/default.yaml`):**
   - Night dark-channel-prior dehaze + windshield veil/glare-patch removal (`dehaze=1.0`, `veil=1.1`, `omega=0.90`, `t0=0.30`).
   - Quarter-res LIME illumination refinement via guided filter + motion-gated temporal EMA (`tau=0.85`).
   - Headlight/streetlamp highlight protection, gain/transmission-weighted spatial + temporal luma denoising, soft highlight roll-off, and mild LAB CLAHE.
   - Accelerated via OpenCV `cv2.UMat` buffers.
2. **NeuroLux-v2 (`src/enhancement/neurolux.py`, `learned.py`, `scripts/train_neurolux.py`) — Self-Supervised Deep Enhancer:**
   - **Neuro-inspired retinal front-end:** Biological ON/OFF center-surround Difference-of-Gaussians block (`RetinalCenterSurround`).
   - **Intrinsic Decomposition:** Separates input frame $I$ into smooth **Shading / Illumination ($S$)** and **Albedo / Reflectance ($R$)** plus exposure curve $\Gamma$ and residual denoising $\Delta R$ (`13,957` parameters).
   - **Zero-Reference Self-Supervised Training Losses:** Intrinsic reconstruction ($I \approx R \odot S$), illumination prior, edge-aware smoothness TV, local patch exposure control, spatial gradient consistency, color constancy, and residual sparsity — **trained without paired bright/dark ground truth**.
   - Integrated directly into `--enhance learned` via `LearnedEnhancer` (`models/enhancement/neurolux_v2.pt`).
3. **Classical & Focus Baselines (`src/enhancement/classical.py`):**
   - `none`, `classical_fast` (bilateral + half-res Retinex + LAB CLAHE), `classical` (NLM denoise + Retinex + CLAHE), plus Laplacian variance `blur_score`.

### B. Detection, Tracking & Scenario Separation (`src/detection/`, `src/tracking/`, `src/ego_motion/`)
- **Object Detection (`src/detection/yolo.py`):** `YOLOv8n` (`models/detector/yolov8n.pt`, `imgsz=960`, `conf=0.25`) filtering 6 road classes: `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`.
- **Multi-Object Tracking (`src/tracking/`):** `ByteTrack` (default) and `BoT-SORT` with automatic track-quality diagnostics (`total_tracks`, `short_tracks < 5f`, `fragmentation_events`, `fragmented_tracks`, `lost_tracks`, `duplicate_ids`, mean/median duration).
- **Scenario S2 Ego-Motion Compensation (`src/ego_motion/compensation.py`):** Foreground-masked Shi–Tomasi corners + pyramidal Lucas–Kanade optical flow + RANSAC affine stabilization inserted strictly **after tracking and before trajectory extraction**, logging `ego_motion.csv`, `tracks_compensated.csv`, and `ego_motion_ablation.json`.

### C. Multimodal Feature Engineering & Windowing (`src/trajectory/`, `src/interaction/`, `src/pose/`, `src/behaviour/`)
- **37 Per-Frame Channels per Person Track:**
  - **Trajectory (`13` ch):** `center_x`, `center_y`, `dx`, `dy`, `displacement`, `speed`, `acceleration`, `direction`, `direction_change`, `stop_duration`, `movement_duration`, `dwell_time`, `approach_retreat_trend`.
  - **Person–Vehicle Interaction (`10` ch):** Non-negative Euclidean box-edge distance `person_vehicle_distance`, `center_distance`, `distance_change`, `approach_speed`, `retreat_speed`, `is_near_vehicle` (`<= 80 px`), `dwell_time_near_vehicle`, `time_spent_around_vehicle` (`<= 160 px`), `repeated_approach_count`, `repeated_retreat_count`.
  - **Quality-Gated Pose (`12` ch):** `yolov8n-pose.pt` (COCO-17) gated by box height `>= 80 px`, width `>= 24 px`, and keypoint confidence `>= 0.40` (safe zero fallback with `pose_usable=0`).
  - **Signal Quality (`2` ch):** `blur_score`, `confidence`.
- **Sliding Temporal Windows (`W=30`, `S=10`, `min=10`):**
  - `185` summary statistics (`mean, std, min, max, last` across `37` channels) + `8` binary observable behaviour primitives (`approach`, `retreat`, `prolonged_stay`, `repeated_approach_retreat`, `movement_around_vehicle`, `reaching_toward_vehicle`, `stopping_near_vehicle`, `leaving_after_interaction`) = **`193` tabular features**, plus `(N, C, T)` tensors and leakage-free `GroupKFold` splits (`session_id`, `location_id`, `actor_id`).

### D. Models, Calibration, Risk Scoring, Alerts & Tools (`src/behaviour/`, `src/risk/`, `src/alerts/`, `scripts/`, `app/`)
- **Classifiers Implemented & Unit-Tested:** `RandomForestBehaviourModel`, `XGBoostBehaviourModel`, `LightGBMBehaviourModel`, and 1D deep sequence model `XceptionTimeNet`.
- **Calibration & Risk Engine:** Platt scaling vs Isotonic regression (lowest validation Brier score selection), quality multiplier `q in [0.6, 1.0]`, 0–100 risk scoring (`Normal`, `Unusual`, `Suspicious`, `High-risk`), heuristic primitive preview mode when no trained classifier checkpoint is loaded.
- **Alert Hysteresis & Privacy:** Per-track `N=3` high (`>= 60`) / `M=5` low (`<= 40`) hysteresis controller writing `alerts.jsonl` + MP4 evidence `clips/` labeled strictly `"Suspicious behaviour risk — human review required"`. No face/identity recognition.
- **Tooling & UI:**
  - `scripts/export_cvat_preannotations.py` -> exports `cvat_preannotations.xml` + `window_labels_draft.csv`.
  - `scripts/batch_process_triage.py`, `scripts/extract_features.py`, `scripts/train_baselines.py`, `scripts/train_xceptiontime.py`, `scripts/evaluate.py`, `scripts/train_neurolux.py`.
  - `app/streamlit_app.py` interactive demo/review UI.

---

## 2. What Files & Weights We Currently Have (`d:\dashcam_pipeline`)

### Models (`models/`)
| Artifact | Path | Purpose / Details |
| :--- | :--- | :--- |
| Object Detector | `models/detector/yolov8n.pt` | Pretrained COCO YOLOv8n (`6.55 MB`) |
| Pose Estimator | `models/pose/yolov8n-pose.pt` | Pretrained COCO-17 YOLOv8n-Pose (`6.83 MB`) |
| Self-Supervised Enhancer | `models/enhancement/neurolux_v2.pt` | Trained `NeuroLuxNet_v2` (`13,957` params, zero-ref SSL) |
| SSL Training Log | `models/enhancement/neurolux_v2_metrics.json` | 18-epoch train/val loss & intrinsic shading/albedo curves |

### Datasets (`data/`)
| Asset | Path | Summary |
| :--- | :--- | :--- |
| Triage Index | `data/triage.csv` | `77` clips (`76` readable `2560x1440 @ 20 FPS`, `1` corrupt); `4,424.0 MB`, `4,229.3 s`, `84,581` frames; `58` night, `11` dusk, `7` day; `47` S2 moving, `29` S1 static |
| Annotation Metadata Template | `data/annotations_metadata_template.csv` | Recording session / camera / category schema |
| Batch Test Clips | `data/raw/last_7_clips/` | `11` Drive clips (`Copy of day*`, `human*`, `object*`, `petrol`) |
| S1 Interaction Clips | `data/raw/s1_review_interaction/` | `4` S1 night clips (`2026_05_21_203153` to `205552`) |

### Experimental Outputs (`testrunoutput/`)
- `testrunoutput/summary_all.csv` + **11 per-clip output folders** (`stride=2`, full duration `annotated.mp4`, `frames/` 0–50 JPGs, `detections.csv`, `tracks.csv`, `trajectories.csv`, `interactions.csv`, `cvat_preannotations.xml`, `window_labels_draft.csv`, `features_scored.parquet` where windows $\ge 1$).
- `testrunoutput/Copy_of_objectdetect_1_hatre_hq/` — full `1,200` frames (`stride=1`) with HATRE v1.
- `testrunoutput/Copy_of_objectdetect_1_hatre_dehaze_full/` — full `1,200` frames (`stride=1`) with HATRE-Dehaze v2 (`cv2.UMat`) + risk + CVAT outputs.
- `testrunoutput/Copy_of_objectdetect_1_neurolux_test/` — `120` frames (`stride=1`) with trained SSL **NeuroLux-v2** (`--enhance learned`).

### Documentation & Paper Drafts
- `paper/main.tex`, `paper/references.bib`, `paper/IEEE_PAPER.md` — IEEE conference paper draft files.
- `PRD_Antigravity_Dashcam_Suspicious_Behaviour.md`, `README.md`, `GUIDE_THANGLISH.md`, `DATA_CVAT_COLAB_STEP_BY_STEP_THANGLISH.md`, `UI_GUIDE_AND_ANALYSIS_THANGLISH.md`, `PROJECT_ROADMAP_AND_USER_CHECKLIST.md`.

---

## 3. Verified Numbers & Test Results (Observed Directly)

### Automated Test Suite
- `python -m pytest -v` (with `YOLO_CONFIG_DIR=$TEMP\Ultralytics`): **43 / 43 tests passed** (`37.50s`), covering enhancement (including `NeuroLuxNet` decomposition & checkpoint loading), detection, ByteTrack/BoT-SORT, S2 ego-motion compensation, trajectory, interaction, pose gating, windowing, RF/XGBoost/LightGBM/XceptionTime models, Platt/Isotonic calibration, risk scoring, hysteresis, CVAT XML export, and triage batching.

### NeuroLux-v2 Self-Supervised Training (`scripts/train_neurolux.py`)
- **Train Split:** `144` frames sampled across 6 unseen night clips (`Copy of human2`, `humanvideo`, `objectcar`, `objectdetect_2`, `objecthouse`, `petrol`).
- **Held-out Validation Split:** `24` frames from `Copy of objectdetect_1.MP4` & `Copy of objecttruck.MP4`.
- **18-Epoch Convergence (CPU, `399.27s`):**
  - `train_loss`: `0.34656` → `0.11612`
  - `val_loss`: `0.34881` → `0.14517` (reconstruction `val_l_rec = 0.01002`, spatial consistency `val_l_spa = 0.00208`)
  - **Brightness Lift:** Held-out night luma `0.2115 → 0.4449`
  - **Intrinsic Separation:** Mean Shading `S = 0.2548`, Mean Albedo `R = 0.7488`

### Night Clip Comparison (`Copy of objectdetect_1.MP4`, `2560x1440`, CPU)
| Mode | Stride / Frames | Enhance (ms/f) | Detect (ms/f) | Pipeline FPS | Total Tracks | Unique Person IDs | Mean Track Len |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `classical_fast` | `2` / `600` | `414.9` | `80.9` | `1.66` | `66` | `16` | `10.91` |
| `hatre` v1 (NumPy) | `1` / `1200` | `829.3` | `110.6` | `0.96` | `95` | `18` | `17.13` |
| `hatre` v2 (Dehaze + `UMat`) | `1` / `1200` | `788.7` | `184.7` | `0.90` | `95` | `23` | `15.35` |
| `learned` (`NeuroLux-v2` SSL) | `1` / `120` | `700.6` | `186.3` | `0.99` | `8` *(120f)* | `2` *(120f)* | `15.62` |

### S2 Ego-Motion Verification (`2026_05_21_202712_00.MP4`)
- `valid_transform_rate = 1.0`, `mean_transform_confidence = 0.6756`, vehicle mean speed compensated `11.95 → 13.91 px/s` (median `13.83 → 14.64 px/s`).

---

## 4. What Remains (Pending Work vs Future Scope)

### Immediate Pending Step (For Supervised Classifier Benchmarking)
1. **Human CVAT Ground-Truth Annotation:** Import generated `cvat_preannotations.xml` + videos into CVAT, verify `window_labels_draft.csv` -> save verified `window_labels.csv` across triaged clips.
2. **Supervised Model Training & Calibration:** Train `train_baselines.py` (RF, XGBoost, LightGBM) and `train_xceptiontime.py` using `GroupKFold` splits, fit `ProbabilityCalibrator` (Platt/Isotonic), and measure real `ROC-AUC`, `PR-AUC`, `F1`, and false alerts/hour via `scripts/evaluate.py`. *(Currently alerts in `testrunoutput/` use the heuristic primitive preview score.)*

### Future Scope (Aligned with Original Project Synopsis)
- Facial tracking / privacy-preserving re-identification modules
- Eye-tracking and visual saliency comprehension
- Deepfake / digital image-tampering authenticity verification
- Generative AI facial expression analysis & lip-reading from low-resolution segments
- GPU/TensorRT deployment for real-time edge FPS (`>= 20 FPS`)
