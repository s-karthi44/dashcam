# Complete Algorithms & Execution Logic Reference — `dashcam_pipeline`

This document describes **what each algorithm does, why it is used, and the exact step-by-step execution logic & pseudocode** implemented in `d:\dashcam_pipeline`.
- **Part A:** Video Cleaning (Enhancement), Detection, Tracking & S2 Ego-Motion Stabilization *(Current Paper Scope)*
- **Part B:** Downstream Multimodal Features, Classifiers, Calibration, Risk Scoring & Hysteresis *(Full Project Scope)*
- **Part C:** Objective Image Quality Evaluation Logic

---

## Part A: Video Cleaning, Detection, Tracking & Stabilization (Paper Scope)

### 1. End-to-End Video Processing Loop (`src/pipeline.py`)
**Logic:** Reads source video sequentially, skips non-strided frames, scores frame sharpness, cleans frames in memory without re-encoding intermediate video files, runs detection + tracking, and writes both annotated media and structured CSV logs.

```text
Logic: run_pipeline(video, enhance_mode, stride, scenario)
1. Open VideoCapture(video); read source_fps, (W, H), total_frames.
2. Initialize Enhancer(enhance_mode), YOLODetector(imgsz=960, conf=0.25), Tracker(frame_rate=max(1, round(fps/stride))).
3. Open annotated.mp4 writer (at fps/stride) + detections.csv + tracks.csv.
4. idx = -1; processed = 0
5. WHILE cap.read() succeeds:
6.     idx += 1
7.     IF (idx % stride) != 0: CONTINUE
8.     IF max_frames is set AND processed >= max_frames: BREAK
9.     bs   <- LaplacianVariance(Gray(frame))               // Focus/blur metric
10.    proc <- Enhancer(frame)                                // In-memory BGR uint8 frame
11.    dets <- YOLODetector.predict(proc, classes=[0,1,2,3,5,7])
12.    Write all detections (idx, class, conf, xyxy, bs) -> detections.csv
13.    trks <- Tracker.update(dets.xyxy, dets.conf, dets.cls, proc)
14.    Write all tracks (idx, track_id, class, conf, xyxy, bs) -> tracks.csv
15.    Draw green person / orange vehicle boxes + "#id" labels -> write annotated.mp4 (+ JPG if idx <= save_frames)
16.    processed += 1
17. Compute track_quality diagnostics -> save summary.json
```

---

### 2. Classical Low-Light Enhancement Logic (`src/enhancement/classical.py`)
#### A. `classical_fast` (Speed-Focused Retinex + CLAHE)
**Logic:** Smooths fine sensor noise gently via bilateral filtering, estimates illumination at half resolution for speed, lifts dark reflectance via Retinex, and boosts local contrast in LAB luminance only (preserving chroma).
```text
1. img <- bilateralFilter(frame, d=5, sigmaColor=25, sigmaSpace=25) / 255.0
2. gray_half <- resize(BGR2Gray(frame), fx=0.5, fy=0.5, INTER_AREA) / 255.0
3. illum_low <- bilateralFilter(gray_half, d=7, sigmaColor=0.12, sigmaSpace=10)
4. illum <- resize(illum_low, (W, H), INTER_LINEAR)          // Smooth 3-channel map
5. out <- clip((img / (illum + 0.03)) * (illum ^ 0.45) * 255, 0, 255)
6. Convert out BGR -> LAB; apply CLAHE(clipLimit=2.5, grid=8x8) on L* channel only; convert LAB -> BGR.
```

#### B. `classical` (Full Denoised Retinex + CLAHE)
**Logic:** Same Retinex + LAB CLAHE logic as above, except Step 1 first runs **Non-Local Means (`fastNlMeansDenoisingColored`, `h=6, template=7, search=21`)** and Step 3 runs full-resolution `bilateralFilter(d=9)` instead of half-resolution.

---

### 3. HATRE-Dehaze v2 Logic (`src/enhancement/hatre.py`) — *Default Enhancer*
**Core Idea:** Night dashcam video suffers from (i) milky windshield veiling glare, (ii) dark atmospheric haze, (iii) bright oncoming headlights that blow out under naive gain, and (iv) inter-frame exposure pumping. HATRE solves all four sequentially on `cv2.UMat` (OpenCL) buffers while maintaining temporal state across frames.

```text
Logic: HATRE.__call__(frame)
1. IF frame.shape != self._shape: self.reset(); self._shape = (H, W)   // Reset EMA on resolution change
2. img <- UMat(frame) / 255.0 ; y0 <- Gray(img)
3. hl  <- GaussianBlur(smoothstep(GaussianBlur(y0, 3), 0.55, 0.85), 6)  // Highlight protection mask

// --- STAGE 0: Windshield Veil Removal + Night Dehaze (_dehaze) ---
4. IF dehaze_k > 0:
5.     hl_lamp <- tight lamp core mask: smoothstep(maxRGB, 0.93..1.0) * smoothstep(y0, 0.75..0.92)
6.     small <- resize(img, 0.25*W, 0.25*H)
7.     veil <- erode(min_RGB(small)) -> blur -> guided_filter(luma_s, veil) -> clip(veil*1.1, 0, 0.55)
8.     veil <- 0.9 * prev_veil + 0.1 * veil ; prev_veil <- veil
9.     Subtract upsampled veil outside hl_lamp: img <- clip((img - V*(1 - hl_lamp)) / (1 - V*(1 - hl_lamp)))
10.    dark <- erode(min_RGB(small_after_veil))
11.    Select darkest 0.5% non-saturated pixels (maxRGB < 0.92) -> airlight A = clip(0.15*med + 0.85*mean(med), 0.18, 0.80)
12.    A <- 0.95 * prev_A + 0.05 * A ; prev_A <- A
13.    t <- clip(guided_filter(luma_s, 1 - 0.90 * erode(min(small/A))), 0.30, 1.0)
14.    t <- 0.9 * prev_t + 0.1 * t ; prev_t <- t
15.    Recover dehazed J = clip((img - A) / t_full + A); blend img -> img + (J - img) * (1 - hl_lamp)

// --- STAGES 1-7: Motion-Gated Temporal Retinex + Weighted Denoise ---
16. L0 <- max_RGB(resize(img, 0.25*W, 0.25*H)) ; L <- clip(guided_filter(luma_s, L0), 1e-3, 1.0)
17. motion <- GaussianBlur(|luma_s - prev_small|, 2)
18. keep <- 0.85 * (1 - smoothstep(motion, 0.03, 0.12))         // Freeze EMA on static bg, adapt fast on motion
19. L <- keep * prev_L + (1 - keep) * L ; prev_L <- L ; prev_small <- luma_s
20. gain <- resize(clip(L ^ -0.35, 1.0, 2.5), (W, H), CUBIC)
21. gain <- 1.0 + (gain - 1.0) * (1.0 - hl)                      // Keep headlights near 1.0 gain
22. Y <- Gray(img) ; Ys <- guided_filter(Y, Y, r=3, eps=2e-3)
23. wt <- 0.7 * (1 - smoothstep(blur(|Ys - prev_Y|), 0.02, 0.10))
24. Yd <- wt * prev_Y + (1 - wt) * Ys ; prev_Y <- Yd             // Temporal luma denoise
25. weight <- max(clip((gain - 1)*1.5/(2.5-1), 0, 1), clip((1/t_eff - 1)*0.6, 0, 1))
26. Y_mix <- weight * Yd + (1 - weight) * Y ; img <- img * (Y_mix / (Y + 1e-4))
27. out <- img * gain ; out <- out / (1 + max(out - 0.85, 0) * 1.5)  // Soft highlight shoulder
28. Apply LAB CLAHE(clipLimit=1.0) on L* channel; RETURN out8.get() BGR uint8.
```

---

### 4. NeuroLux-v2 Logic (`src/enhancement/neurolux.py` & `scripts/train_neurolux.py`)
**Core Idea:** Instead of requiring bright/dark paired ground-truth images, NeuroLux-v2 models biological ON/OFF retinal contrast and factorizes every frame into **Shading ($S$)** and **Albedo ($R$)** ($I \approx R \odot S$), lifting only shading $S \rightarrow S^\Gamma$ using self-supervised physics/exposure losses.

```text
Logic: NeuroLuxNet.decompose(x_rgb)   [13,957 parameters]
1. Downsample x_rgb [B,3,H,W] -> x_work at infer_scale=0.25 (min 16x16).
2. IF use_retina == True:
     ON  <- ReLU(x_work - GaussianBlur(x_work, 5x5, sigma=1.0))     // Excitatory center-surround
     OFF <- ReLU(GaussianBlur(x_work, 9x9, sigma=2.5) - x_work)     // Inhibitory surround
     L   <- 0.299*R + 0.587*G + 0.114*B
     feat_in <- Concat([x_work, L, ON, OFF])                        // 10-channel retinal tensor
   ELSE: feat_in <- x_work                                          // 3-channel ablation
3. feat <- 4 x SepResBlock(ReLU/SiLU(Conv(feat_in -> 32))) -> raw(5ch)
4. Bilinearly upsample raw back to full (H, W) so fine input edges stay crisp.
5. Decode maps: S = 0.06 + 0.94*sigmoid(raw[0]), Gamma = 0.28 + 0.72*sigmoid(raw[1]), dR = 0.15*tanh(raw[2:5]).
6. IF use_intrinsic == True:
     albedo  <- clip(clip(x_rgb / max(S, 0.06), 0, 1) + dR, 0, 1)   // Intrinsic reflectance R
     recon   <- clip(albedo * S, 0, 1)                              // Must reconstruct input x_rgb
     enhanced<- clip(albedo * (S ^ Gamma), 0, 1)                    // Brighten shadows, protect S~1 lights
   ELSE:                                                            // Non-intrinsic ablation
     enhanced<- clip(max(x_rgb, 1e-4) ^ Gamma + dR, 0, 1)

Logic: Self-Supervised Training Loop (scripts/train_neurolux.py)
1. Sample 144 frames across 6 training night clips (train), 24 frames from 2 unseen clips (val).
2. For epoch 1..18 (AdamW lr=1e-3, CosineAnnealingLR):
     decomp <- model.decompose(batch)
     L_rec  <- L1(decomp.recon, batch)                              // Weight 1.5: Enforce I = R * S
     L_init <- L1(decomp.shading, clip(max_RGB(batch), 0.06))       // Weight 0.4: Physical illumination prior
     L_tv   <- mean(exp(-10*|grad(gray)|) * |grad(shading)|)        // Weight 0.8: Smooth S across flat regions
     L_exp  <- weighted MSE(AvgPool_16x16(enh_luma), 0.50)          // Weight 4.0: Target shadow exposure
     L_spa  <- MSE(grad(enh), grad(batch))                          // Weight 6.0: Preserve edge structure
     L_col  <- sum pairwise (mean_c - mean_c')^2                    // Weight 1.5: Color constancy
     L_reg  <- mean(|dR|)                                           // Weight 0.3: Keep residual minimal
     Backprop total L_SSL; save checkpoint with lowest val_loss.
```

---

### 5. Detection, Tracking & Quality Diagnostics (`src/detection/`, `src/tracking/`)
```text
Logic: Detection + ByteTrack + Track Quality
1. YOLOv8n runs single-stage inference at imgsz=960, keeping only detections with conf >= 0.25 and class in {0,1,2,3,5,7}.
2. DetectionBatch builds both xyxy and center-xywh tensors for Ultralytics BYTETracker / BOTSORT.
3. ByteTrack step per frame:
   a. Kalman filter predicts current box state for all active/lost tracks.
   b. High-conf detections (> track_high_thresh) match active tracks via IoU.
   c. Low-conf detections (between low and high thresh) recover occluded objects from remaining tracks.
   d. Unmatched high-conf detections spawn new track_ids.
4. compute_track_quality(tracks_df):
   - Counts unique tracks per class, short tracks (< 5 frames), frame-gap fragmentation events,
     asserts duplicate (frame, track_id) == 0, and computes mean/median track length.
```

---

### 6. Scenario S2 Camera Ego-Motion Stabilization (`src/ego_motion/compensation.py`)
**Logic:** Separates camera movement from true world object motion strictly *after* tracking (so YOLO/ByteTrack stay clean) and *before* trajectory calculation.
```text
Logic: estimate_camera_motion_sequence + compensate_tracks
// Step A: Estimate camera motion matrix M_t (prev_gray -> curr_gray)
1. Build binary mask (255=bg, 0=fg): zero 10px borders and all tracked boxes expanded by 12px margin.
2. pts0 <- goodFeaturesToTrack(prev_gray, mask, maxCorners=250, qualityLevel=0.01, minDistance=12).
3. pts1, status <- calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, winSize=21x21, maxLevel=3).
4. Filter valid tracked points (status == 1). If < 8 points -> return Identity, valid=False.
5. M, inliers <- estimateAffine2D(p0, p1, RANSAC, thresh=3.0px, maxIters=2000, conf=0.99).
6. inlier_ratio = sum(inliers)/len(p0); valid = (sum(inliers) >= 8 AND inlier_ratio >= 0.25).
7. transform_confidence = clip(inlier_ratio * min(1, n_inliers/40), 0, 1) if valid else 0.0.

// Step B: Compensate each track_id independently
8. Save raw_x1..raw_y2, raw_center_x, raw_center_y; keep (bw, bh) box size unchanged.
9. Set comp_center[0] = raw_center[0].
10. FOR i = 1 .. len(track)-1:
      IF M_t is valid:
         (pred_x, pred_y) <- warp_point(M_t, raw_center[i-1])   // Where stationary bg moved to
         step_dx = raw_center[i] - pred_x                      // True world motion residual
         step_dy = raw_center[i] - pred_y
      ELSE:
         step_dx = raw_center[i] - raw_center[i-1]             // Safe fallback
      comp_center[i] = comp_center[i-1] + (step_dx, step_dy)
11. Reconstruct stabilized (x1, y1, x2, y2) = comp_center +/- 0.5*(bw, bh) -> tracks_compensated.csv.
```

---

## Part B: Downstream Features, Classifiers, Calibration & Risk Scoring (Full Project Scope)

### 7. Trajectory Kinematics (`src/trajectory/features.py`)
```text
Logic: Per track_id sorted by frame
1. Deduplicate any duplicate (track_id, frame) keeping highest confidence.
2. Center (cx, cy) = 0.5*(x1+x2, y1+y2); dt_i = max((frame_i - frame_{i-1}) / fps, 1/fps).
3. dx, dy = diff(cx), diff(cy); displacement = hypot(dx, dy); net_displacement = hypot(cx - cx[0], cy - cy[0]).
4. speed = displacement / dt; acceleration = diff(speed) / dt.
5. direction = atan2(dy, dx); direction_change = ((direction_i - direction_{i-1} + pi) mod 2pi) - pi.
6. Accumulate stop_duration when speed < 15.0 px/s, movement_duration otherwise; track dwell_time & approach_retreat_trend.
```

### 8. Person–Vehicle Interaction & Cycle Counter (`src/interaction/person_vehicle.py`)
```text
Logic: Per person track_id per frame
1. Find nearest vehicle across {bicycle, car, motorcycle, bus, truck} minimizing (edge_distance, center_distance):
     edge_dx = max(0, v_x1 - p_x2, p_x1 - v_x2); edge_dy = max(0, v_y1 - p_y2, p_y1 - v_y2)
     edge_distance = hypot(edge_dx, edge_dy)   // Guaranteed >= 0; 0 if overlapping
2. IF nearest_vehicle_id == prev_vid AND dt > 0:
     dist_change = edge_dist - prev_dist
     approach_speed = max(0, -dist_change / dt); retreat_speed = max(0, dist_change / dt)
3. Update dwell_time_near_vehicle += dt if edge_dist <= 80.0 px; time_spent_around_vehicle += dt if edge_dist <= 160.0 px.
4. State machine for repeated cycles (thresh = 5.0 px/s):
     IF approach_speed >= 5.0:
         IF motion_state != "approach": approach_count += 1; motion_state = "approach"
     ELIF retreat_speed >= 5.0:
         IF motion_state != "retreat":  retreat_count  += 1; motion_state = "retreat"
     ELSE:
         motion_state = "neutral"
```

### 9. Quality-Gated Pose Estimation (`src/pose/yolo_pose.py`)
```text
Logic: Strict Quality Gate before Keypoint Feature Computation
1. Match YOLO-Pose detections (COCO-17 keypoints) to tracked person boxes via max IoU.
2. Compute mean keypoint confidence across torso/arm joints.
3. IF box_height < 80 px OR box_width < 24 px OR mean_kpt_conf < 0.40 OR pose unavailable:
     Set pose_usable = 0 and return safe 0.0 defaults for all 10 kinematic pose features.
   ELSE:
     Set pose_usable = 1; compute wrist velocities/acceleration, shoulder-normalized arm extension,
     minimum wrist-to-nearest-vehicle distance, torso bend, torso orientation, and relative hand offsets.
```

### 10. Sliding Windows & Observable Primitives (`src/behaviour/windows.py`, `primitives.py`)
```text
Logic: Temporal Window Generation + Rule Primitives
1. Merge per-frame Trajectory (13ch) + Interaction (10ch) + Pose (12ch) + Quality (2ch) = 37 channels per person track.
2. Subsample by sampling_rate; skip track if length n < min_window_frames (10).
3. Slide window_size=30 with stride=10 (adding tail window [n-30 : n] if final stride missed end).
4. Compute [mean, std, min, max, last] for each of 37 channels -> 185 tabular features.
5. Evaluate 8 binary observable primitive rules over window win_df (only when has_vehicle == True):
   - prim_approach:                 max(approach_speed) >= 10.0
   - prim_retreat:                  max(retreat_speed) >= 10.0
   - prim_prolonged_stay:           max(dwell_time_near_vehicle) >= 3.0 s
   - prim_repeated_approach_retreat: delta(approach_count) >= 1 AND delta(retreat_count) >= 1
   - prim_movement_around_vehicle:  mean(is_near_vehicle) > 0.25 AND sum(|direction_change|) >= 1.5 rad
   - prim_reaching_toward_vehicle:  pose_usable > 0 AND arm_extension >= 0.25 AND hand_to_veh_dist <= 40.0 px
   - prim_stopping_near_vehicle:    mean(is_near_vehicle) > 0.25 AND max(dwell_time) >= 1.0 s
   - prim_leaving_after_interaction: near in first half AND not near at last frame AND prim_retreat == 1
6. Total tabular vector = 185 + 8 = 193 features; sequence builder packs (N, C, 30) tensors for XceptionTime.
7. Cross-validation uses GroupKFold on session_id / location_id / actor_id to prevent window leakage.
```

### 11. Behaviour Classifiers, Calibration, Risk Fusion & Hysteresis (`src/behaviour/`, `src/risk/`)
- **Classifiers:**
  - **Random Forest / XGBoost / LightGBM:** Tree ensembles trained on the `193` flat window features with balanced class weights.
  - **1D XceptionTimeNet:** Two residual Xception blocks (`nf=32`, multi-scale depthwise-separable Conv1d kernels `3, 5, 9` + `MaxPool1d`) → `AdaptiveAvgPool1d(1)` → `Dropout(0.2)` → linear classifier over `(N, C, T)`.
- **Calibration (`select_best_calibrator`):** Fits both **Platt Scaling** (logistic regression on logit $\log(p/(1-p))$) and **Isotonic Regression** on validation predictions, selecting whichever achieves the lower validation **Brier Score**.
- **Quality-Weighted Risk Fusion (`score_window`):**
```text
1. Start quality_factor q = 1.0:
     IF qual_blur_score_mean < 30.0:   q -= 0.15
     IF qual_confidence_mean < 0.40:   q -= 0.15
     IF pose_pose_usable_mean <= 0.0:  q -= 0.05
     q = clip(q, 0.6, 1.0)
2. cue_hits = count of active cues in {repeated_approach, long_vehicle_dwell, hand_vehicle_proximity, movement_around_vehicle}
3. evidence_boost = min(1.0, cue_hits / 3.0)
4. risk_score = clip(100 * q * (0.85 * calibrated_prob + 0.15 * evidence_boost), 0, 100)
5. Map risk_score -> Level: [0..30] Normal, (30..60] Unusual, (60..80] Suspicious, (80..100] High-risk.
```
- **Alert Hysteresis (`HysteresisController`):**
```text
Logic: Per track_id state machine (N=3 high >= 60.0, M=5 low <= 40.0)
IF state.active == False:
    IF risk_score >= 60.0: state.high_streak += 1  ELSE: state.high_streak = 0
    IF state.high_streak >= 3:
        state.active = True ; state.high_streak = 0 ; RETURN "triggered" (write alerts.jsonl + save clip)
    RETURN "idle"
ELSE (state.active == True):
    IF risk_score <= 40.0: state.low_streak += 1   ELSE: state.low_streak = 0
    IF state.low_streak >= 5:
        state.active = False ; state.low_streak = 0 ; RETURN "cleared"
    RETURN "ongoing"
```

---

## Part C: Objective Image Quality Metrics Logic (`paper/experiment_results.json`)
- **EME (Measure of Enhancement Contrast):** Split enhanced luma into $8\times 8$ blocks; compute $\frac{1}{K}\sum_{b=1}^{K} 20\log_{10}\!\big(\frac{\max_b + 1}{\min_b + 1}\big)$ *(higher = stronger local contrast)*.
- **LOE (Lightness Order Error):** Resize input & enhanced max-RGB lightness maps to $50\times 50$ (`2,500` pixels); count pairwise relative order inversions $RD(i) = \sum_{j=1}^{2500} \big((L_{\text{in}}(i) \ge L_{\text{in}}(j)) \oplus (L_{\text{out}}(i) \ge L_{\text{out}}(j))\big)$; return mean over $i$ *(lower = better natural lightness order)*.
- **Shannon Entropy ($H$):** 256-bin histogram probability distribution $p_k$; $H = -\sum p_k \log_2 p_k$ *(higher = richer intensity detail)*.
- **Average Spatial Gradient ($AG$):** Mean finite-difference gradient $\sqrt{0.5(\nabla_x Y^2 + \nabla_y Y^2)}$ *(higher = sharper edges)*.
- **Temporal Luma Flicker:** Mean absolute frame-to-frame luma change $|\bar{Y}_t - \bar{Y}_{t-1}|$ across consecutive frame pairs *(lower = less flicker)*.
