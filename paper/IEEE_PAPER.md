# Low-Light and Low-Resolution Dashcam Analytics Using Dehaze-HATRE, Self-Supervised Neuro-Inspired Intrinsic Decomposition, and Temporal Person–Vehicle Behaviour Risk Modelling

**Karthikeyan S.**  
Workspace: `dashcam_pipeline` | Repository: https://github.com/s-karthi44/dashcam_pipeline

---

## Abstract

Night-time and low-resolution vehicle dashcam footage suffers from low illumination, windshield veiling glare, motion blur, and camera ego-motion that degrade pedestrian detection, track continuity, and downstream behavioural risk analysis. This paper presents an end-to-end, modular dashcam pipeline supporting both parked (**S1**) and moving-camera (**S2**) operation. We investigate two complementary single-pass enhancement branches integrated directly ahead of **YOLOv8n + ByteTrack/BoT-SORT** tracking: (i) a signal-processing Highlight-Aware Temporal Retinex Enhancer with Night Dehaze (**HATRE-Dehaze**), and (ii) **NeuroLux-v2**, a compact 13,957-parameter neuro-inspired ON/OFF center-surround network trained via zero-reference self-supervised learning to separate intrinsic Shading ($S$) and Albedo ($R$) without paired ground truth. For Scenario S2, foreground-masked Lucas–Kanade optical flow with RANSAC affine stabilization compensates camera pan prior to trajectory computation. Each tracked pedestrian is described over sliding 30-frame windows across 37 frame-level channels yielding 193 tabular descriptors, 8 observable behaviour primitives, and $(N, C, T)$ sequences for tree ensembles and 1D XceptionTime, followed by Platt/isotonic calibration and $N$-high/$M$-low alert hysteresis. Experiments across a 77-clip $2560\times1440$ corpus, an 11-clip batch run, full 1,200-frame ablations, objective no-reference quality evaluations (LOE, EME, Entropy, Spatial Gradient, Temporal Flicker), 7 MD5-verified unseen night/dusk clips, and a $2560\times1440 \rightarrow 640\times360 \rightarrow 320\times180$ resolution stress test show that HATRE-Dehaze boosts unseen person detections by **+13.6%** (147 to 167) and preserves **+50.0% to +66.7%** more low-resolution person tracks than unenhanced frames, while NeuroLux-v2 ablations confirm that both retinal center-surround filtering and intrinsic decomposition substantially reduce lightness-order distortion (LOE $881.60 \rightarrow 459.19$) and run at **7.4 ms/frame** at $320\times180$. All **43/43** automated unit and integration tests pass with strict privacy and human-review safeguards.

**Index Terms:** Dashcam surveillance, low-light enhancement, self-supervised learning, intrinsic decomposition, Retinex, night dehazing, multi-object tracking, ego-motion compensation, XceptionTime.

---

## I. Introduction & System Architecture

```mermaid
flowchart LR
    V["Dashcam Video"] --> E1["HATRE-Dehaze (Default)"]
    V --> E2["NeuroLux-v2 SSL (Shading S × Albedo R)"]
    E1 --> D["YOLOv8n (imgsz=960, conf=0.25)"]
    E2 --> D
    D --> T["ByteTrack / BoT-SORT"]
    T -->|S2 Moving| EM["Masked LK Flow + RANSAC Affine"]
    T -->|S1 Static| FE
    EM --> FE["37 Channels: Traj(13)+Inter(10)+Pose(12)+Qual(2)"]
    FE --> W["Window (W=30,S=10) + 8 Primitives (193 Tabular / NCT)"]
    W --> M["RF / XGBoost / LightGBM / XceptionTime"]
    M --> R["Platt/Isotonic + Quality + N=3/M=5 Hysteresis"]
```

---

## II. Methodology Highlights

### A. HATRE-Dehaze (`src/enhancement/hatre.py`)
- Quarter-res morphological windshield veil subtraction ($V_t \in [0, 0.55]$) + highlight-protected night Dark Channel Prior dehazing ($\omega=0.90, t_0=0.30$).
- Motion-gated temporal LIME illumination EMA ($\tau=0.85$), Retinex gain ($\gamma=0.35, g_{\max}=2.5$), gain/transmission-weighted spatial + temporal luma denoising, soft shoulder roll-off, and mild LAB CLAHE on `cv2.UMat`.

### B. Self-Supervised NeuroLux-v2 (`src/enhancement/neurolux.py`)
- **Retinal Front-End:** Dual Difference-of-Gaussians ON/OFF center-surround filter ($5\times5, \sigma=1.0$; $9\times9, \sigma=2.5$) $\rightarrow$ 10-channel representation fed to 4 depthwise-separable residual blocks (13,957 total parameters).
- **Intrinsic Decomposition:** Predicts Shading $S \in [0.06, 1.0]$, adaptive gamma $\Gamma \in [0.28, 1.0]$, and residual $\Delta R \in [-0.15, 0.15]^3$:

$$
R = \operatorname{clip}_{[0,1]}\!\left(\frac{I}{\max(S, 0.06)} + \Delta R\right), \qquad \hat{I} = \operatorname{clip}_{[0,1]}\!\left(R \odot S^{\Gamma}\right)
$$

- **Zero-Reference SSL Loss:**

$$
\mathcal{L}_{\text{SSL}} = 1.5\mathcal{L}_{\text{rec}} + 0.4\mathcal{L}_{\text{init}} + 0.8\mathcal{L}_{\text{tv}} + 4.0\mathcal{L}_{\text{exp}} + 6.0\mathcal{L}_{\text{spa}} + 1.5\mathcal{L}_{\text{col}} + 0.3\mathcal{L}_{\text{reg}}
$$

Trained for 18 epochs on 144 night frames from 6 clips (`human2`, `humanvideo`, `objectcar`, `objectdetect_2`, `objecthouse`, `petrol`), validated on 24 unseen frames (`objectdetect_1`, `objecttruck`).

---

## III. Experimental Results

### A. Full 1,200-Frame Night Comparison (`Copy of objectdetect_1.MP4`, $2560\times1440$)

| Method (Stride / Frames) | Enh (ms/f) | FPS (CPU) | Tracks | Person IDs | Luma Out | EME $\uparrow$ | LOE $\downarrow$ | Entropy $\uparrow$ | AG $\uparrow$ | Flicker $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` (Baseline, 1 / 1200) | 0.0 | 6.03 | 84 | 19 | 55.28 | 1.820 | 0.00 | 6.862 | 1.257 | 0.834 |
| `classical_fast` (2 / 600) | 414.9 | 1.66 | 66 | 16 | 108.82 | 2.572 | 425.65 | **7.615** | **3.302** | **0.452** |
| HATRE v1 NumPy (1 / 1200) | 829.3 | 0.96 | 95 | 18 | — | — | — | — | — | — |
| **HATRE-Dehaze v2** (1 / 1200) | 788.7 | 0.90 | **95** | **23** | 67.97 | **2.943** | **374.96** | 7.265 | 2.146 | 0.862 |
| **NeuroLux-v2 SSL** (1 / 1200) | 570.1 | 1.34 | 77 | 16 | **123.48** | 1.273 | 459.19 | 6.189 | 1.842 | 0.519 |

### B. NeuroLux-v2 Ablation Study (`Copy of objectdetect_1.MP4`)

| Variant | Params | Val Loss | Blur Score | Entropy | EME | LOE $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NeuroLux-v2 Full** | 13,957 | **0.14517** | 156.25 | 6.189 | 1.273 | **459.19** |
| w/o Retinal DoG (`use_retina=False`) | 11,941 | 0.15304 | 131.78 | 6.342 | 1.299 | 635.84 (+38.5%) |
| w/o Intrinsic Decomp. (`use_intrinsic=False`) | 13,957 | —* | 157.29 | 5.540 | 0.873 | 881.60 (+92.0%) |

*\*Non-intrinsic baseline omits $\mathcal{L}_{\text{rec}}, \mathcal{L}_{\text{init}}, \mathcal{L}_{\text{tv}}$, so raw loss totals are not comparable.*

### C. Strictly Unseen Generalization Across 7 Distinct Clips (168 Frames, MD5-Verified Zero Overlap)

| Mode | Luma In $\rightarrow$ Out | EME $\uparrow$ | LOE $\downarrow$ | Entropy $\uparrow$ | AG $\uparrow$ | Person Dets | Vehicle Dets |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `none` | $66.45 \rightarrow 66.45$ | 1.794 | 0.00 | 6.839 | 1.496 | 147 | 219 |
| **HATRE-Dehaze** | $66.45 \rightarrow 70.07$ | **3.536** | **327.78** | **7.353** | **2.658** | **167 (+13.6%)** | **250 (+14.2%)** |
| **NeuroLux-v2 SSL** | $66.45 \rightarrow 125.92$ | 1.372 | 785.46 | 5.976 | 2.086 | 81 | 84 |

### D. Low-Resolution Stress Test (`2560x1440 → 640x360 → 320x180`, 1,200 Frames Each)

| Resolution | Mode | Enh (ms/f) | Pipeline FPS | Total Tracks | Unique Person IDs | Mean Track Len |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| $2560\times1440$ | `none` | 0.0 | 6.03 | 84 | 19 | 19.45 |
| $2560\times1440$ | HATRE-Dehaze | 788.7 | 0.90 | **95** | **23** | 15.35 |
| $2560\times1440$ | NeuroLux-v2 | 570.1 | 1.34 | 77 | 16 | 14.51 |
| $640\times360$ | `none` | 0.0 | 15.08 | 70 | 12 | 20.09 |
| $640\times360$ | HATRE-Dehaze | 92.7 | 6.01 | **73** | **20 (+66.7%)** | 16.08 |
| $640\times360$ | NeuroLux-v2 | 30.9 | 8.34 | 57 | 11 | 17.79 |
| $320\times180$ | `none` | 0.0 | 15.30 | 43 | 8 | 17.23 |
| $320\times180$ | HATRE-Dehaze | 50.8 | 8.68 | **69** | **12 (+50.0%)** | 10.03 |
| $320\times180$ | NeuroLux-v2 | 7.4 | 13.85 | 32 | 5 | 18.16 |

### E. Scenario S2 Ego-Motion Stabilization Explanation & Software Verification
- **Why S2 vehicle speed changed $11.95 \rightarrow 13.91\text{ px/s}$ (`2026_05_21_202712_00.MP4`):** Track `car #1` translates leftward in image coordinates (`raw_center_x`: $1305.0 \rightarrow 1271.0\text{ px}$), while camera left rotation produces an opposite rightward background shift ($\text{mean } dx_{\text{cam}} = +1.532\text{ px/step}$, peaking at $+17.39\text{ px}$ at frame 3). Camera pan partially cancelled the car's apparent pixel motion; subtracting $M_t p_{i-1}$ restores true motion amplitude ($11.95 \rightarrow 13.91\text{ px/s}$, median $13.83 \rightarrow 14.64\text{ px/s}$, valid transform rate $= 1.0$, mean confidence $= 0.6756$).
- **Automated Verification:** **43 / 43 `pytest` tests passing** after all updates.

---

## IV. Limitations & Future Scope

- **Pending Supervised & Paired Benchmarks:** Supervised behaviour classification (`XceptionTime` vs `RF`/`XGBoost`/`LightGBM` ROC-AUC, PR-AUC, F1, false alerts/hour) awaits manual CVAT ground-truth annotation (`window_labels.csv`); external LOL paired PSNR/SSIM and pretrained MVG NIQE require external reference files not included offline. Joint detector fine-tuning on NeuroLux-v2 albedo maps is needed to preserve contrast for YOLOv8n.
- **Future Scope Extensions:** Privacy-preserving face tracking/re-ID, eye-tracking and visual saliency comprehension, deepfake/image-tampering authenticity verification, generative AI facial expression analysis and lip-reading from low-resolution segments, and GPU/TensorRT acceleration.
