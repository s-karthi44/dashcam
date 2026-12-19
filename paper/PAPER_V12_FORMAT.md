# Low-Light and Low-Resolution Dashcam Video Restoration, Multi-Object Tracking, and Ego-Motion Stabilization Under Challenging Visual Conditions

**Karthikeyan S.** *(Corresponding author)*  
Dashcam Analytics Project (`dashcam_pipeline`), India | https://github.com/s-karthi44/dashcam_pipeline

---

## Abstract
Real-time pedestrian detection and multi-object tracking from vehicular dashcam video streams constitute a foundational capability for roadside surveillance and Advanced Driver Assistance Systems (ADAS). However, severe non-uniform windshield glare, oncoming headlight bloom, nocturnal dynamic range compression, spatial downscaling, and camera ego-motion systematically degrade frame-independent vision models, causing missed pedestrians, boundary instability, and track identity fragmentation. This paper presents an end-to-end, single-pass dashcam cleaning, tracking, and stabilization architecture (`dashcam_pipeline`) supporting both parked/static (Scenario S1) and moving-camera (Scenario S2) operation. Two complementary low-light enhancement branches are investigated ahead of YOLOv8n + ByteTrack/BoT-SORT tracking: (i) a training-free, physics-guided Highlight-Aware Temporal Retinex Enhancer with Night Dehaze (**HATRE-Dehaze**), and (ii) **NeuroLux-v2**, a 13,957-parameter neuro-inspired ON/OFF center-surround Difference-of-Gaussians (DoG) network trained via zero-reference self-supervised learning to separate intrinsic Shading ($S$) and Albedo ($R$) without paired ground truth. Across a 77-clip $2560\times1440$ dashcam archive, full 1,200-frame ablations, 7 MD5-verified unseen night/dusk clips, and a $2560\times1440 \rightarrow 640\times360 \rightarrow 320\times180$ resolution stress test, HATRE-Dehaze increases unseen pedestrian detections by **+13.6%** (147 to 167), lifts EME contrast ($1.820 \rightarrow 2.943$), and preserves **+50.0% to +66.7%** more low-resolution person tracks than unenhanced streams, while NeuroLux-v2 achieves **7.4 ms/frame** enhancement latency at $320\times180$ and reduces lightness-order distortion through retinal and intrinsic decomposition.

**CCS Concepts:** Computing methodologies → Computer vision; Tracking.  
**Keywords:** Dashcam Video Cleaning, Low-Light Enhancement, Self-Supervised Intrinsic Decomposition, Multi-Object Tracking, Ego-Motion Stabilization.

---

## 1 Introduction
Automotive dashcams operate inside a dynamic cabin exposed to severe optical degradation (**Fig. 1**, [fig_v12_challenges.png](file:///d:/dashcam_pipeline/paper/fig_v12_challenges.png)): (a) specular headlight glare, (b) translucent windshield veil and atmospheric scatter, (c) deep nocturnal shadow compression, and (d) compound multi-source urban reflections. Across our 77-clip $2560\times1440$ archive, **75.3%** of recordings occur at night and **14.3%** at dusk, where unenhanced YOLOv8n + ByteTrack misses poorly lit pedestrians and loses **-57.9%** of person tracks when resolution drops to $320\times180$. Naive brightening amplifies shot noise and introduces flicker, while moving-camera ego-motion (Scenario S2) mixes camera rotation with physical vehicle motion.

---

## 2 Related Work
- **2.1 Adverse-Weather & Low-Light Scene Restoration:** Retinex decomposition [9], LIME [5], Dark Channel Prior (DCP) [6], Guided Image Filtering [7], CIELAB CLAHE [16], and flare suppression [18].
- **2.2 Real-Time Road Object Detection & Tracking:** YOLOv8n [8], MOT16 track diagnostics [11], ByteTrack [17], and BoT-SORT [2].
- **2.3 Neuro-Inspired & Self-Supervised Intrinsic Decomposition:** Rodieck ON/OFF DoG center-surround antagonism [12], Retinex-Net [14], and Zero-DCE zero-reference losses [4].
- **2.4 Ego-Motion Stabilization in Dynamic Dashcam Streams:** Shi–Tomasi corners + pyramidal Lucas–Kanade optical flow [10] + RANSAC affine fitting [3] post-tracking.

**Main Contributions:**
1. **Dual Low-Light Video Cleaning Branches:** Physics-guided **HATRE-Dehaze** + zero-reference 13,957-param **NeuroLux-v2** intrinsic decomposition.
2. **Scenario-Separated Tracking & S2 Stabilization:** In-memory cleaning + YOLOv8n + ByteTrack/BoT-SORT + S2 foreground-masked LK/RANSAC compensation.
3. **Rigorous Empirical Evaluation Without Label Fabrication:** 1,200-frame runs, no-reference quality metrics, 7 MD5-verified unseen clips, NeuroLux ablations, $2560\rightarrow320$ stress test, and real S2 compensation logs.

---

## 3 Methodology

### 3.1 Problem Formulation & Pipeline Architecture
Forward photometric degradation model (**Fig. 2**, [fig_v12_architecture.png](file:///d:/dashcam_pipeline/paper/fig_v12_architecture.png)):
$$I_t(x) = t_t(x)\cdot J_t(x) + (1 - t_t(x))A_t + V_t(x) + \eta_t(x)$$

### 3.2 Branch A: Physics-Grounded Tri-Stage HATRE-Dehaze
- **3.2.1 Stage 1 — Specular Highlight Masking & Windshield Veil Removal:** Smoothstep mask $h_t$ isolates headlight cores; quarter-resolution morphological min-channel erosion + guided filter ($r=10, \epsilon=10^{-3}$) + EMA ($\alpha=0.1$) subtracts veil $V_t \in [0, 0.55]$ outside $h_t$.
- **3.2.2 Stage 2 — Single-Image Night Dehazing via Guided DCP:** Airlight $A_t \in [0.18, 0.80]^3$ from darkest $0.5\%$ non-saturated candidates ($I_{\max} < 0.70$); guided transmission $t_t = \max(0.30, 1 - 0.90\mathcal{G}_{r=12}(\min_{\Omega,c} \tilde{I}_t^c / A_t^c))$ recovers dehazed radiance $J_t$.
- **3.2.3 Stage 3 — Motion-Gated LIME Temporal Retinex, Denoising & CLAHE:** Guided max-RGB illumination smoothed via motion-gated EMA ($\tau=0.85$), bounded gain $G_t = \operatorname{clip}_{[1,2.5]}(\hat{L}_t^{-0.35})$, gain/transmission-weighted spatial + temporal luma denoising, soft shoulder roll-off, and mild LAB CLAHE (`clipLimit=1.0`) on `cv2.UMat`.

### 3.3 Branch B: Self-Supervised NeuroLux-v2 & Downstream Tracking
- **3.3.1 Retinal DoG Front-End & Intrinsic Decomposition:** Fixed $5\times5$ ($\sigma=1.0$) and $9\times9$ ($\sigma=2.5$) DoG surrounds yield 10-channel input $[I_t, Y_0, \operatorname{ReLU}(I_t - G_s*I_t), \operatorname{ReLU}(G_l*I_t - I_t)] \rightarrow$ 4 SepResBlocks ($32$ ch) $\rightarrow$ Shading $S \in [0.06, 1.0]$, Curve $\Gamma \in [0.28, 1.0]$, residual $\Delta R \in [-0.15, 0.15]^3$:
  $$R = \operatorname{clip}_{[0,1]}\!\left(\frac{I_t}{\max(S, 0.06)} + \Delta R\right), \qquad \hat{I}_t = \operatorname{clip}_{[0,1]}\!\left(R \odot S^{\Gamma}\right)$$
- **3.3.2 Zero-Reference SSL Objective:**
  $$\mathcal{L}_{\text{SSL}} = 1.5\mathcal{L}_{\text{rec}} + 0.4\mathcal{L}_{\text{init}} + 0.8\mathcal{L}_{\text{tv}} + 4.0\mathcal{L}_{\text{exp}} + 6.0\mathcal{L}_{\text{spa}} + 1.5\mathcal{L}_{\text{col}} + 0.3\mathcal{L}_{\text{reg}}$$
- **3.3.3 YOLOv8n Detection, ByteTrack & S2 Stabilization + Algorithm 1:** Full execution logic formalized in **Algorithm 1** inside [main_v12_format.tex](file:///d:/dashcam_pipeline/paper/main_v12_format.tex).

---

## 4 Results and Discussion

- **4.1 Dataset Domains:** 77 `Hayden x1` $2560{\times}1440$ @ 20 FPS clips (76 readable; 58 Night, 11 Dusk, 7 Day; 29 S1 static, 47 S2 moving).
- **4.2 Evaluation Metrics:** No-reference quality (Luma, Blur, Entropy, AG, EME, LOE, Flicker), tracking yield/fragmentation, and runtime/resolution scaling.
- **4.3 Taxonomy of Failure Modes:** Raw `-57.9%` pedestrian collapse at $320{\times}180$; `classical_fast` `414.9 ms` cost & `66` tracks; NeuroLux-v2 ablation drops (`w/o Retinal DoG`: $+38.5\%$ LOE; `w/o Intrinsic`: $+92.0\%$ LOE, EME `0.873`); uncompensated S2 pan distortion.
- **4.4 Full 1,200-Frame Benchmark (`Table 1`):** HATRE-Dehaze v2 achieves **95 tracks**, **23 person IDs**, **EME 2.943**, **LOE 374.96** (vs. `none`: 84 tracks, 19 person IDs, EME 1.820); NeuroLux-v2 lifts luma ($55.28 \rightarrow 123.48$) with `570.1 ms` latency & low flicker `0.519`.
- **4.5 Unseen 7-Clip Generalization (`Table 2`):** HATRE-Dehaze boosts person detections **+13.6%** ($147 \rightarrow 167$), vehicle detections **+14.2%** ($219 \rightarrow 250$), EME ($1.794 \rightarrow 3.536$).
- **4.6 NeuroLux-v2 Ablation (`Table 3`):** `Full` (`0.14517` loss, `459.19` LOE) vs. `w/o Retinal DoG` (`0.15304` loss, `635.84` LOE) vs. `w/o Intrinsic` (`0.873` EME, `881.60` LOE).
- **4.7 Qualitative Walkthrough (`Fig. 3`):** [fig_v12_qualitative.png](file:///d:/dashcam_pipeline/paper/fig_v12_qualitative.png) (Scene 1 `objectdetect_1` #1113 + Scene 2 `203353` #180).
- **4.8 Resolution Scaling & S2 Stabilization (`Table 4`):** HATRE preserves **+66.7%** person IDs at $640{\times}360$ ($20$ vs. $12$) and **+50.0%** at $320{\times}180$ ($12$ vs. $8$); NeuroLux-v2 drops to **7.4 ms/frame (13.85 FPS)** at $320{\times}180$. S2 compensation achieves `1.000` valid transform rate (`11.95 → 13.91 px/s` on `202712`, `253.83 → 177.77 px/s` on `real_run_fast`). **43/43 pytest tests pass.**

---

## 5 Discussion, Limitations, and Future Work
- Joint YOLOv8n fine-tuning on NeuroLux-v2 albedo maps + paired LOL/NIQE evaluation.
- Ongoing CVAT annotation (`window_labels.csv`) for downstream supervised behaviour risk evaluation (ROC-AUC, PR-AUC, F1).
- TensorRT FP16 GPU edge deployment + future facial/eye-tracking saliency & tampering analysis modules.

## 6 Conclusion
Verified single-pass video cleaning, tracking, and S2 stabilization pipeline ready in `ICVGIP` / `acmart sigconf` format matching [497_Causal_Video_Segmentation_V12.pdf](file:///d:/dashcam_pipeline/497_Causal_Video_Segmentation_V12.pdf).
