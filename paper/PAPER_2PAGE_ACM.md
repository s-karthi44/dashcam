# Enhanced Low-Light Dashcam Video Analytics Using Dehaze-HATRE And Self-Supervised Intrinsic Decomposition For Improved Pedestrian Visibility And Tracking

**Karthikeyan S.**  
Dashcam Analytics Project, India | https://github.com/s-karthi44/dashcam_pipeline

---

## ABSTRACT
Night-time vehicle dashcam video is widely used for roadside monitoring and parked-vehicle surveillance, capturing road geometry, vehicles, and nearby pedestrians. However, its limitation lies in poor visibility of shadow regions, windshield veiling glare, and low-resolution scaling. To address this, we propose a single-pass Highlight-Aware Temporal Retinex Enhancer with Night Dehaze (**HATRE-Dehaze**) and **NeuroLux-v2**, a neuro-inspired self-supervised intrinsic decomposition network separating shading and albedo without paired ground truth. The approaches are validated through quantitative image quality analyses measuring sharpness, entropy, lightness-order naturalness, and contrast. Leveraging these cleaned frames, a YOLOv8n + ByteTrack pipeline accurately detects and tracks pedestrians and vehicles across dark and downscaled footage. Performance is benchmarked against unenhanced streams and classical filters across real 2560×1440 clips, unseen videos, and 2560→320 resolution scaling.

## CCS CONCEPTS
• **Computing methodologies → Computer vision.**

## KEYWORDS
Low-light dashcam enhancement, Retinex dehazing, Self-supervised intrinsic decomposition, Pedestrian detection, Multi-object tracking

---

## 1 INTRODUCTION
Vehicle dashcam video provides a continuous wide-angle record of street activity around parked and moving vehicles, yet struggles to depict pedestrians and dark obstacles under low illumination. In our 77-clip 2560×1440 archive, 75.3% of recordings occur at night and 14.3% at dusk, where darkness, headlight bloom, windshield veiling haze, and resolution downscaling cause frequent pedestrian misses and fragmented track IDs. Accurate low-light cleaning and tracking are essential for downstream road-safety and surveillance monitoring. However, enhancing dark video without introducing inter-frame flicker, noise amplification, or headlight saturation remains challenging. Moreover, moving-camera pan (Scenario S2) mixes camera ego-motion with true object movement unless stabilized. The key objectives of this research work are:
- Designing single-pass enhancement branches: physics-guided HATRE-Dehaze and zero-reference self-supervised NeuroLux-v2 intrinsic decomposition.
- Comparing enhancement performance through extensive objective contrast, naturalness, sharpness, and low-resolution tracking analyses.
- Integrating cleaned frames with YOLOv8n detection, ByteTrack association, and Lucas–Kanade ego-motion stabilization.

---

## 2 PROPOSED METHODOLOGY
In this work, we propose a single-pass spatial–temporal video cleaning approach executed directly in memory prior to object detection and tracking, avoiding double-compression degradation. The enhancement and tracking pipeline comprises six stages.

### 2.1 Classical Retinex & CLAHE
As an interpretable baseline (`classical_fast`), bilateral denoising feeds a half-resolution Retinex illumination estimator $L$, boosting dark shadows via $I_{\text{out}} = (I / (L + \epsilon)) L^{0.45}$. LAB Contrast Limited Adaptive Histogram Equalization (CLAHE) enhances local contrast while capping histogram amplification to limit noise. Full `classical` mode adds Non-Local Means denoising, while each frame logs Laplacian variance focus (`blur_score`).

### 2.2 Windshield Veil & Night Dehazing
Night dashcam scenes exhibit a bright veiling layer across the windshield. At quarter resolution, morphological min-channel erosion refined by a grayscale guided filter and EMA smoothing ($\alpha=0.1$) estimates veil $V_t \in [0, 0.55]$, subtracted outside saturated headlight cores $h_t$. Darkest $0.5\%$ non-saturated pixels estimate night airlight $A_t$ to recover transmission $t_t = \max(0.30, 1 - 0.90\min_{\Omega,c}(\tilde{I}_t^c / A_t^c))$.

### 2.3 HATRE Temporal Retinex
To suppress inter-frame flicker and lamp blowout, quarter-resolution LIME illumination $L_0 = \max_c J_t^c$ is edge-refined via guided filtering and smoothed by motion-gated EMA ($\tau=0.85$) driven by luma differences. Upsampled Retinex gain $G = \operatorname{clip}_{[1,2.5]}(\hat{L}^{-0.35})$ fades to $1.0$ near highlights, paired with gain/transmission-weighted spatial and temporal luma denoising and soft highlight roll-off on OpenCV `cv2.UMat`.

### 2.4 Self-Supervised NeuroLux-v2
Inspired by biological retinal ON/OFF center-surround antagonism and zero-reference learning, **NeuroLuxNet** (13,957 parameters) feeds dual Difference-of-Gaussians channels ($5{\times}5, \sigma{=}1.0$; $9{\times}9, \sigma{=}2.5$) into 4 depthwise-separable residual blocks at scale $0.25$. It predicts upsampled Shading $S \in [0.06, 1]$, gamma $\Gamma$, and residual $\Delta R$ to compute Albedo $R = \operatorname{clip}_{[0,1]}(I/S + \Delta R)$ and output $\hat{I} = R \odot S^\Gamma$, trained without paired labels using $\mathcal{L}_{\text{SSL}} = 1.5\mathcal{L}_{\text{rec}} + 0.4\mathcal{L}_{\text{init}} + 0.8\mathcal{L}_{\text{tv}} + 4.0\mathcal{L}_{\text{exp}} + 6.0\mathcal{L}_{\text{spa}} + 1.5\mathcal{L}_{\text{col}} + 0.3\mathcal{L}_{\text{reg}}$.

### 2.5 S2 Ego-Motion Stabilization
When camera motion occurs (Scenario S2), tracked foreground boxes and $10\text{ px}$ borders are masked out; up to 250 Shi–Tomasi corners are tracked using pyramidal Lucas–Kanade optical flow and fit with RANSAC affine transforms $M_t$. Subtracting camera pan ($\Delta p_i^{\text{comp}} = p_i - M_t p_{i-1}$) recovers stabilized world-frame velocities.

### 2.6 Detection and Tracking of Road Actors
Cleaned frames pass directly to YOLOv8n (`imgsz=960, conf=0.25`) across 6 classes (`person, bicycle, car, motorcycle, bus, truck`) paired with ByteTrack (or BoT-SORT) multi-object association, producing tracked bounding boxes, persistent IDs, and quality diagnostics.

---

## 3 RESULTS
Subjective and objective analyses, detailed in Table 1, were performed on an Intel Core i5-11320H (8 GB RAM, Windows 11, CPU) on full 1,200-frame night dashcam video `Copy of objectdetect_1.MP4` (2560×1440, 20 FPS, Hayden x1) and 30 spaced pairs. Metrics including Luma, Laplacian Blur, Entropy, Average Gradient (AG), EME, Lightness Order Error (LOE), Temporal Flicker, FPS, Total Tracks, and Unique Person IDs were evaluated. **HATRE-Dehaze** achieved the highest contrast (EME 2.943 vs. 1.820 baseline), lowest enhancer lightness-order distortion (LOE 374.96), and highest pedestrian tracking yield (23 person IDs, 95 tracks), as depicted in Figure 1 and Figure 2. Across 7 zero-overlap unseen clips (168 frames), HATRE-Dehaze increased YOLOv8n person detections by **+13.6%** (147→167) and vehicle detections by **+14.2%** (219→250), and preserved **+66.7%** more person tracks at 640×360 (20 vs. 12) and **+50.0%** at 320×180 (12 vs. 8). **NeuroLux-v2** lifted mean luma (55.28→123.48), lowered flicker (0.834→0.519), and ran at **7.4 ms/frame** (13.85 FPS) at 320×180; ablations confirmed removing Retinal DoG or Intrinsic Decomposition increased LOE by **+38.5%** and **+92.0%**. S2 stabilization on clip `202712` recovered true vehicle speed (11.95→13.91 px/s) by removing opposite camera pan ($\text{mean } dx_{\text{cam}} = +1.532$ px). All 43/43 automated `pytest` tests pass.

![Figure 1](fig1_enhancement_comparison.png)  
**Figure 1: Comparison of original image and preprocessed images**

![Figure 2](fig2_detection_results.png)  
**Figure 2: Detection and tracking results using the proposed model**

**Table 1: Comparison of performance metrics**

| Method | Luma | Blur | Entropy | AG | EME | LOE ↓ | Flicker | FPS | Tracks | Person IDs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original (`none`) | 55.28 | 157.85 | 6.862 | 1.257 | 1.820 | 0.00 | 0.834 | **6.03** | 84 | 19 |
| `classical_fast` (s=2) | 108.82 | **384.63** | **7.615** | **3.302** | 2.572 | 425.65 | 0.452 | 1.66 | 66 | 16 |
| **HATRE-Dehaze** | 67.97 | 253.86 | 7.265 | 2.146 | **2.943** | **374.96** | 0.862 | 0.90 | **95** | **23** |
| **NeuroLux-v2 SSL** | **123.48** | 156.25 | 6.189 | 1.842 | 1.273 | 459.19 | 0.519 | 1.34 | 77 | 16 |
| NeuroLux w/o Retina | 121.22 | 131.78 | 6.342 | 1.858 | 1.299 | 635.84 | 0.496 | — | — | — |
| NeuroLux w/o Intrinsic | 127.92 | 157.29 | 5.540 | 1.452 | 0.873 | 881.60 | **0.228** | — | — | — |

---

## 4 CONCLUSION
The proposed enhancement methods improve the clarity, illumination stability, and contrast of dark dashcam footage, crucial for detecting and tracking pedestrians and vehicles under night and low-resolution conditions. By integrating single-pass cleaning with YOLOv8n, ByteTrack, and S2 ego-motion stabilization, our pipeline provides a verified foundation for upcoming supervised temporal behaviour risk modelling and future multi-task surveillance extensions.

---

## REFERENCES
[1] K. He, J. Sun, and X. Tang. 2009. Single image haze removal using dark channel prior. In *Proc. IEEE CVPR*, 1956–1963.  
[2] K. He, J. Sun, and X. Tang. 2013. Guided image filtering. *IEEE Trans. Pattern Anal. Mach. Intell.* 35, 6 (2013), 1397–1409.  
[3] X. Guo, Y. Li, and H. Ling. 2017. LIME: Low-light image enhancement via illumination map estimation. *IEEE Trans. Image Process.* 26, 2 (2017), 982–993.  
[4] R. W. Rodieck. 1965. Quantitative analysis of cat retinal ganglion cell response to visual stimuli. *Vision Res.* 5, 11 (1965), 583–601.  
[5] C. Guo et al. 2020. Zero-reference deep curve estimation for low-light image enhancement. In *Proc. IEEE/CVF CVPR*, 1777–1786.  
[6] B. D. Lucas and T. Kanade. 1981. An iterative image registration technique with an application to stereo vision. In *Proc. IJCAI*, 674–679.  
[7] G. Jocher, A. Chaurasia, and J. Qiu. 2023. Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics  
[8] Y. Zhang et al. 2022. ByteTrack: Multi-object tracking by associating every detection box. In *Proc. ECCV*, 1–21.
