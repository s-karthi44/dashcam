"""HATRE: Highlight-Aware Temporal Retinex Enhancer for dashcam low-light video.

Upgraded with night-time dehaze + windshield veil/glare removal and cv2.UMat acceleration:
  0. Dark-channel-prior night dehaze with veil subtraction and highlight protection.
  1. Low-res LIME-style illumination estimate refined via guided filter.
  2. Motion-gated temporal EMA smoothing to reduce frame-to-frame flicker.
  3. Highlight protection near headlights/lamps plus soft-clip shoulder.
  4. Dehaze- and gain-weighted spatial + temporal luma denoising, saturation restore, and CLAHE.
"""

from __future__ import annotations

import cv2
import numpy as np


def _box_filter(x: np.ndarray | cv2.UMat, r: int) -> np.ndarray | cv2.UMat:
    return cv2.boxFilter(
        x,
        -1,
        (2 * r + 1, 2 * r + 1),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def _guided_filter(
    guide: np.ndarray | cv2.UMat,
    src: np.ndarray | cv2.UMat,
    r: int = 8,
    eps: float = 1e-3,
) -> np.ndarray | cv2.UMat:
    """Grayscale-guided edge-preserving filter (He et al.), supporting numpy arrays and cv2.UMat."""
    if isinstance(guide, cv2.UMat):
        mean_i = _box_filter(guide, r)
        i2 = cv2.multiply(guide, guide)
        if src is guide:
            var = cv2.subtract(_box_filter(i2, r), cv2.multiply(mean_i, mean_i))
            a = cv2.divide(var, cv2.add(var, eps))
            b = cv2.subtract(mean_i, cv2.multiply(a, mean_i))
        else:
            mean_p = _box_filter(src, r)
            cov = cv2.subtract(_box_filter(cv2.multiply(guide, src), r), cv2.multiply(mean_i, mean_p))
            var = cv2.subtract(_box_filter(i2, r), cv2.multiply(mean_i, mean_i))
            a = cv2.divide(cov, cv2.add(var, eps))
            b = cv2.subtract(mean_p, cv2.multiply(a, mean_i))
        return cv2.add(cv2.multiply(_box_filter(a, r), guide), _box_filter(b, r))

    mean_i = _box_filter(guide, r)
    if src is guide:
        var = _box_filter(guide * guide, r) - mean_i * mean_i
        a = var / (var + eps)
        b = mean_i - a * mean_i
    else:
        mean_p = _box_filter(src, r)
        cov = _box_filter(guide * src, r) - mean_i * mean_p
        var = _box_filter(guide * guide, r) - mean_i * mean_i
        a = cov / (var + eps)
        b = mean_p - a * mean_i
    return _box_filter(a, r) * guide + _box_filter(b, r)


def _smoothstep(x: np.ndarray | cv2.UMat, e0: float, e1: float) -> np.ndarray | cv2.UMat:
    if isinstance(x, cv2.UMat):
        inv = 1.0 / (e1 - e0 + 1e-6)
        t = cv2.multiply(cv2.subtract(x, float(e0)), inv)
        t = cv2.min(cv2.max(t, 0.0), 1.0)
        t2 = cv2.multiply(t, t)
        three_minus_2t = cv2.subtract(3.0, cv2.multiply(t, 2.0))
        return cv2.multiply(t2, three_minus_2t)
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _umat_to_3ch(gray_u: cv2.UMat) -> cv2.UMat:
    return cv2.cvtColor(gray_u, cv2.COLOR_GRAY2BGR)


def _umat_clip01(x: cv2.UMat) -> cv2.UMat:
    _, x = cv2.threshold(x, 1.0, 1.0, cv2.THRESH_TRUNC)
    _, x = cv2.threshold(x, 0.0, 0.0, cv2.THRESH_TOZERO)
    return x


class HATRE:
    """Stateful Highlight-Aware Temporal Retinex Enhancer with night dehaze (BGR uint8 -> BGR uint8)."""

    def __init__(
        self,
        gamma: float = 0.35,
        gmax: float = 2.5,
        scale: float = 0.25,
        tau: float = 0.85,
        denoise: float = 1.0,
        sat_boost: float = 1.0,
        clahe: float = 1.0,
        dehaze: float = 1.0,
        omega: float = 0.90,
        t0: float = 0.30,
        veil: float = 1.1,
    ) -> None:
        self.gamma = float(gamma)
        self.gmax = float(gmax)
        self.scale = float(scale)
        self.tau = float(tau)
        self.denoise = float(denoise)
        self.sat_boost = float(sat_boost)
        self.clahe = cv2.createCLAHE(clipLimit=float(clahe), tileGridSize=(8, 8)) if clahe else None
        self.dehaze_k = float(dehaze)
        self.omega = float(omega)
        self.t0 = float(t0)
        self.veil_k = float(veil)

        self.prev_veil: np.ndarray | None = None
        self.prev_A: np.ndarray | None = None
        self.prev_t: np.ndarray | None = None
        self.prev_L: np.ndarray | None = None
        self.prev_Y: cv2.UMat | None = None
        self.prev_small: np.ndarray | None = None
        self._shape: tuple[int, int] | None = None

    def reset(self) -> None:
        """Reset temporal state between independent video streams or resolution changes."""
        self.prev_veil = None
        self.prev_A = None
        self.prev_t = None
        self.prev_L = None
        self.prev_Y = None
        self.prev_small = None
        self._shape = None

    def _dehaze(
        self,
        img: cv2.UMat,
        y0: cv2.UMat,
        h: int,
        w: int,
        sw: int,
        sh: int,
    ) -> tuple[cv2.UMat, cv2.UMat]:
        """Dark-channel-prior dehaze tuned for night / windshield veil."""
        b_ch, g_ch, r_ch = cv2.split(img)
        mx = cv2.GaussianBlur(cv2.max(cv2.max(b_ch, g_ch), r_ch), (0, 0), 2)
        hl = cv2.multiply(
            _smoothstep(mx, 0.93, 1.0),
            _smoothstep(cv2.GaussianBlur(y0, (0, 0), 3), 0.75, 0.92),
        )
        hl = cv2.GaussianBlur(hl, (0, 0), 4)
        one_minus_hl = cv2.addWeighted(hl, -1.0, hl, 0.0, 1.0)

        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).get()
        luma_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # Large-scale white/grey windshield veil subtraction
        vr = max(3, sw // 45)
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * vr + 1, 2 * vr + 1))
        veil = cv2.erode(small.min(axis=2), kv)
        veil = cv2.GaussianBlur(veil, (0, 0), vr * 0.6)
        veil = _guided_filter(luma_s, veil.astype(np.float32), r=max(6, sw // 15), eps=1e-2)
        veil = np.clip(veil * self.veil_k, 0.0, 0.55)
        if self.prev_veil is None or self.prev_veil.shape != veil.shape:
            self.prev_veil = veil.copy()
        veil = 0.9 * self.prev_veil + 0.1 * veil
        self.prev_veil = veil.copy()

        veil_f = cv2.resize(cv2.UMat(veil.astype(np.float32)), (w, h), interpolation=cv2.INTER_LINEAR)
        v = _umat_to_3ch(cv2.multiply(veil_f, one_minus_hl))
        one_minus_v = cv2.addWeighted(v, -1.0, v, 0.0, 1.0)
        img = _umat_clip01(cv2.divide(cv2.subtract(img, v), one_minus_v))

        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).get()
        luma_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        pr = max(2, sw // 60)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * pr + 1, 2 * pr + 1))
        dark = cv2.erode(small.min(axis=2), k)

        # Airlight estimate excluding near-saturated lamp cores
        valid = small.max(axis=2) < 0.92
        d = np.where(valid, dark, -1.0)
        n = max(10, int(0.005 * d.size))
        n = min(n, d.size)
        idx = np.argpartition(d.ravel(), -n)[-n:]
        airlight = np.median(small.reshape(-1, 3)[idx], axis=0)
        airlight = 0.15 * airlight + 0.85 * airlight.mean()
        airlight = np.clip(airlight, 0.18, 0.80).astype(np.float32)
        self.prev_A = airlight if self.prev_A is None else 0.95 * self.prev_A + 0.05 * airlight
        airlight = self.prev_A

        # Guided-filter transmission with temporal smoothing
        dark_n = cv2.erode((small / airlight).min(axis=2), k)
        t = 1.0 - self.omega * dark_n
        t = _guided_filter(luma_s, t.astype(np.float32), r=max(6, sw // 20), eps=1e-3)
        t = np.clip(t, self.t0, 1.0)
        if self.prev_t is None or self.prev_t.shape != t.shape:
            self.prev_t = t.copy()
        t = 0.9 * self.prev_t + 0.1 * t
        self.prev_t = t.copy()

        t_full = cv2.resize(cv2.UMat(t.astype(np.float32)), (w, h), interpolation=cv2.INTER_LINEAR)
        t_full3 = _umat_to_3ch(t_full)
        a_scalar = (float(airlight[0]), float(airlight[1]), float(airlight[2]), 0.0)
        dehazed = _umat_clip01(cv2.add(cv2.divide(cv2.subtract(img, a_scalar), t_full3), a_scalar))

        m_gray = cv2.multiply(one_minus_hl, self.dehaze_k)
        m = _umat_to_3ch(m_gray)
        out = cv2.add(img, cv2.multiply(cv2.subtract(dehazed, img), m))
        one_minus_t = cv2.addWeighted(t_full, -1.0, t_full, 0.0, 1.0)
        t_eff = cv2.addWeighted(cv2.multiply(one_minus_t, m_gray), -1.0, m_gray, 0.0, 1.0)
        return out, t_eff

    def _denoise_luma(self, y: cv2.UMat) -> cv2.UMat:
        ys = _guided_filter(y, y, r=3, eps=2e-3)
        if self.prev_Y is None:
            self.prev_Y = ys
        diff = cv2.GaussianBlur(cv2.absdiff(ys, self.prev_Y), (0, 0), 1.5)
        wt = cv2.multiply(cv2.addWeighted(_smoothstep(diff, 0.02, 0.10), -1.0, diff, 0.0, 1.0), 0.7)
        one_minus_wt = cv2.addWeighted(wt, -1.0, wt, 0.0, 1.0)
        yt = cv2.add(cv2.multiply(wt, self.prev_Y), cv2.multiply(one_minus_wt, ys))
        self.prev_Y = yt
        return yt

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Enhance a BGR uint8 video frame, preserving temporal consistency."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected BGR 3-channel frame for HATRE enhancement.")

        h, w = frame.shape[:2]
        if self._shape != (h, w):
            self.reset()
            self._shape = (h, w)

        sw, sh = max(8, int(w * self.scale)), max(8, int(h * self.scale))
        img = cv2.UMat(frame)
        img = cv2.multiply(img, 1.0 / 255.0, dtype=cv2.CV_32F)

        y0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hl = _smoothstep(cv2.GaussianBlur(y0, (0, 0), 3), 0.55, 0.85)
        hl = cv2.GaussianBlur(hl, (0, 0), 6)

        # 0. Night-time dehaze + windshield veil removal
        t_eff = None
        if self.dehaze_k > 0.0:
            img, t_eff = self._dehaze(img, y0, h, w, sw, sh)

        # 1-2. Illumination map at low resolution + guided refinement
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).get()
        luma_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        illum_init = small.max(axis=2)
        illum = _guided_filter(luma_s, illum_init, r=max(4, sw // 40), eps=1e-3)
        illum = np.clip(illum, 1e-3, 1.0)

        # 3. Motion-gated temporal smoothing of illumination
        if self.prev_L is None or self.prev_L.shape != illum.shape:
            self.prev_L = illum.copy()
            self.prev_small = luma_s.copy()
        motion = cv2.GaussianBlur(np.abs(luma_s - self.prev_small), (0, 0), 2)
        keep = self.tau * (1.0 - _smoothstep(motion, 0.03, 0.12))
        illum = keep * self.prev_L + (1.0 - keep) * illum
        self.prev_L = illum.copy()
        self.prev_small = luma_s.copy()

        # 4. Gain map upsampled after temporal smoothing
        gain_small = np.clip(illum ** (-self.gamma), 1.0, self.gmax).astype(np.float32)
        gain = cv2.resize(cv2.UMat(gain_small), (w, h), interpolation=cv2.INTER_CUBIC)

        # 5. Highlight protection around headlights / street lamps
        y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        one_minus_hl = cv2.addWeighted(hl, -1.0, hl, 0.0, 1.0)
        gain = cv2.add(cv2.multiply(cv2.subtract(gain, 1.0), one_minus_hl), 1.0)

        # 6. Noise-aware luma denoising weighted by local gain (+ dehaze boost)
        yd = self._denoise_luma(y)
        denoise_denom = max(self.gmax - 1.0, 1e-6)
        weight = _umat_clip01(cv2.multiply(cv2.subtract(gain, 1.0), 1.5 * self.denoise / denoise_denom))
        if t_eff is not None:
            inv_t_m1 = cv2.subtract(cv2.divide(1.0, t_eff), 1.0)
            weight = cv2.max(weight, _umat_clip01(cv2.multiply(inv_t_m1, 0.6 * self.denoise)))
        one_minus_w = cv2.addWeighted(weight, -1.0, weight, 0.0, 1.0)
        y_mix = cv2.add(cv2.multiply(weight, yd), cv2.multiply(one_minus_w, y))
        ratio = _umat_to_3ch(cv2.divide(y_mix, cv2.add(y, 1e-4)))
        img = cv2.multiply(img, ratio)

        # 7. Apply gain with soft-clip shoulder + saturation restore + CLAHE
        out = cv2.multiply(img, _umat_to_3ch(gain))
        _, pos = cv2.threshold(cv2.addWeighted(out, 1.0, out, 0.0, -0.85), 0.0, 0.0, cv2.THRESH_TOZERO)
        shoulder = cv2.addWeighted(pos, 1.5, pos, 0.0, 1.0)
        out = _umat_clip01(cv2.divide(out, shoulder))

        if self.sat_boost != 1.0:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
            h_ch, s_ch, v_ch = cv2.split(hsv)
            s_ch = _umat_clip01(cv2.multiply(s_ch, self.sat_boost))
            out = cv2.cvtColor(cv2.merge([h_ch, s_ch, v_ch]), cv2.COLOR_HSV2BGR)

        out8 = cv2.multiply(_umat_clip01(out), 255.0, dtype=cv2.CV_8U)
        if self.clahe is not None:
            lab = cv2.cvtColor(out8, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = self.clahe.apply(l_ch)
            out8 = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        return out8.get()


def enhance_hatre(frame: np.ndarray, **kwargs) -> np.ndarray:
    """Stateless single-frame convenience wrapper around HATRE."""
    return HATRE(**kwargs)(frame)
