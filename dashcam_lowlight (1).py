"""
HATRE: Highlight-Aware Temporal Retinex Enhancer for dashcam low-light video
(now with a night-time DEHAZE stage for windshield fog / veiling glare).

Pipeline (per frame):
 0. Dehaze (NEW): dark-channel-prior with a robust night airlight estimate,
    guided-filter-refined transmission, temporal smoothing, highlight-protected.
    Removes the milky veil, restores contrast and colour.
 1. Illumination estimate  L0 = max(R,G,B)  (LIME-style initial map), at 1/4 res.
 2. Edge-preserving refinement with a guided filter (guide = luma) -> L.
 3. Temporal smoothing of L with a motion-gated EMA -> no flicker / pumping.
 4. Gain map  G = L^-gamma, clipped to [1, gmax].
 5. Highlight protection: gain faded to 1 near headlights / street lamps.
 6. Noise-aware denoise (dehaze also amplifies noise, so it is accounted for).
 7. Apply gain, preserve colour ratios, mild CLAHE and saturation restore.

Usage:
    python dashcam_lowlight.py input.mp4 output.mp4 [--dehaze 0.85] [--gamma 0.6]
    python dashcam_lowlight.py input.mp4 output.mp4 --side-by-side
    python dashcam_lowlight.py input.jpg output.jpg            (single image works too)
"""
import argparse
import os
import cv2
import numpy as np


# ---------- helpers ----------
def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True,
                         borderType=cv2.BORDER_REFLECT)


def guided_filter(I, p, r=8, eps=1e-3):
    """Grayscale-guided filter (He et al.), supports numpy arrays and cv2.UMat."""
    if isinstance(I, cv2.UMat):
        mI = box(I, r)
        I2 = cv2.multiply(I, I)
        if p is I:
            var = cv2.subtract(box(I2, r), cv2.multiply(mI, mI))
            a = cv2.divide(var, cv2.add(var, eps))
            b = cv2.subtract(mI, cv2.multiply(a, mI))
        else:
            mp = box(p, r)
            cov = cv2.subtract(box(cv2.multiply(I, p), r), cv2.multiply(mI, mp))
            var = cv2.subtract(box(I2, r), cv2.multiply(mI, mI))
            a = cv2.divide(cov, cv2.add(var, eps))
            b = cv2.subtract(mp, cv2.multiply(a, mI))
        return cv2.add(cv2.multiply(box(a, r), I), box(b, r))

    mI = box(I, r)
    if p is I:
        var = box(I * I, r) - mI * mI
        a = var / (var + eps)
        b = mI - a * mI
    else:
        mp = box(p, r)
        cov = box(I * p, r) - mI * mp
        var = box(I * I, r) - mI * mI
        a = cov / (var + eps)
        b = mp - a * mI
    return box(a, r) * I + box(b, r)


def smoothstep(x, e0, e1):
    if isinstance(x, cv2.UMat):
        inv = 1.0 / (e1 - e0 + 1e-6)
        t = cv2.multiply(cv2.subtract(x, float(e0)), inv)
        t = cv2.min(cv2.max(t, 0.0), 1.0)
        t2 = cv2.multiply(t, t)
        three_minus_2t = cv2.subtract(3.0, cv2.multiply(t, 2.0))
        return cv2.multiply(t2, three_minus_2t)
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def _umat_to_3ch(gray_u):
    return cv2.cvtColor(gray_u, cv2.COLOR_GRAY2BGR)


def _umat_clip01(x):
    _, x = cv2.threshold(x, 1.0, 1.0, cv2.THRESH_TRUNC)
    _, x = cv2.threshold(x, 0.0, 0.0, cv2.THRESH_TOZERO)
    return x


# ---------- enhancer ----------
class HATRE:
    def __init__(self, gamma=0.35, gmax=2.5, scale=0.25, tau=0.85,
                 denoise=1.0, sat_boost=1.0, clahe=1.0,
                 dehaze=1.0, omega=0.90, t0=0.30, veil=1.1):
        self.gamma, self.gmax, self.scale = gamma, gmax, scale
        self.tau = tau                # temporal EMA memory for illumination
        self.denoise = denoise
        self.sat_boost = sat_boost
        self.clahe = cv2.createCLAHE(clipLimit=clahe, tileGridSize=(8, 8)) if clahe else None
        # dehaze params
        self.dehaze_k = dehaze        # 0 = off, 1 = full strength
        self.omega = omega            # how much haze to remove (0.8..0.98)
        self.t0 = t0                  # min transmission (higher = less noise/less aggressive)
        self.veil_k = veil            # strength of white-veil / glare-patch removal
        self.prev_veil = None
        self.prev_A = None            # smoothed airlight (3,)
        self.prev_t = None            # smoothed transmission (low-res)
        # state
        self.prev_L = None            # smoothed illumination (low-res)
        self.prev_Y = None            # temporally denoised luma (full-res)
        self.prev_small = None        # previous low-res luma (motion test)

    # ----- NEW: dehaze -----
    def _dehaze(self, img, Y0, H, W, sw, sh):
        """Dark-channel-prior dehaze tuned for night / windshield veil.
        Returns (dehazed UMat image, full-res UMat transmission)."""
        # tight lamp mask: only real light-source cores (near-saturated),
        # NOT the whitish smears / glare patches on the glass
        b_ch, g_ch, r_ch = cv2.split(img)
        mx = cv2.GaussianBlur(cv2.max(cv2.max(b_ch, g_ch), r_ch), (0, 0), 2)
        hl = cv2.multiply(
            smoothstep(mx, 0.93, 1.0),
            smoothstep(cv2.GaussianBlur(Y0, (0, 0), 3), 0.75, 0.92),
        )
        hl = cv2.GaussianBlur(hl, (0, 0), 4)
        one_minus_hl = cv2.addWeighted(hl, -1.0, hl, 0.0, 1.0)

        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).get()
        luma_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # --- veil subtraction: removes the large-scale white/grey layer ---
        vr = max(3, sw // 45)
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * vr + 1, 2 * vr + 1))
        veil = cv2.erode(small.min(axis=2), kv)
        veil = cv2.GaussianBlur(veil, (0, 0), vr * 0.6)
        veil = guided_filter(luma_s, veil.astype(np.float32), r=max(6, sw // 15), eps=1e-2)
        veil = np.clip(veil * self.veil_k, 0, 0.55)
        if self.prev_veil is None:
            self.prev_veil = veil.copy()
        veil = 0.9 * self.prev_veil + 0.1 * veil
        self.prev_veil = veil.copy()

        veil_f = cv2.resize(cv2.UMat(veil), (W, H), interpolation=cv2.INTER_LINEAR)
        v = _umat_to_3ch(cv2.multiply(veil_f, one_minus_hl))
        one_minus_v = cv2.addWeighted(v, -1.0, v, 0.0, 1.0)
        img = _umat_clip01(cv2.divide(cv2.subtract(img, v), one_minus_v))

        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).get()
        luma_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # patch size for dark channel (low-res)
        pr = max(2, sw // 60)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * pr + 1, 2 * pr + 1))
        dark = cv2.erode(small.min(axis=2), k)

        # --- airlight ---
        valid = small.max(axis=2) < 0.92
        d = np.where(valid, dark, -1.0)
        n = max(10, int(0.005 * d.size))
        idx = np.argpartition(d.ravel(), -n)[-n:]
        A = np.median(small.reshape(-1, 3)[idx], axis=0)
        A = 0.15 * A + 0.85 * A.mean()
        A = np.clip(A, 0.18, 0.80).astype(np.float32)
        self.prev_A = A if self.prev_A is None else 0.95 * self.prev_A + 0.05 * A
        A = self.prev_A

        # --- transmission ---
        dark_n = cv2.erode((small / A).min(axis=2), k)
        t = 1.0 - self.omega * dark_n
        t = guided_filter(luma_s, t.astype(np.float32), r=max(6, sw // 20), eps=1e-3)
        t = np.clip(t, self.t0, 1.0)
        if self.prev_t is None:
            self.prev_t = t.copy()
        t = 0.9 * self.prev_t + 0.1 * t
        self.prev_t = t.copy()

        t_full = cv2.resize(cv2.UMat(t), (W, H), interpolation=cv2.INTER_LINEAR)
        t_full3 = _umat_to_3ch(t_full)
        A_s = (float(A[0]), float(A[1]), float(A[2]), 0.0)
        J = _umat_clip01(cv2.add(cv2.divide(cv2.subtract(img, A_s), t_full3), A_s))

        # protect lamps / headlights and apply strength
        m_gray = cv2.multiply(one_minus_hl, float(self.dehaze_k))
        m = _umat_to_3ch(m_gray)
        out = cv2.add(img, cv2.multiply(cv2.subtract(J, img), m))
        # effective transmission: 1.0 - (1.0 - t_full) * m_gray
        one_minus_t = cv2.addWeighted(t_full, -1.0, t_full, 0.0, 1.0)
        t_eff = cv2.addWeighted(cv2.multiply(one_minus_t, m_gray), -1.0, m_gray, 0.0, 1.0)
        return out, t_eff

    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        sw, sh = max(8, int(W * self.scale)), max(8, int(H * self.scale))

        img = cv2.UMat(bgr)
        img = cv2.multiply(img, 1.0 / 255.0, dtype=cv2.CV_32F)

        # highlight mask (headlights, lamps, reflective signs) - computed up front
        Y0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hl = smoothstep(cv2.GaussianBlur(Y0, (0, 0), 3), 0.55, 0.85)
        hl = cv2.GaussianBlur(hl, (0, 0), 6)

        # 0. dehaze
        t_eff = None
        if self.dehaze_k > 0:
            img, t_eff = self._dehaze(img, Y0, H, W, sw, sh)

        # 1-2. illumination map at low res, edge-aware refinement
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA).get()
        luma_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        L0 = small.max(axis=2)
        L = guided_filter(luma_s, L0, r=max(4, sw // 40), eps=1e-3)
        L = np.clip(L, 1e-3, 1.0)

        # 3. motion-gated temporal smoothing (reset where scene changes)
        if self.prev_L is None:
            self.prev_L, self.prev_small = L.copy(), luma_s.copy()
        motion = cv2.GaussianBlur(np.abs(luma_s - self.prev_small), (0, 0), 2)
        keep = self.tau * (1.0 - smoothstep(motion, 0.03, 0.12))
        L = keep * self.prev_L + (1 - keep) * L
        self.prev_L, self.prev_small = L.copy(), luma_s.copy()

        # 4. gain map (upsample after smoothing)
        G_small = np.clip(L ** (-self.gamma), 1.0, self.gmax).astype(np.float32)
        G = cv2.resize(cv2.UMat(G_small), (W, H), interpolation=cv2.INTER_CUBIC)

        # 5. highlight protection: G = 1.0 + (G - 1.0) * (1.0 - hl)
        Y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        one_minus_hl = cv2.addWeighted(hl, -1.0, hl, 0.0, 1.0)
        G_minus_1 = cv2.subtract(G, 1.0)
        G = cv2.add(cv2.multiply(G_minus_1, one_minus_hl), 1.0)

        # 6. noise-aware denoising of luma, strength ~ local gain (+ dehaze boost)
        Yd = self._denoise_luma(Y)
        w = _umat_clip01(cv2.multiply(cv2.subtract(G, 1.0), 1.5 * self.denoise / (self.gmax - 1.0)))
        if t_eff is not None:
            inv_t_m1 = cv2.subtract(cv2.divide(1.0, t_eff), 1.0)
            w = cv2.max(w, _umat_clip01(cv2.multiply(inv_t_m1, 0.6 * self.denoise)))
        one_minus_w = cv2.addWeighted(w, -1.0, w, 0.0, 1.0)
        Y_mix = cv2.add(cv2.multiply(w, Yd), cv2.multiply(one_minus_w, Y))
        ratio = _umat_to_3ch(cv2.divide(Y_mix, cv2.add(Y, 1e-4)))
        img = cv2.multiply(img, ratio)

        # 7. apply gain, soft-clip shoulder: out / (1.0 + max(out - 0.85, 0) * 1.5)
        out = cv2.multiply(img, _umat_to_3ch(G))
        _, pos = cv2.threshold(cv2.addWeighted(out, 1.0, out, 0.0, -0.85), 0.0, 0.0, cv2.THRESH_TOZERO)
        shoulder = cv2.addWeighted(pos, 1.5, pos, 0.0, 1.0)
        out = _umat_clip01(cv2.divide(out, shoulder))

        # saturation restore + local contrast
        if self.sat_boost != 1.0:
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
            h_ch, s_ch, v_ch = cv2.split(hsv)
            s_ch = _umat_clip01(cv2.multiply(s_ch, float(self.sat_boost)))
            out = cv2.cvtColor(cv2.merge([h_ch, s_ch, v_ch]), cv2.COLOR_HSV2BGR)

        out8 = cv2.multiply(_umat_clip01(out), 255.0, dtype=cv2.CV_8U)
        if self.clahe is not None:
            lab = cv2.cvtColor(out8, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_ch = self.clahe.apply(l_ch)
            out8 = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        return out8.get()

    def _denoise_luma(self, Y):
        Ys = guided_filter(Y, Y, r=3, eps=2e-3)
        if self.prev_Y is None:
            self.prev_Y = Ys
        diff = cv2.GaussianBlur(cv2.absdiff(Ys, self.prev_Y), (0, 0), 1.5)
        wt = cv2.multiply(cv2.addWeighted(smoothstep(diff, 0.02, 0.10), -1.0, diff, 0.0, 1.0), 0.7)
        one_minus_wt = cv2.addWeighted(wt, -1.0, wt, 0.0, 1.0)
        Yt = cv2.add(cv2.multiply(wt, self.prev_Y), cv2.multiply(one_minus_wt, Ys))
        self.prev_Y = Yt
        return Yt


# ---------- I/O ----------
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def process(inp, outp, side_by_side=False, **kw):
    # single image
    if os.path.splitext(inp)[1].lower() in IMG_EXT:
        f = cv2.imread(inp)
        if f is None:
            raise SystemExit(f"Cannot open {inp}")
        e = HATRE(**kw)(f)
        cv2.imwrite(outp, np.hstack([f, e]) if side_by_side else e)
        print(f"Saved {outp}")
        return

    cap = cv2.VideoCapture(inp)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {inp}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ow = W * 2 if side_by_side else W
    vw = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, H))
    enh, i = HATRE(**kw), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        e = enh(f)
        vw.write(np.hstack([f, e]) if side_by_side else e)
        i += 1
        if i % 30 == 0:
            print(f"{i}/{n}", end="\r")
    cap.release(); vw.release()
    print(f"\nSaved {outp}")


def pick_input_file():
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select dashcam video or image",
        filetypes=[
            ("Media files", "*.mp4 *.avi *.mov *.mkv *.webm *.jpg *.jpeg *.png *.bmp *.webp"),
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    return path


def default_output_path(inp):
    stem, ext = os.path.splitext(inp)
    out_ext = ext if ext.lower() in IMG_EXT else ".mp4"
    return f"{stem}_enhanced{out_ext}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default=None, help="optional; opens file picker if omitted")
    ap.add_argument("output", nargs="?", default=None, help="optional; auto-named if omitted")
    ap.add_argument("--gamma", type=float, default=0.35, help="0.4 subtle .. 0.8 strong")
    ap.add_argument("--gmax", type=float, default=2.5, help="max gain")
    ap.add_argument("--denoise", type=float, default=1.0)
    ap.add_argument("--dehaze", type=float, default=1.0, help="0 off .. 1 full haze removal")
    ap.add_argument("--omega", type=float, default=0.90, help="haze removal depth 0.8..0.98")
    ap.add_argument("--t0", type=float, default=0.30, help="min transmission; lower = stronger but noisier")
    ap.add_argument("--veil", type=float, default=1.1, help="white veil / glare patch removal 0..1.2")
    ap.add_argument("--side-by-side", action="store_true")
    a = ap.parse_args()

    inp = a.input or pick_input_file()
    if not inp:
        raise SystemExit("No input file selected.")
    outp = a.output or default_output_path(inp)

    process(inp, outp, a.side_by_side,
            gamma=a.gamma, gmax=a.gmax, denoise=a.denoise,
            dehaze=a.dehaze, omega=a.omega, t0=a.t0, veil=a.veil)
