"""NeuroLux-v2: Neuro-Inspired Self-Supervised Intrinsic Decomposition Enhancer.

Implements a lightweight, biologically inspired retinal center-surround network
that decomposes a low-light frame I into intrinsic Albedo (reflectance R) and
Shading (illumination S), then reconstructs a well-exposed, noise-suppressed
frame without requiring paired bright/dark training supervision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RetinalCenterSurround(nn.Module):
    """Neuro-inspired ON/OFF center-surround contrast block (Difference-of-Gaussians)."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.register_buffer("dog_small", self._make_gaussian_kernel(in_channels, ksize=5, sigma=1.0))
        self.register_buffer("dog_large", self._make_gaussian_kernel(in_channels, ksize=9, sigma=2.5))
        self.in_channels = in_channels

    @staticmethod
    def _make_gaussian_kernel(channels: int, ksize: int, sigma: float) -> torch.Tensor:
        ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2.0
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, ksize, ksize).repeat(channels, 1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        blur_s = F.conv2d(x, self.dog_small, padding=2, groups=self.in_channels)
        blur_l = F.conv2d(x, self.dog_large, padding=4, groups=self.in_channels)
        on_resp = F.relu(x - blur_s)
        off_resp = F.relu(blur_l - x)
        luma = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        return torch.cat([x, luma, on_resp, off_resp], dim=1)


class _SepResBlock(nn.Module):
    """Depthwise-separable residual block for fast low-res intrinsic estimation."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw1 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.pw1(self.dw(x)))
        return x + self.pw2(h)


class NeuroLuxNet(nn.Module):
    """Self-supervised neuro-inspired intrinsic shading/albedo decomposition network."""

    def __init__(
        self,
        base_channels: int = 32,
        num_blocks: int = 4,
        infer_scale: float = 0.25,
        min_shading: float = 0.06,
        use_retina: bool = True,
        use_intrinsic: bool = True,
    ) -> None:
        super().__init__()
        self.base_channels = int(base_channels)
        self.num_blocks = int(num_blocks)
        self.infer_scale = float(infer_scale)
        self.min_shading = float(min_shading)
        self.use_retina = bool(use_retina)
        self.use_intrinsic = bool(use_intrinsic)

        self.retina = RetinalCenterSurround(in_channels=3) if self.use_retina else None
        stem_in = 10 if self.use_retina else 3
        self.stem = nn.Sequential(
            nn.Conv2d(stem_in, base_channels, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.backbone = nn.Sequential(*[_SepResBlock(base_channels) for _ in range(num_blocks)])

        # Intrinsic head: [shading_logit (1), gamma_logit (1), albedo_residual (3)] = 5 channels
        # Non-intrinsic ablation head: [gamma_rgb (3), residual (3)] or [curve (3), residual (3)] = 6 channels
        out_ch = 5 if self.use_intrinsic else 5
        self.head = nn.Conv2d(base_channels, out_ch, kernel_size=3, padding=1)

    def _predict_lowres_fields(self, x_rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, h, w = x_rgb.shape
        sh = max(16, int(round(h * self.infer_scale)))
        sw = max(16, int(round(w * self.infer_scale)))
        if sh != h or sw != w:
            x_work = F.interpolate(x_rgb, size=(sh, sw), mode="bilinear", align_corners=False)
        else:
            x_work = x_rgb

        feat_in = self.retina(x_work) if self.retina is not None else x_work
        feat = self.backbone(self.stem(feat_in))
        raw = self.head(feat)

        if sh != h or sw != w:
            raw = F.interpolate(raw, size=(h, w), mode="bilinear", align_corners=False)

        if not self.use_intrinsic:
            # Direct non-decomposed curve + residual baseline
            gamma = 0.28 + 0.72 * torch.sigmoid(raw[:, 1:2])
            residual = 0.15 * torch.tanh(raw[:, 2:5])
            return torch.ones_like(raw[:, 0:1]), gamma, residual

        shading = self.min_shading + (1.0 - self.min_shading) * torch.sigmoid(raw[:, 0:1])
        gamma = 0.28 + 0.72 * torch.sigmoid(raw[:, 1:2])
        albedo_delta = 0.15 * torch.tanh(raw[:, 2:5])
        return shading, gamma, albedo_delta

    def decompose(self, x_rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        """Decompose RGB tensor [B, 3, H, W] in [0, 1] into shading, albedo, and enhanced output."""
        shading, gamma, albedo_delta = self._predict_lowres_fields(x_rgb)
        if not self.use_intrinsic:
            enhanced = torch.clamp(torch.pow(torch.clamp(x_rgb, min=1e-4), gamma) + albedo_delta, 0.0, 1.0)
            return {
                "enhanced": enhanced,
                "albedo": enhanced,
                "albedo_raw": x_rgb,
                "shading": shading,
                "gamma": gamma,
                "albedo_delta": albedo_delta,
                "reconstructed": x_rgb,
            }

        albedo_raw = torch.clamp(x_rgb / torch.clamp(shading, min=self.min_shading), 0.0, 1.0)
        albedo = torch.clamp(albedo_raw + albedo_delta, 0.0, 1.0)

        shading_lifted = torch.pow(torch.clamp(shading, min=self.min_shading), gamma)
        enhanced = torch.clamp(albedo * shading_lifted, 0.0, 1.0)
        reconstructed = torch.clamp(albedo * shading, 0.0, 1.0)

        return {
            "enhanced": enhanced,
            "albedo": albedo,
            "albedo_raw": albedo_raw,
            "shading": shading,
            "gamma": gamma,
            "albedo_delta": albedo_delta,
            "reconstructed": reconstructed,
        }

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        return self.decompose(x_rgb)["enhanced"]


def _spatial_consistency_loss(enh: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
    """Preserve local spatial gradient structure between enhanced and input frames."""
    dx_enh = enh[:, :, :, 1:] - enh[:, :, :, :-1]
    dx_inp = inp[:, :, :, 1:] - inp[:, :, :, :-1]
    dy_enh = enh[:, :, 1:, :] - enh[:, :, :-1, :]
    dy_inp = inp[:, :, 1:, :] - inp[:, :, :-1, :]
    return torch.mean((dx_enh - dx_inp) ** 2) + torch.mean((dy_enh - dy_inp) ** 2)


def _illumination_smoothness_loss(shading: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
    """Structure-aware total variation on shading/illumination map."""
    gray = 0.299 * inp[:, 0:1] + 0.587 * inp[:, 1:2] + 0.114 * inp[:, 2:3]
    dx_s = torch.abs(shading[:, :, :, 1:] - shading[:, :, :, :-1])
    dy_s = torch.abs(shading[:, :, 1:, :] - shading[:, :, :-1, :])
    wx = torch.exp(-10.0 * torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]))
    wy = torch.exp(-10.0 * torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]))
    return torch.mean(wx * dx_s) + torch.mean(wy * dy_s)


def _exposure_control_loss(enh: torch.Tensor, target_level: float = 0.50, patch_size: int = 16) -> torch.Tensor:
    """Zero-reference local exposure target loss (brightens shadows without clipping lamps)."""
    luma = 0.299 * enh[:, 0:1] + 0.587 * enh[:, 1:2] + 0.114 * enh[:, 2:3]
    k = min(patch_size, luma.shape[2], luma.shape[3])
    pooled = F.avg_pool2d(luma, kernel_size=max(2, k), stride=max(2, k))
    # Suppress penalty on genuinely bright headlight/lamp patches
    weight = (pooled < 0.72).float() * 0.8 + 0.2
    return torch.mean(weight * (pooled - target_level) ** 2)


def _color_constancy_loss(enh: torch.Tensor) -> torch.Tensor:
    """Gray-world color balance loss preventing night streetlight color drift."""
    mean_rgb = enh.mean(dim=(2, 3))
    drg = (mean_rgb[:, 0] - mean_rgb[:, 1]) ** 2
    dgb = (mean_rgb[:, 1] - mean_rgb[:, 2]) ** 2
    drb = (mean_rgb[:, 0] - mean_rgb[:, 2]) ** 2
    return torch.mean(drg + dgb + drb)


def neurolux_ssl_loss(
    inp: torch.Tensor,
    decomp: dict[str, torch.Tensor],
    target_exposure: float = 0.50,
    use_intrinsic: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute self-supervised intrinsic decomposition and enhancement losses (no paired labels)."""
    enh = decomp["enhanced"]
    shading = decomp["shading"]
    recon = decomp["reconstructed"]
    delta = decomp["albedo_delta"]

    max_rgb, _ = torch.max(inp, dim=1, keepdim=True)
    l_rec = F.l1_loss(recon, inp) if use_intrinsic else torch.zeros((), device=inp.device)
    l_init = F.l1_loss(shading, torch.clamp(max_rgb, min=0.06)) if use_intrinsic else torch.zeros((), device=inp.device)
    l_tv = _illumination_smoothness_loss(shading, inp) if use_intrinsic else torch.zeros((), device=inp.device)
    l_exp = _exposure_control_loss(enh, target_level=target_exposure)
    l_spa = _spatial_consistency_loss(enh, inp)
    l_col = _color_constancy_loss(enh)
    l_reg = torch.mean(torch.abs(delta))

    total = (
        1.5 * l_rec
        + 0.4 * l_init
        + 0.8 * l_tv
        + 4.0 * l_exp
        + 6.0 * l_spa
        + 1.5 * l_col
        + 0.3 * l_reg
    )
    breakdown = {
        "total": float(total.item()),
        "l_rec": float(l_rec.item()),
        "l_init": float(l_init.item()),
        "l_tv": float(l_tv.item()),
        "l_exp": float(l_exp.item()),
        "l_spa": float(l_spa.item()),
        "l_col": float(l_col.item()),
        "l_reg": float(l_reg.item()),
    }
    return total, breakdown


def save_neurolux_checkpoint(
    model: NeuroLuxNet,
    out_path: str | Path,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Save NeuroLux-v2 model weights and architecture metadata."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arch": "NeuroLuxNet_v2",
        "state_dict": model.state_dict(),
        "config": {
            "base_channels": model.base_channels,
            "num_blocks": model.num_blocks,
            "infer_scale": model.infer_scale,
            "min_shading": model.min_shading,
            "use_retina": model.use_retina,
            "use_intrinsic": model.use_intrinsic,
        },
        "meta": extra_meta or {},
    }
    torch.save(payload, p)
    return p


def load_neurolux_enhancer(
    checkpoint_path: str | Path,
    device: str | None = None,
):
    """Build a BGR uint8 -> BGR uint8 callable backed by a trained NeuroLux-v2 checkpoint."""
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(Path(checkpoint_path), map_location=dev, weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    model = NeuroLuxNet(
        base_channels=int(cfg.get("base_channels", 32)),
        num_blocks=int(cfg.get("num_blocks", 4)),
        infer_scale=float(cfg.get("infer_scale", 0.25)),
        min_shading=float(cfg.get("min_shading", 0.06)),
        use_retina=bool(cfg.get("use_retina", True)),
        use_intrinsic=bool(cfg.get("use_intrinsic", True)),
    ).to(dev)
    model.load_state_dict(state_dict)
    model.eval()

    def _enhance_bgr(frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected BGR 3-channel frame for NeuroLux-v2 enhancement.")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0).to(dev)
        with torch.no_grad():
            out_rgb = model(tensor).squeeze(0).clamp(0.0, 1.0).cpu().numpy()
        out_u8 = (np.transpose(out_rgb, (1, 2, 0)) * 255.0).round().astype(np.uint8)
        return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)

    return _enhance_bgr
