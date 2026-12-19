"""Self-supervised training script for NeuroLux-v2 (Intrinsic Shading/Albedo Decomposition).

Trains NeuroLuxNet without paired bright/dark ground truth using zero-reference
intrinsic reconstruction, illumination smoothness, spatial contrast, exposure control,
and color constancy losses across real night dashcam frames.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.enhancement.neurolux import (
    NeuroLuxNet,
    neurolux_ssl_loss,
    save_neurolux_checkpoint,
)
from src.utils.io import ensure_dir, write_json

DEFAULT_TRAIN_CLIPS = [
    "Copy of human2.MP4",
    "Copy of humanvideo.MP4",
    "Copy of objectcar.MP4",
    "Copy of objectdetect_2.MP4",
    "Copy of objecthouse.MP4",
    "Copy of petrol.MP4",
]
DEFAULT_VAL_CLIPS = [
    "Copy of objectdetect_1.MP4",
    "Copy of objecttruck.MP4",
]


def _sample_video_tensors(
    video_paths: list[Path],
    frames_per_clip: int = 24,
    width: int = 512,
    height: int = 288,
) -> torch.Tensor:
    tensors: list[np.ndarray] = []
    for vp in video_paths:
        if not vp.exists():
            continue
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            continue
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            cap.release()
            continue
        indices = np.linspace(0, max(0, total - 1), num=min(frames_per_clip, total), dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensors.append(np.transpose(rgb, (2, 0, 1)))
        cap.release()

    if not tensors:
        raise RuntimeError("No training frames could be sampled from the specified videos.")
    return torch.from_numpy(np.stack(tensors, axis=0))


def train_neurolux(
    clips_dir: str | Path = "data/raw/last_7_clips",
    out_checkpoint: str | Path = "models/enhancement/neurolux_v2.pt",
    metrics_out: str | Path = "models/enhancement/neurolux_v2_metrics.json",
    epochs: int = 18,
    batch_size: int = 8,
    lr: float = 1e-3,
    frames_per_clip: int = 24,
    target_exposure: float = 0.50,
    seed: int = 42,
    use_retina: bool = True,
    use_intrinsic: bool = True,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    base = Path(clips_dir)
    train_paths = [base / name for name in DEFAULT_TRAIN_CLIPS if (base / name).exists()]
    val_paths = [base / name for name in DEFAULT_VAL_CLIPS if (base / name).exists()]
    if not train_paths:
        raise FileNotFoundError(f"No training night clips found in {base}")

    t0 = time.time()
    x_train = _sample_video_tensors(train_paths, frames_per_clip=frames_per_clip)
    x_val = _sample_video_tensors(val_paths, frames_per_clip=max(8, frames_per_clip // 2)) if val_paths else x_train[:16]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NeuroLuxNet(
        base_channels=32,
        num_blocks=4,
        infer_scale=0.25,
        min_shading=0.06,
        use_retina=use_retina,
        use_intrinsic=use_intrinsic,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True)

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses: list[float] = []
        for (bx,) in loader:
            bx = bx.to(device)
            optimizer.zero_grad(set_to_none=True)
            decomp = model.decompose(bx)
            loss, _ = neurolux_ssl_loss(bx, decomp, target_exposure=target_exposure, use_intrinsic=use_intrinsic)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        with torch.no_grad():
            vx = x_val.to(device)
            v_decomp = model.decompose(vx)
            v_loss, v_break = neurolux_ssl_loss(vx, v_decomp, target_exposure=target_exposure, use_intrinsic=use_intrinsic)
            inp_luma = float((0.299 * vx[:, 0] + 0.587 * vx[:, 1] + 0.114 * vx[:, 2]).mean().item())
            enh = v_decomp["enhanced"]
            enh_luma = float((0.299 * enh[:, 0] + 0.587 * enh[:, 1] + 0.114 * enh[:, 2]).mean().item())
            mean_shading = float(v_decomp["shading"].mean().item())
            mean_albedo = float(v_decomp["albedo"].mean().item())

        tr_mean = float(np.mean(train_losses))
        va_val = float(v_loss.item())
        if va_val < best_val:
            best_val = va_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        row = {
            "epoch": epoch,
            "train_loss": round(tr_mean, 5),
            "val_loss": round(va_val, 5),
            "val_l_rec": round(v_break["l_rec"], 5),
            "val_l_exp": round(v_break["l_exp"], 5),
            "val_l_spa": round(v_break["l_spa"], 5),
            "val_inp_luma": round(inp_luma, 4),
            "val_enh_luma": round(enh_luma, 4),
            "val_mean_shading": round(mean_shading, 4),
            "val_mean_albedo": round(mean_albedo, 4),
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}/{epochs} | train={tr_mean:.4f} | val={va_val:.4f} | "
            f"luma {inp_luma:.3f}->{enh_luma:.3f} | S={mean_shading:.3f} R={mean_albedo:.3f}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    wall_s = round(time.time() - t0, 2)
    meta = {
        "train_clips": [p.name for p in train_paths],
        "val_clips": [p.name for p in val_paths],
        "num_train_frames": int(len(x_train)),
        "num_val_frames": int(len(x_val)),
        "epochs": int(epochs),
        "n_params": int(n_params),
        "best_val_loss": round(best_val, 5),
        "wall_seconds": wall_s,
        "target_exposure": float(target_exposure),
        "use_retina": bool(use_retina),
        "use_intrinsic": bool(use_intrinsic),
        "device": str(device),
    }
    ckpt_path = save_neurolux_checkpoint(model, out_checkpoint, extra_meta=meta)

    metrics = {**meta, "checkpoint": str(ckpt_path), "history": history}
    ensure_dir(Path(metrics_out).parent)
    write_json(metrics_out, metrics)
    print(f"Saved NeuroLux-v2 checkpoint to {ckpt_path} ({n_params} params) in {wall_s}s")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Self-supervised NeuroLux-v2 intrinsic decomposition trainer")
    p.add_argument("--clips-dir", default="data/raw/last_7_clips")
    p.add_argument("--out", default="models/enhancement/neurolux_v2.pt")
    p.add_argument("--metrics", default="models/enhancement/neurolux_v2_metrics.json")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--frames-per-clip", type=int, default=24)
    p.add_argument("--target-exposure", type=float, default=0.50)
    p.add_argument("--no-retina", action="store_true")
    p.add_argument("--no-intrinsic", action="store_true")
    args = p.parse_args()
    train_neurolux(
        clips_dir=args.clips_dir,
        out_checkpoint=args.out,
        metrics_out=args.metrics,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        frames_per_clip=args.frames_per_clip,
        target_exposure=args.target_exposure,
        use_retina=not args.no_retina,
        use_intrinsic=not args.no_intrinsic,
    )


if __name__ == "__main__":
    main()
