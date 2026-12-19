"""Video -> enhance -> YOLOv8 detect -> ByteTrack/BoT-SORT -> CSV & summary logs.

Outputs (in --out):
  detections.csv  frame,class,confidence,x1,y1,x2,y2,blur_score
  tracks.csv      frame,track_id,class,confidence,x1,y1,x2,y2,blur_score
  annotated.mp4   boxes + track IDs drawn (unless --no-video)
  summary.json    metadata, FPS, per-stage latency, track counts & track quality
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from .detection import DEFAULT_CLASSES, YOLODetector
from .enhancement import ENHANCER_MODES, blur_score, get_enhancer
from .tracking import TRACKER_TYPES, create_tracker
from .utils.io import ensure_dir, load_config, write_json
from .utils.logging import get_logger
from .utils.metrics import compute_track_quality

logger = get_logger(__name__)


def run(
    video: str | Path,
    out: str | Path,
    enhance: str = "hatre",
    weights: str | Path = "models/detector/yolov8n.pt",
    conf: float = 0.25,
    imgsz: int = 960,
    classes: list[int] | None = None,
    stride: int = 1,
    max_frames: int | None = None,
    save_video: bool = True,
    save_frames: int | None = None,
    device: str | int | None = None,
    tracker_type: str = "bytetrack",
    learned_checkpoint: str | Path | None = None,
    learned_fallback: bool = True,
    short_track_threshold: int = 5,
    scenario: str = "s1",
    detector: YOLODetector | None = None,
    tracker: Any | None = None,
) -> dict[str, Any]:
    """Run Phase 1-3 video detection and tracking pipeline."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    classes = classes or list(DEFAULT_CLASSES)
    out_dir = ensure_dir(out)

    enh = get_enhancer(
        mode=enhance,
        learned_checkpoint=learned_checkpoint,
        device=None if device is None else str(device),
        learned_fallback=learned_fallback,
    )
    det_model = detector or YOLODetector(
        weights=weights,
        conf=conf,
        imgsz=imgsz,
        classes=classes,
        device=device,
    )
    names = det_model.names

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    active_tracker = tracker or create_tracker(
        tracker_type=tracker_type,
        frame_rate=max(1, round(fps / stride)),
    )

    writer = None
    if save_video:
        writer = cv2.VideoWriter(
            str(out_dir / "annotated.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps / stride,
            (w, h),
        )
    frames_dir = ensure_dir(out_dir / "frames") if save_frames is not None else None

    det_csv = out_dir / "detections.csv"
    trk_csv = out_dir / "tracks.csv"

    t_enh = t_det = t_trk = 0.0
    n = 0
    ids_by_class: dict[str, set[int]] = {}
    idx = -1
    t_start = time.time()

    with (
        det_csv.open("w", newline="", encoding="utf-8") as fd,
        trk_csv.open("w", newline="", encoding="utf-8") as ft,
    ):
        wd, wt = csv.writer(fd), csv.writer(ft)
        wd.writerow(["frame", "class", "confidence", "x1", "y1", "x2", "y2", "blur_score"])
        wt.writerow(["frame", "track_id", "class", "confidence", "x1", "y1", "x2", "y2", "blur_score"])

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % stride:
                continue
            if max_frames and n >= max_frames:
                break

            bs = blur_score(frame)
            t0 = time.time()
            proc = enh(frame)
            t1 = time.time()

            det_res = det_model.predict(proc, conf=conf, imgsz=imgsz, classes=classes, device=device)
            t2 = time.time()

            for (x1, y1, x2, y2), c, k in zip(det_res.xyxy, det_res.conf, det_res.cls):
                wd.writerow(
                    [idx, names[int(k)], f"{c:.3f}", int(x1), int(y1), int(x2), int(y2), f"{bs:.1f}"]
                )

            tracks = active_tracker.update(det_res.xyxy, det_res.conf, det_res.cls, proc)
            t3 = time.time()

            need_vis = (writer is not None) or (frames_dir is not None and idx <= save_frames)
            vis = proc.copy() if need_vis else None
            for tr in tracks:
                x1, y1, x2, y2, tid, sc, k = tr[:7]
                name = names[int(k)]
                wt.writerow(
                    [
                        idx,
                        int(tid),
                        name,
                        f"{sc:.3f}",
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2),
                        f"{bs:.1f}",
                    ]
                )
                ids_by_class.setdefault(name, set()).add(int(tid))
                if vis is not None:
                    col = (0, 255, 0) if name == "person" else (255, 160, 0)
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                    cv2.putText(
                        vis,
                        f"{name} #{int(tid)}",
                        (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        col,
                        2,
                    )
            if writer is not None:
                writer.write(vis)
            if frames_dir is not None and idx <= save_frames and vis is not None:
                cv2.imwrite(str(frames_dir / f"frame_{idx:04d}.jpg"), vis)

            t_enh += t1 - t0
            t_det += t2 - t1
            t_trk += t3 - t2
            n += 1
            if n % 25 == 0:
                logger.info("frame %d/%s  %.1f fps", idx, total or "?", n / (time.time() - t_start))

    cap.release()
    if writer is not None:
        writer.release()

    wall = time.time() - t_start
    tracks_df = pd.read_csv(trk_csv)
    track_quality = compute_track_quality(tracks_df, short_track_threshold=short_track_threshold)

    summary = {
        "video": str(video),
        "scenario": scenario,
        "enhance": enhance,
        "tracker": tracker_type,
        "weights": str(det_model.weights),
        "imgsz": imgsz,
        "conf": conf,
        "stride": stride,
        "source_fps": fps,
        "source_frame_count": total,
        "resolution": [w, h],
        "frames_processed": n,
        "wall_seconds": round(wall, 2),
        "pipeline_fps": round(n / wall, 2) if wall else None,
        "ms_per_frame": {
            "enhance": round(1000 * t_enh / max(n, 1), 1),
            "detect": round(1000 * t_det / max(n, 1), 1),
            "track": round(1000 * t_trk / max(n, 1), 1),
        },
        "unique_track_ids": {k: len(v) for k, v in ids_by_class.items()},
        "track_quality": track_quality,
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="data/interim/run1")
    p.add_argument("--config", default=None, help="Optional YAML config path (merges onto default.yaml)")
    p.add_argument("--enhance", choices=list(ENHANCER_MODES), default=None)
    p.add_argument("--tracker", choices=list(TRACKER_TYPES), default=None)
    p.add_argument("--weights", default=None)
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--stride", type=int, default=None, help="process every Nth frame")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--save-frames", type=int, default=None, help="Also save annotated JPGs up to frame index N (e.g. 50)")
    p.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu")
    p.add_argument("--learned-checkpoint", default=None)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = load_config(args.config)

    video_cfg = cfg.get("video", {})
    enh_cfg = cfg.get("enhancement", {})
    det_cfg = cfg.get("detection", {})
    trk_cfg = cfg.get("tracking", {})

    run(
        video=args.video,
        out=args.out,
        enhance=args.enhance or enh_cfg.get("mode", "hatre"),
        weights=args.weights or det_cfg.get("weights", "models/detector/yolov8n.pt"),
        conf=det_cfg.get("confidence", 0.25) if args.conf is None else args.conf,
        imgsz=det_cfg.get("image_size", 960) if args.imgsz is None else args.imgsz,
        classes=det_cfg.get("classes", DEFAULT_CLASSES),
        stride=video_cfg.get("stride", 1) if args.stride is None else args.stride,
        max_frames=video_cfg.get("max_frames") if args.max_frames is None else args.max_frames,
        save_video=False if args.no_video else bool(video_cfg.get("save_video", True)),
        save_frames=args.save_frames,
        device=det_cfg.get("device") if args.device is None else args.device,
        tracker_type=args.tracker or trk_cfg.get("type", "bytetrack"),
        learned_checkpoint=args.learned_checkpoint or enh_cfg.get("learned_checkpoint"),
        learned_fallback=bool(enh_cfg.get("learned_fallback", True)),
        short_track_threshold=int(trk_cfg.get("short_track_threshold", 5)),
        scenario=str(cfg.get("scenario", "s1")),
    )


if __name__ == "__main__":
    main()
