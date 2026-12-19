"""Ultralytics YOLO-Pose wrapper with quality gating and fallback (PRD Section 9 & 10).

If a person bounding box is too small, keypoint confidence is below threshold,
or pose estimation is unavailable, pose_usable is set to 0 and kinematic
features fall back to safe zero defaults so the pipeline never fails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.enhancement import get_enhancer
from src.interaction.person_vehicle import VEHICLE_CLASSES
from src.utils.io import ensure_dir, resolve_path

# Standard COCO-17 keypoint indices used by Ultralytics YOLO-Pose
COCO_KP = {
    "nose": 0,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
}

POSE_FEATURE_COLUMNS = [
    "frame",
    "track_id",
    "pose_usable",
    "pose_confidence",
    "left_wrist_velocity",
    "right_wrist_velocity",
    "max_wrist_velocity",
    "max_wrist_acceleration",
    "arm_extension",
    "hand_to_vehicle_distance",
    "body_bend",
    "torso_orientation",
    "relative_hand_x",
    "relative_hand_y",
]


def _box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two xyxy bounding boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _point_to_box_distance(px: float, py: float, box: np.ndarray) -> float:
    """Compute non-negative Euclidean distance from a 2D point to an xyxy box."""
    bx1, by1, bx2, by2 = map(float, box)
    dx = max(0.0, bx1 - px, px - bx2)
    dy = max(0.0, by1 - py, py - by2)
    return float(np.hypot(dx, dy))


def _fallback_row(frame: int, track_id: int, pose_conf: float = 0.0) -> dict[str, Any]:
    """Return safe fallback pose feature row when pose is gated out or unavailable."""
    return {
        "frame": int(frame),
        "track_id": int(track_id),
        "pose_usable": 0,
        "pose_confidence": round(float(pose_conf), 4),
        "left_wrist_velocity": 0.0,
        "right_wrist_velocity": 0.0,
        "max_wrist_velocity": 0.0,
        "max_wrist_acceleration": 0.0,
        "arm_extension": 0.0,
        "hand_to_vehicle_distance": 0.0,
        "body_bend": 0.0,
        "torso_orientation": 0.0,
        "relative_hand_x": 0.0,
        "relative_hand_y": 0.0,
    }


class YOLOPoseEstimator:
    """Reusable Ultralytics YOLO-Pose wrapper with box-size and confidence gating."""

    def __init__(
        self,
        weights: str | Path = "yolov8n-pose.pt",
        conf: float = 0.25,
        imgsz: int = 960,
        device: str | int | None = None,
        min_box_height: float = 80.0,
        min_box_width: float = 24.0,
        min_keypoint_confidence: float = 0.40,
        enabled: bool = True,
        model: Any | None = None,
    ) -> None:
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.min_box_height = float(min_box_height)
        self.min_box_width = float(min_box_width)
        self.min_keypoint_confidence = float(min_keypoint_confidence)
        self.enabled = bool(enabled)

        if not self.enabled:
            self.weights = Path(weights)
            self.model = None
            return

        if model is not None:
            self.weights = Path(weights)
            self.model = model
        else:
            from ultralytics import YOLO

            resolved = resolve_path(weights)
            weights_str = str(weights)
            if ("/" in weights_str or "\\" in weights_str) and not resolved.exists():
                raise FileNotFoundError(f"Pose weights not found: {weights}")
            self.weights = resolved
            self.model = YOLO(str(resolved if resolved.exists() else weights))

    def is_box_eligible(self, box_xyxy: np.ndarray) -> bool:
        """Check bounding-box dimensions against pose gating thresholds."""
        if not self.enabled:
            return False
        w = float(box_xyxy[2] - box_xyxy[0])
        h = float(box_xyxy[3] - box_xyxy[1])
        return h >= self.min_box_height and w >= self.min_box_width

    def predict_frame(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run YOLO-Pose on a BGR frame.

        Returns:
            boxes_xyxy: (N, 4) float32
            kpts_xy:    (N, 17, 2) float32
            kpts_conf:  (N, 17) float32
        """
        if not self.enabled or self.model is None:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0, 17, 2), dtype=np.float32),
                np.zeros((0, 17), dtype=np.float32),
            )
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected BGR 3-channel frame for pose estimation.")

        res = self.model.predict(
            frame,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
            device=self.device,
        )[0]

        boxes = res.boxes
        kpts = getattr(res, "keypoints", None)
        if boxes is None or kpts is None or len(boxes) == 0 or kpts.xy is None:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0, 17, 2), dtype=np.float32),
                np.zeros((0, 17), dtype=np.float32),
            )

        b_xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        k_xy = kpts.xy.cpu().numpy().astype(np.float32)
        if getattr(kpts, "conf", None) is not None:
            k_conf = kpts.conf.cpu().numpy().astype(np.float32)
        else:
            k_conf = np.ones((len(k_xy), k_xy.shape[1]), dtype=np.float32)
        return b_xyxy, k_xy, k_conf


def keypoints_to_kinematics(
    track_rows: list[dict[str, Any]],
    pose_predictions_by_frame: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    vehicle_boxes_by_frame: dict[int, list[np.ndarray]] | None = None,
    fps: float = 30.0,
    min_box_height: float = 80.0,
    min_box_width: float = 24.0,
    min_keypoint_confidence: float = 0.40,
    iou_match_threshold: float = 0.25,
    save_raw_keypoints: bool = False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Associate frame pose detections with person track IDs and compute kinematic features.

    Pure post-processing function so gating, fallback, and kinematics are directly testable.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    if not track_rows:
        return pd.DataFrame(columns=POSE_FEATURE_COLUMNS), []

    vehicle_boxes_by_frame = vehicle_boxes_by_frame or {}
    sorted_rows = sorted(track_rows, key=lambda r: (int(r["track_id"]), int(r["frame"])))

    prev_state: dict[int, dict[str, Any]] = {}
    out_rows: list[dict[str, Any]] = []
    raw_records: list[dict[str, Any]] = []

    for rec in sorted_rows:
        frame = int(rec["frame"])
        tid = int(rec["track_id"])
        pbox = np.array([rec["x1"], rec["y1"], rec["x2"], rec["y2"]], dtype=np.float64)
        bw = max(1.0, float(pbox[2] - pbox[0]))
        bh = max(1.0, float(pbox[3] - pbox[1]))
        pcx = 0.5 * (pbox[0] + pbox[2])
        pcy = 0.5 * (pbox[1] + pbox[3])

        # Gate 1: bounding box size
        if bh < min_box_height or bw < min_box_width:
            out_rows.append(_fallback_row(frame, tid, pose_conf=0.0))
            prev_state[tid] = {"frame": frame, "usable": False}
            continue

        preds = pose_predictions_by_frame.get(frame)
        if preds is None or len(preds[0]) == 0:
            out_rows.append(_fallback_row(frame, tid, pose_conf=0.0))
            prev_state[tid] = {"frame": frame, "usable": False}
            continue

        det_boxes, det_kpts_xy, det_kpts_conf = preds
        best_idx = -1
        best_iou = iou_match_threshold
        for idx in range(len(det_boxes)):
            iou = _box_iou(pbox, det_boxes[idx])
            if iou >= best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx < 0:
            out_rows.append(_fallback_row(frame, tid, pose_conf=0.0))
            prev_state[tid] = {"frame": frame, "usable": False}
            continue

        kxy = np.asarray(det_kpts_xy[best_idx], dtype=np.float64)
        kconf = np.asarray(det_kpts_conf[best_idx], dtype=np.float64)
        mean_conf = float(np.mean(kconf)) if len(kconf) else 0.0

        # Gate 2: keypoint confidence
        if mean_conf < min_keypoint_confidence:
            out_rows.append(_fallback_row(frame, tid, pose_conf=mean_conf))
            prev_state[tid] = {"frame": frame, "usable": False}
            continue

        if save_raw_keypoints:
            raw_records.append(
                {
                    "frame": frame,
                    "track_id": tid,
                    "mean_conf": round(mean_conf, 4),
                    "keypoints_xy": kxy.round(2).tolist(),
                    "keypoints_conf": kconf.round(4).tolist(),
                }
            )

        lw_idx, rw_idx = COCO_KP["left_wrist"], COCO_KP["right_wrist"]
        ls_idx, rs_idx = COCO_KP["left_shoulder"], COCO_KP["right_shoulder"]
        lh_idx, rh_idx = COCO_KP["left_hip"], COCO_KP["right_hip"]

        lw_ok = kconf[lw_idx] >= min_keypoint_confidence
        rw_ok = kconf[rw_idx] >= min_keypoint_confidence
        ls_ok = kconf[ls_idx] >= min_keypoint_confidence
        rs_ok = kconf[rs_idx] >= min_keypoint_confidence
        lh_ok = kconf[lh_idx] >= min_keypoint_confidence
        rh_ok = kconf[rh_idx] >= min_keypoint_confidence

        lw = kxy[lw_idx]
        rw = kxy[rw_idx]
        ls = kxy[ls_idx]
        rs = kxy[rs_idx]

        # Wrist velocities and acceleration
        st = prev_state.get(tid)
        lw_vel = rw_vel = max_vel = max_acc = 0.0
        if st and st.get("usable"):
            dt = max(1.0, float(frame - st["frame"])) / fps
            if lw_ok and st.get("lw_ok"):
                lw_vel = float(np.hypot(*(lw - st["lw"])) / dt)
            if rw_ok and st.get("rw_ok"):
                rw_vel = float(np.hypot(*(rw - st["rw"])) / dt)
            max_vel = max(lw_vel, rw_vel)
            if st.get("max_vel") is not None:
                max_acc = float((max_vel - st["max_vel"]) / dt)

        # Normalized arm extension (shoulder to wrist / box height)
        ext_left = float(np.hypot(*(lw - ls)) / bh) if (lw_ok and ls_ok) else 0.0
        ext_right = float(np.hypot(*(rw - rs)) / bh) if (rw_ok and rs_ok) else 0.0
        arm_extension = max(ext_left, ext_right)

        # Hand-to-vehicle distance (minimum over visible wrists & frame vehicles)
        vboxes = vehicle_boxes_by_frame.get(frame, [])
        hand_veh_dist = 0.0
        if vboxes and (lw_ok or rw_ok):
            dists = []
            for vbox in vboxes:
                if lw_ok:
                    dists.append(_point_to_box_distance(lw[0], lw[1], vbox))
                if rw_ok:
                    dists.append(_point_to_box_distance(rw[0], rw[1], vbox))
            if dists:
                hand_veh_dist = float(min(dists))

        # Torso orientation (shoulder vector angle) and body bend from vertical
        torso_orientation = 0.0
        if ls_ok and rs_ok:
            s_vec = rs - ls
            torso_orientation = float(np.arctan2(s_vec[1], s_vec[0]))

        body_bend = 0.0
        if (ls_ok or rs_ok) and (lh_ok or rh_ok):
            mid_sh = (
                0.5 * (ls + rs)
                if (ls_ok and rs_ok)
                else (ls if ls_ok else rs)
            )
            mid_hip = (
                0.5 * (kxy[lh_idx] + kxy[rh_idx])
                if (lh_ok and rh_ok)
                else (kxy[lh_idx] if lh_ok else kxy[rh_idx])
            )
            # Vector from hip up to shoulder; vertical upright is (0, -1) in image coords
            vec = mid_sh - mid_hip
            norm = float(np.hypot(vec[0], vec[1]))
            if norm > 1e-6:
                cos_theta = np.clip((-vec[1]) / norm, -1.0, 1.0)
                body_bend = float(np.degrees(np.arccos(cos_theta)))

        # Relative hand position (dominant extended wrist relative to person center)
        rel_x = rel_y = 0.0
        if lw_ok or rw_ok:
            dominant = lw if ext_left >= ext_right and lw_ok else (rw if rw_ok else lw)
            rel_x = float((dominant[0] - pcx) / bw)
            rel_y = float((dominant[1] - pcy) / bh)

        out_rows.append(
            {
                "frame": frame,
                "track_id": tid,
                "pose_usable": 1,
                "pose_confidence": round(mean_conf, 4),
                "left_wrist_velocity": round(lw_vel, 3),
                "right_wrist_velocity": round(rw_vel, 3),
                "max_wrist_velocity": round(max_vel, 3),
                "max_wrist_acceleration": round(max_acc, 3),
                "arm_extension": round(arm_extension, 4),
                "hand_to_vehicle_distance": round(hand_veh_dist, 3),
                "body_bend": round(body_bend, 3),
                "torso_orientation": round(torso_orientation, 4),
                "relative_hand_x": round(rel_x, 4),
                "relative_hand_y": round(rel_y, 4),
            }
        )

        prev_state[tid] = {
            "frame": frame,
            "usable": True,
            "lw": lw.copy(),
            "rw": rw.copy(),
            "lw_ok": lw_ok,
            "rw_ok": rw_ok,
            "max_vel": max_vel,
        }

    df_out = pd.DataFrame(out_rows, columns=POSE_FEATURE_COLUMNS)
    df_out = df_out.sort_values(["frame", "track_id"]).reset_index(drop=True)
    return df_out, raw_records


def extract_pose_features_from_video(
    video: str | Path,
    tracks_df: pd.DataFrame,
    out_csv: str | Path | None = None,
    pose_estimator: YOLOPoseEstimator | None = None,
    enhance: str = "hatre",
    fps: float | None = None,
    save_raw_keypoints: bool = False,
) -> pd.DataFrame:
    """Run gated YOLO-Pose across tracked frames and return pose kinematic features."""
    if tracks_df.empty:
        df_empty = pd.DataFrame(columns=POSE_FEATURE_COLUMNS)
        if out_csv:
            ensure_dir(Path(out_csv).parent)
            df_empty.to_csv(out_csv, index=False)
        return df_empty

    estimator = pose_estimator or YOLOPoseEstimator()
    persons = tracks_df[tracks_df["class"] == "person"].copy()
    if persons.empty:
        df_empty = pd.DataFrame(columns=POSE_FEATURE_COLUMNS)
        if out_csv:
            ensure_dir(Path(out_csv).parent)
            df_empty.to_csv(out_csv, index=False)
        return df_empty

    vehicles = tracks_df[tracks_df["class"].isin(VEHICLE_CLASSES)]
    vehicle_boxes_by_frame: dict[int, list[np.ndarray]] = {}
    for rec in vehicles[["frame", "x1", "y1", "x2", "y2"]].to_dict("records"):
        vehicle_boxes_by_frame.setdefault(int(rec["frame"]), []).append(
            np.array([rec["x1"], rec["y1"], rec["x2"], rec["y2"]], dtype=np.float64)
        )

    person_records = persons[["frame", "track_id", "x1", "y1", "x2", "y2"]].to_dict("records")
    # Determine which frames actually have at least one eligible person box
    eligible_frames: set[int] = set()
    for rec in person_records:
        box = np.array([rec["x1"], rec["y1"], rec["x2"], rec["y2"]], dtype=np.float64)
        if estimator.is_box_eligible(box):
            eligible_frames.add(int(rec["frame"]))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    video_fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    enh = get_enhancer(enhance)

    pose_predictions_by_frame: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if estimator.enabled and eligible_frames:
        max_target = max(eligible_frames)
        idx = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx in eligible_frames:
                proc = enh(frame)
                pose_predictions_by_frame[idx] = estimator.predict_frame(proc)
            if idx >= max_target:
                break
    cap.release()

    pose_df, raw_records = keypoints_to_kinematics(
        track_rows=person_records,
        pose_predictions_by_frame=pose_predictions_by_frame,
        vehicle_boxes_by_frame=vehicle_boxes_by_frame,
        fps=float(video_fps),
        min_box_height=estimator.min_box_height,
        min_box_width=estimator.min_box_width,
        min_keypoint_confidence=estimator.min_keypoint_confidence,
        save_raw_keypoints=save_raw_keypoints,
    )

    if out_csv:
        out_path = Path(out_csv)
        ensure_dir(out_path.parent)
        pose_df.to_csv(out_path, index=False)
        if save_raw_keypoints:
            raw_path = out_path.with_name("pose_keypoints.jsonl")
            with raw_path.open("w", encoding="utf-8") as f:
                for item in raw_records:
                    f.write(json.dumps(item) + "\n")

    return pose_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract gated YOLO-Pose kinematic features")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--tracks", required=True, help="Input tracks.csv path")
    parser.add_argument("--out", default=None, help="Output pose_features.csv path")
    parser.add_argument("--weights", default="yolov8n-pose.pt")
    parser.add_argument("--enhance", default="hatre")
    parser.add_argument("--min-box-height", type=float, default=80.0)
    parser.add_argument("--min-kpt-conf", type=float, default=0.40)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save-raw-keypoints", action="store_true")
    args = parser.parse_args()

    tracks_path = Path(args.tracks)
    out_path = Path(args.out) if args.out else tracks_path.parent / "pose_features.csv"
    tracks_df = pd.read_csv(tracks_path)

    estimator = YOLOPoseEstimator(
        weights=args.weights,
        device=args.device,
        min_box_height=args.min_box_height,
        min_keypoint_confidence=args.min_kpt_conf,
    )
    pose_df = extract_pose_features_from_video(
        video=args.video,
        tracks_df=tracks_df,
        out_csv=out_path,
        pose_estimator=estimator,
        enhance=args.enhance,
        save_raw_keypoints=args.save_raw_keypoints,
    )
    usable_rate = float(pose_df["pose_usable"].mean()) if len(pose_df) else 0.0
    print(f"Saved {len(pose_df)} pose rows to {out_path} (usable_rate={usable_rate:.2%})")


if __name__ == "__main__":
    main()
