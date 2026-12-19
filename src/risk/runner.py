"""End-to-end risk evaluation runner connecting tracks -> features -> scoring -> hysteresis -> alerts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.behaviour import (
    TabularBehaviourModel,
    generate_temporal_windows,
    merge_track_features,
    save_features_parquet,
)
from src.ego_motion import (
    compare_ego_motion_ablation,
    compensate_tracks,
    estimate_camera_motion_sequence,
)
from src.interaction import extract_person_vehicle_interactions
from src.pose import YOLOPoseEstimator, extract_pose_features_from_video
from src.trajectory import extract_trajectory_features
from src.utils.io import ensure_dir, write_json

from .calibration import ProbabilityCalibrator
from .hysteresis import HysteresisController
from .scoring import score_windows_dataframe


def _heuristic_preview_probs(windows_df: pd.DataFrame) -> np.ndarray:
    """Deterministic observable-primitive preview probabilities when no trained model is loaded."""
    weights = {
        "prim_approach": 0.10,
        "prim_retreat": 0.08,
        "prim_stopping_near_vehicle": 0.14,
        "prim_prolonged_stay": 0.24,
        "prim_repeated_approach_retreat": 0.25,
        "prim_movement_around_vehicle": 0.18,
        "prim_reaching_toward_vehicle": 0.22,
        "prim_leaving_after_interaction": 0.10,
    }
    scores = np.zeros(len(windows_df), dtype=np.float64)
    for col, w in weights.items():
        if col in windows_df.columns:
            scores += windows_df[col].fillna(0.0).to_numpy(dtype=np.float64) * w
    return np.clip(scores, 0.02, 0.90)


def _lookup_window_bbox(tracks_df: pd.DataFrame, track_id: int, win_end: int) -> list[float]:
    """Find the person bounding box closest to window_end for alert context."""
    sub = tracks_df[tracks_df["track_id"] == track_id]
    if sub.empty:
        return [0.0, 0.0, 0.0, 0.0]
    row = sub.iloc[(sub["frame"] - win_end).abs().argsort()[:1]].iloc[0]
    return [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]


def evaluate_run_risk(
    video: str | Path,
    run_dir: str | Path,
    fps: float = 20.0,
    scenario: str = "s1",
    enhance_mode: str = "hatre",
    pose_enabled: bool = False,
    pose_weights: str | Path = "models/pose/yolov8n-pose.pt",
    device: str | int | None = None,
    window_size: int = 30,
    window_stride: int = 10,
    min_window_frames: int = 10,
    model_path: str | Path | None = None,
    calibrator_path: str | Path | None = None,
    positive_label: str = "suspicious_associated",
    alert_threshold: float = 60.0,
    clear_threshold: float = 40.0,
    consecutive_high: int = 3,
    consecutive_low: int = 5,
    save_alert_clips: bool = True,
) -> dict[str, Any]:
    """Run downstream feature extraction, risk scoring, hysteresis, and alert export on a pipeline run."""
    out_dir = ensure_dir(run_dir)
    tracks_df = pd.read_csv(out_dir / "tracks.csv")

    ego_motion_df = pd.DataFrame()
    ego_ablation: dict[str, Any] | None = None
    active_tracks_df = tracks_df

    if scenario.lower() == "s2" and not tracks_df.empty:
        ego_motion_df, transforms = estimate_camera_motion_sequence(video=video, tracks_df=tracks_df)
        comp_df = compensate_tracks(tracks_df, transforms)
        ego_motion_df.to_csv(out_dir / "ego_motion.csv", index=False)
        comp_df.to_csv(out_dir / "tracks_compensated.csv", index=False)
        ego_ablation = compare_ego_motion_ablation(tracks_df, comp_df, ego_motion_df, fps=fps)
        write_json(out_dir / "ego_motion_ablation.json", ego_ablation)
        active_tracks_df = comp_df

    traj_df = extract_trajectory_features(active_tracks_df, fps=fps)
    inter_df = extract_person_vehicle_interactions(active_tracks_df, fps=fps)
    traj_df.to_csv(out_dir / "trajectories.csv", index=False)
    inter_df.to_csv(out_dir / "interactions.csv", index=False)

    pose_df: pd.DataFrame | None = None
    if pose_enabled and not tracks_df.empty:
        estimator = YOLOPoseEstimator(weights=pose_weights, device=device)
        pose_df = extract_pose_features_from_video(
            video=video,
            tracks_df=tracks_df,
            out_csv=out_dir / "pose_features.csv",
            pose_estimator=estimator,
            enhance=enhance_mode,
            fps=fps,
        )

    merged = merge_track_features(traj_df, inter_df, pose_df)
    windows_df = generate_temporal_windows(
        merged,
        window_size=window_size,
        window_stride=window_stride,
        min_window_frames=min_window_frames,
    )

    if windows_df.empty:
        return {
            "scored_windows": windows_df,
            "alerts": [],
            "pose_df": pose_df if pose_df is not None else pd.DataFrame(),
            "ego_motion_df": ego_motion_df,
            "ego_ablation": ego_ablation,
            "score_source": "none",
        }

    if model_path is not None and Path(model_path).exists():
        model = TabularBehaviourModel.load(model_path)
        probs_mat = model.predict_proba(windows_df)
        pos_idx = (
            model.class_names.index(positive_label)
            if positive_label in model.class_names
            else min(1, probs_mat.shape[1] - 1)
        )
        raw_probs = probs_mat[:, pos_idx]
        score_source = f"trained_model:{Path(model_path).name}"
    else:
        raw_probs = _heuristic_preview_probs(windows_df)
        score_source = "heuristic_primitive_preview"

    if calibrator_path is not None and Path(calibrator_path).exists():
        cal = ProbabilityCalibrator.load(calibrator_path)
        cal_probs = cal.transform(raw_probs)
    else:
        cal_probs = raw_probs

    scored_df = score_windows_dataframe(windows_df, cal_probs)
    save_features_parquet(scored_df, out_dir / "features_scored.parquet")

    # Chronological hysteresis + alert generation
    from src.alerts import AlertManager

    hys = HysteresisController(
        alert_threshold=alert_threshold,
        clear_threshold=clear_threshold,
        consecutive_high=consecutive_high,
        consecutive_low=consecutive_low,
    )
    alert_mgr = AlertManager(out_dir=out_dir, source_video=video)
    if alert_mgr.alerts_path.exists():
        alert_mgr.alerts_path.unlink()

    events: list[str] = []
    alerts: list[dict[str, Any]] = []
    ordered = scored_df.sort_values(["window_start", "track_id"]).reset_index(drop=True)
    for row in ordered.to_dict("records"):
        tid = int(row["track_id"])
        ev = hys.update(tid, float(row["risk_score"]))
        events.append(ev)
        if ev == "triggered":
            bbox = _lookup_window_bbox(tracks_df, tid, int(row["window_end"]))
            rec = alert_mgr.emit_alert(
                person_id=tid,
                risk_score=float(row["risk_score"]),
                evidence=list(row["evidence"]),
                bbox=bbox,
                window_start=int(row["window_start"]),
                window_end=int(row["window_end"]),
                save_clip=save_alert_clips,
            )
            alerts.append(rec)

    ordered["hysteresis_event"] = events
    return {
        "scored_windows": ordered,
        "alerts": alerts,
        "pose_df": pose_df if pose_df is not None else pd.DataFrame(),
        "ego_motion_df": ego_motion_df,
        "ego_ablation": ego_ablation,
        "score_source": score_source,
    }
