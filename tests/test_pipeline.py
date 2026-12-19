"""Tests for YAML config loading and end-to-end pipeline output contracts."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.detection import DetectionResult
from src.pipeline import run
from src.utils.io import load_config


class _StubDetector:
    weights = Path("stub.pt")
    names = {0: "person", 2: "car"}

    def predict(self, frame, **kwargs):
        return DetectionResult(
            xyxy=np.array([[20.0, 20.0, 60.0, 100.0]], dtype=np.float32),
            conf=np.array([0.9], dtype=np.float32),
            cls=np.array([0.0], dtype=np.float32),
        )


class _StubTracker:
    def update(self, xyxy, conf, cls, frame):
        return np.array([[20.0, 20.0, 60.0, 100.0, 1.0, 0.9, 0.0]], dtype=np.float32)


def test_load_config_merges_s2_and_overrides() -> None:
    cfg = load_config("configs/s2.yaml", overrides={"video": {"stride": 2}})
    assert cfg["scenario"] == "s2"
    assert cfg["ego_motion"]["enabled"] is True
    assert cfg["video"]["stride"] == 2
    assert cfg["enhancement"]["mode"] == "hatre"


def test_pipeline_writes_expected_contracts(tmp_path: Path) -> None:
    video_path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for _ in range(6):
        writer.write(np.full((120, 160, 3), 25, dtype=np.uint8))
    writer.release()

    out_dir = tmp_path / "run_out"
    summary = run(
        video=video_path,
        out=out_dir,
        enhance="classical_fast",
        stride=2,
        save_video=True,
        save_frames=4,
        detector=_StubDetector(),
        tracker=_StubTracker(),
    )

    assert summary["frames_processed"] == 3
    assert (out_dir / "detections.csv").exists()
    assert (out_dir / "tracks.csv").exists()
    assert (out_dir / "annotated.mp4").exists()
    assert (out_dir / "frames" / "frame_0000.jpg").exists()
    assert (out_dir / "frames" / "frame_0004.jpg").exists()
    assert (out_dir / "summary.json").exists()

    det_df = pd.read_csv(out_dir / "detections.csv")
    trk_df = pd.read_csv(out_dir / "tracks.csv")
    assert list(det_df.columns) == ["frame", "class", "confidence", "x1", "y1", "x2", "y2", "blur_score"]
    assert list(trk_df.columns) == [
        "frame",
        "track_id",
        "class",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "blur_score",
    ]
    assert len(det_df) == 3
    assert len(trk_df) == 3

    loaded_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert loaded_summary["track_quality"]["total_tracks"] == 1
    assert loaded_summary["track_quality"]["duplicate_ids"] == 0
