"""Unit tests for low-light enhancement and blur scoring (PRD Section 28)."""

import cv2
import numpy as np
import pytest

from src.enhancement import (
    HATRE,
    LearnedEnhancer,
    blur_score,
    enhance_classical,
    enhance_classical_fast,
    enhance_hatre,
    enhance_none,
    get_enhancer,
)


def _sample_frame(h: int = 96, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = rng.integers(10, 60, size=(h, w, 3), dtype=np.uint8)
    cv2.rectangle(frame, (20, 20), (80, 70), (140, 180, 200), 2)
    return frame


@pytest.mark.parametrize("mode", ["none", "classical_fast", "classical", "hatre"])
def test_enhancement_returns_valid_bgr_uint8(mode: str) -> None:
    frame = _sample_frame()
    enh = get_enhancer(mode)
    out = enh(frame)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.uint8
    assert out.shape == frame.shape


def test_direct_classical_functions() -> None:
    frame = _sample_frame()
    assert np.array_equal(enhance_none(frame), frame)
    assert enhance_classical_fast(frame).shape == frame.shape
    assert enhance_classical(frame).shape == frame.shape
    assert enhance_hatre(frame).shape == frame.shape


def test_hatre_temporal_state_reset_and_resolution_change() -> None:
    enh_a = get_enhancer("hatre")
    enh_b = get_enhancer("hatre")
    assert isinstance(enh_a, HATRE)
    assert enh_a is not enh_b

    frame1 = _sample_frame(96, 128)
    # Add a bright headlight patch to exercise highlight protection
    cv2.circle(frame1, (64, 48), 10, (255, 255, 255), -1)
    out1 = enh_a(frame1)
    assert out1.dtype == np.uint8 and out1.shape == frame1.shape
    assert enh_a.prev_L is not None and enh_a.prev_Y is not None

    # Second frame at a different resolution must cleanly reset temporal buffers
    frame2 = _sample_frame(120, 160)
    out2 = enh_a(frame2)
    assert out2.dtype == np.uint8 and out2.shape == frame2.shape

    enh_a.reset()
    assert enh_a.prev_L is None and enh_a.prev_Y is None


def test_blur_score_orders_sharp_above_blurry() -> None:
    sharp = _sample_frame()
    blurry = cv2.GaussianBlur(sharp, (15, 15), 5.0)
    s_sharp = blur_score(sharp)
    s_blur = blur_score(blurry)
    assert isinstance(s_sharp, float)
    assert s_sharp > s_blur >= 0.0


def test_learned_enhancer_missing_checkpoint_fallback_and_strict() -> None:
    frame = _sample_frame()
    fallback_enh = LearnedEnhancer(checkpoint_path="models/enhancement/missing.pt", fallback_to_none=True)
    assert not fallback_enh.available
    assert np.array_equal(fallback_enh(frame), frame)

    with pytest.raises(FileNotFoundError):
        LearnedEnhancer(checkpoint_path="models/enhancement/missing.pt", fallback_to_none=False)


def test_invalid_enhancement_mode_raises() -> None:
    with pytest.raises(ValueError):
        get_enhancer("unknown_mode")


def test_neurolux_intrinsic_decomposition_and_checkpoint(tmp_path) -> None:
    import torch

    from src.enhancement import NeuroLuxNet, neurolux_ssl_loss, save_neurolux_checkpoint

    model = NeuroLuxNet(base_channels=16, num_blocks=2, infer_scale=0.5)
    x = torch.rand(2, 3, 48, 64)
    decomp = model.decompose(x)
    assert set(["enhanced", "albedo", "shading", "reconstructed"]).issubset(decomp.keys())
    assert decomp["enhanced"].shape == x.shape
    assert decomp["shading"].shape == (2, 1, 48, 64)

    loss, parts = neurolux_ssl_loss(x, decomp)
    assert float(loss.item()) > 0.0
    assert "l_rec" in parts and "l_exp" in parts

    ckpt = save_neurolux_checkpoint(model, tmp_path / "neurolux_test.pt")
    enh = get_enhancer("learned", learned_checkpoint=ckpt, device="cpu", learned_fallback=False)
    frame = _sample_frame(96, 128)
    out = enh(frame)
    assert out.dtype == np.uint8 and out.shape == frame.shape
