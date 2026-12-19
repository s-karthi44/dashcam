"""Pluggable low-light frame enhancement registry."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .classical import (
    CLASSICAL_ENHANCERS,
    blur_score,
    enhance_classical,
    enhance_classical_fast,
    enhance_none,
)
from .hatre import HATRE, enhance_hatre
from .learned import LearnedEnhancer, enhance_learned
from .neurolux import NeuroLuxNet, load_neurolux_enhancer, neurolux_ssl_loss, save_neurolux_checkpoint

ENHANCER_MODES = ("none", "classical_fast", "classical", "hatre", "learned")


def get_enhancer(
    mode: str = "hatre",
    learned_checkpoint: str | Path | None = None,
    device: str | None = None,
    learned_fallback: bool = True,
) -> Callable[[np.ndarray], np.ndarray]:
    """Return a frame enhancer callable: BGR uint8 -> BGR uint8.

    For stateful enhancers like 'hatre', returns a fresh per-run instance.
    """
    if mode in CLASSICAL_ENHANCERS:
        return CLASSICAL_ENHANCERS[mode]
    if mode == "hatre":
        return HATRE()
    if mode == "learned":
        return LearnedEnhancer(
            checkpoint_path=learned_checkpoint,
            device=device,
            fallback_to_none=learned_fallback,
        )
    raise ValueError(f"Unknown enhancement mode '{mode}'. Choose from: {ENHANCER_MODES}")


ENHANCERS = {
    **CLASSICAL_ENHANCERS,
    "hatre": enhance_hatre,
    "learned": enhance_learned,
}

__all__ = [
    "ENHANCER_MODES",
    "ENHANCERS",
    "CLASSICAL_ENHANCERS",
    "HATRE",
    "LearnedEnhancer",
    "NeuroLuxNet",
    "blur_score",
    "enhance_none",
    "enhance_classical",
    "enhance_classical_fast",
    "enhance_hatre",
    "enhance_learned",
    "get_enhancer",
    "load_neurolux_enhancer",
    "neurolux_ssl_loss",
    "save_neurolux_checkpoint",
]
