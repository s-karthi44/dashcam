"""Optional learned low-light frame enhancer interface (NeuroLux-v2).

Per PRD FR-03, the learned enhancer remains optional and must not break the
pipeline if its checkpoint is unavailable (when fallback_to_none=True).
When a NeuroLux-v2 checkpoint is present and no custom loader is passed,
LearnedEnhancer loads NeuroLuxNet via load_neurolux_enhancer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from src.utils.io import resolve_path
from src.utils.logging import get_logger

from .neurolux import load_neurolux_enhancer

logger = get_logger(__name__)


class LearnedEnhancer:
    """Pluggable wrapper for a learned low-light enhancement checkpoint."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str | None = None,
        fallback_to_none: bool = True,
        model_loader: Callable[[Path, str | None], Callable[[np.ndarray], np.ndarray]] | None = None,
    ) -> None:
        self.checkpoint_path = resolve_path(checkpoint_path) if checkpoint_path else None
        self.device = device
        self.fallback_to_none = fallback_to_none
        self.available = False
        self._fn: Callable[[np.ndarray], np.ndarray] | None = None

        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            msg = (
                f"Learned enhancement checkpoint unavailable: {self.checkpoint_path}. "
                "Provide a valid checkpoint path via config or CLI."
            )
            if not self.fallback_to_none:
                raise FileNotFoundError(msg)
            logger.warning("%s Falling back to unenhanced ('none') frames.", msg)
            return

        loader = model_loader or load_neurolux_enhancer
        self._fn = loader(self.checkpoint_path, self.device)
        self.available = True

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Enhance a BGR uint8 frame, or return unchanged in fallback mode."""
        if not self.available or self._fn is None:
            return frame
        out = self._fn(frame)
        if out.dtype != np.uint8 or out.shape != frame.shape:
            raise ValueError(
                f"Learned enhancer returned invalid output shape/dtype: {out.shape}, {out.dtype}"
            )
        return out


def enhance_learned(
    frame: np.ndarray,
    checkpoint_path: str | Path | None = None,
    device: str | None = None,
    fallback_to_none: bool = True,
) -> np.ndarray:
    """Stateless convenience wrapper around LearnedEnhancer."""
    enhancer = LearnedEnhancer(
        checkpoint_path=checkpoint_path,
        device=device,
        fallback_to_none=fallback_to_none,
    )
    return enhancer(frame)
