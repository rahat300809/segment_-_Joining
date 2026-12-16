"""Input pre-processing shared by training and inference.

``"none"``  the image is used as is;
``"clahe"`` contrast-limited adaptive histogram equalisation of the lightness channel (LAB), which
            evens out the illumination of fundus images and brings thin vessels up.

A model remembers its mode in ``model.preprocess`` (set in ``train._new_model`` and
``train.load_backbone``), so ``uncertainty.predict`` applies the same transform that was used in training.
"""
from __future__ import annotations

import numpy as np

MODES = ("none", "clahe")


def apply_preprocess(rgb: np.ndarray, mode: str = "none", clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """(H, W, 3) uint8 -> (H, W, 3) uint8."""
    mode = (mode or "none").lower()
    if mode in ("none", ""):
        return rgb
    if mode != "clahe":
        raise ValueError(f"unknown preprocess '{mode}'; choose from {MODES}")
    import cv2

    img = np.ascontiguousarray(rgb if rgb.dtype == np.uint8 else np.clip(rgb, 0, 255).astype(np.uint8))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
