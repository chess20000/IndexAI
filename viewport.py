"""Locate the centered PSP picture inside a PPSSPP client-area capture."""

import numpy as np


def psp_viewport(frame_bgr: np.ndarray) -> np.ndarray:
    """Return the PSP picture at capture resolution, excluding window padding."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or not frame_bgr.size:
        raise ValueError("Expected a nonempty BGR image")

    height, width = frame_bgr.shape[:2]
    viewport_width = min(width, max(1, round(height * 480 / 272)))
    viewport_height = min(height, max(1, round(width * 272 / 480)))
    if width - viewport_width <= 1 and height - viewport_height <= 1:
        return frame_bgr
    left = (width - viewport_width) // 2
    top = (height - viewport_height) // 2
    return frame_bgr[top:top + viewport_height, left:left + viewport_width]
