"""Image preprocessing and coordinate mapping for YOLO OpenVINO inference."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LetterboxInfo:
    """Metadata required to map letterboxed model coordinates back to source space."""

    scale: float
    pad_left: int
    pad_top: int
    orig_width: int
    orig_height: int
    input_width: int
    input_height: int


def preprocess_frame(
    frame: np.ndarray,
    input_size: tuple[int, int] = (640, 640),
) -> tuple[np.ndarray, LetterboxInfo]:
    """Prepare a BGR OpenCV frame for YOLO OpenVINO inference.

    Applies aspect-ratio-preserving letterbox resize with `(114, 114, 114)`
    padding, converts BGR -> RGB, transposes HWC -> NCHW, and normalizes
    pixel intensities to `[0.0, 1.0]` float32.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Input frame must be a non-empty numpy.ndarray.")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR frame (H, W, 3), got shape {frame.shape}.")

    orig_h, orig_w = frame.shape[:2]
    target_w, target_h = input_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Target input_size must be positive, got {input_size}.")

    scale = min(target_w / orig_w, target_h / orig_h)
    resized_w = int(round(orig_w * scale))
    resized_h = int(round(orig_h * scale))

    if (orig_w, orig_h) != (resized_w, resized_h):
        resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = frame

    dw = (target_w - resized_w) / 2.0
    dh = (target_h - resized_h) / 2.0
    pad_top = int(round(dh - 0.1))
    pad_bottom = int(round(dh + 0.1))
    pad_left = int(round(dw - 0.1))
    pad_right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    # Convert BGR -> RGB and normalize to NCHW float32 [0, 1].
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1))
    blob = np.expand_dims(chw, axis=0).astype(np.float32)
    blob *= 1.0 / 255.0

    info = LetterboxInfo(
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
        orig_width=orig_w,
        orig_height=orig_h,
        input_width=target_w,
        input_height=target_h,
    )
    return np.ascontiguousarray(blob), info


def scale_boxes_to_original(
    boxes_xyxy: np.ndarray,
    letterbox: LetterboxInfo,
) -> np.ndarray:
    """Rescale `[x1, y1, x2, y2]` boxes from model input space back to frame space."""
    if boxes_xyxy.size == 0:
        return boxes_xyxy.reshape(0, 4).astype(np.float32)

    scaled = boxes_xyxy.astype(np.float32).copy()
    scaled[:, [0, 2]] = (scaled[:, [0, 2]] - letterbox.pad_left) / letterbox.scale
    scaled[:, [1, 3]] = (scaled[:, [1, 3]] - letterbox.pad_top) / letterbox.scale

    scaled[:, [0, 2]] = np.clip(scaled[:, [0, 2]], 0.0, float(letterbox.orig_width))
    scaled[:, [1, 3]] = np.clip(scaled[:, [1, 3]], 0.0, float(letterbox.orig_height))
    return scaled
