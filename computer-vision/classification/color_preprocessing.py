"""Strict painted-body masking and color-classifier input preparation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IMAGENET_MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD_RGB = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class MaskingContractError(ValueError):
    """Raised when an unmasked or invalid image violates the painted-body masking contract."""


@dataclass(frozen=True)
class MaskedBodyPayload:
    """Strictly masked vehicle painted-body representation and classifier tensor."""

    masked_crop_bgr: np.ndarray
    tight_masked_bgr: np.ndarray
    tight_body_mask: np.ndarray
    body_bbox_xyxy: tuple[int, int, int, int]
    classifier_input_bgr: np.ndarray
    classifier_tensor: np.ndarray


def verify_masked_input_invariant(
    masked_crop_bgr: np.ndarray,
    painted_body_mask: np.ndarray,
) -> None:
    """Verify every pixel outside `painted_body_mask` is strictly zeroed out."""
    if masked_crop_bgr is None or masked_crop_bgr.ndim != 3 or masked_crop_bgr.shape[2] != 3:
        raise MaskingContractError("Masked image must be a (H, W, 3) uint8 BGR array.")
    if painted_body_mask is None or painted_body_mask.shape != masked_crop_bgr.shape[:2]:
        raise MaskingContractError(
            "Mask shape mismatch between masked image and painted_body_mask."
        )
    mask_bool = painted_body_mask.astype(bool, copy=False)
    if not np.any(mask_bool):
        raise MaskingContractError("painted_body_mask contains zero valid pixels.")
    outside_pixels = masked_crop_bgr[~mask_bool]
    if outside_pixels.size > 0 and np.any(outside_pixels != 0):
        raise MaskingContractError(
            "Unmasked excluded/background pixels detected outside painted_body_mask."
        )


def letterbox_masked_image(
    masked_bgr: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Resize a masked BGR cutout with aspect ratio preserved onto black `(0, 0, 0)` canvas."""
    if masked_bgr is None or masked_bgr.size == 0 or masked_bgr.ndim != 3:
        raise MaskingContractError("Cannot preprocess empty masked body cutout.")

    src_h, src_w = masked_bgr.shape[:2]
    dst_w, dst_h = int(target_size[0]), int(target_size[1])
    if dst_w <= 0 or dst_h <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")

    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    if (src_w, src_h) != (new_w, new_h):
        # Nearest/area/linear on sharp mask edges: use LINEAR for smooth paint + border pad 0.
        resized = cv2.resize(masked_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = masked_bgr

    pad_top = (dst_h - new_h) // 2
    pad_bottom = dst_h - new_h - pad_top
    pad_left = (dst_w - new_w) // 2
    pad_right = dst_w - new_w - pad_left

    canvas = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    return canvas


def preprocess_classifier_image(
    classifier_input_bgr: np.ndarray,
) -> np.ndarray:
    """Normalize exact classifier input BGR image into `(1, 3, H, W)` ImageNet float32 tensor."""
    rgb = cv2.cvtColor(classifier_input_bgr, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) * (1.0 / 255.0)
    arr = (arr - IMAGENET_MEAN_RGB) / IMAGENET_STD_RGB
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(np.expand_dims(chw, axis=0), dtype=np.float32)


def build_masked_body_payload(
    vehicle_crop_bgr: np.ndarray,
    painted_body_mask: np.ndarray,
    classifier_input_size: tuple[int, int] = (224, 224),
) -> MaskedBodyPayload:
    """Construct masked painted-body outputs reading ONLY `painted_body_mask == True` pixels."""
    if vehicle_crop_bgr is None or vehicle_crop_bgr.ndim != 3 or vehicle_crop_bgr.shape[2] != 3:
        raise MaskingContractError("vehicle_crop_bgr must be a valid (H, W, 3) array.")

    mask_bool = painted_body_mask.astype(bool, copy=False)
    if mask_bool.shape != vehicle_crop_bgr.shape[:2]:
        raise MaskingContractError(
            f"Mask shape {mask_bool.shape} does not match crop shape {vehicle_crop_bgr.shape[:2]}."
        )
    if not np.any(mask_bool):
        raise MaskingContractError("Cannot build masked body payload from an empty mask.")

    # Copy strictly the painted-body pixels; all excluded/background pixels remain 0.
    masked_crop_bgr = np.zeros_like(vehicle_crop_bgr)
    masked_crop_bgr[mask_bool] = vehicle_crop_bgr[mask_bool]

    ys, xs = np.where(mask_bool)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    tight_masked_bgr = masked_crop_bgr[y1:y2, x1:x2].copy()
    tight_body_mask = mask_bool[y1:y2, x1:x2].copy()

    # Enforce black outside tight_body_mask too before bilinear resizing.
    classifier_input_bgr = letterbox_masked_image(
        tight_masked_bgr, target_size=classifier_input_size
    )
    classifier_tensor = preprocess_classifier_image(classifier_input_bgr)

    return MaskedBodyPayload(
        masked_crop_bgr=masked_crop_bgr,
        tight_masked_bgr=tight_masked_bgr,
        tight_body_mask=tight_body_mask,
        body_bbox_xyxy=(x1, y1, x2, y2),
        classifier_input_bgr=classifier_input_bgr,
        classifier_tensor=classifier_tensor,
    )
