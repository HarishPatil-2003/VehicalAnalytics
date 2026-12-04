"""Visual debug artifact generation for Phase 5 body segmentation and color pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from classification.body_segmenter import BodySegmentationResult
from classification.color_aggregator import VehicleColorPrediction
from classification.color_preprocessing import MaskedBodyPayload

_EXCLUDED_COLOR_BGR = (40, 40, 235)
_IGNORED_COLOR_BGR = (180, 180, 180)
_BODY_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (60, 220, 60),
    (220, 180, 40),
    (40, 210, 210),
    (210, 110, 40),
    (120, 240, 140),
    (240, 140, 200),
)


def render_raw_segmentation_overlay(
    crop_bgr: np.ndarray,
    segmentation: BodySegmentationResult,
) -> np.ndarray:
    """Render per-part carparts segmentation masks and labels onto the crop."""
    overlay = crop_bgr.copy()
    color_layer = crop_bgr.copy()

    for idx, part in enumerate(segmentation.parts):
        if part.role == "painted_body":
            color = _BODY_PALETTE_BGR[idx % len(_BODY_PALETTE_BGR)]
        elif part.role == "excluded":
            color = _EXCLUDED_COLOR_BGR
        else:
            color = _IGNORED_COLOR_BGR
        color_layer[part.mask] = color

    blended = cv2.addWeighted(overlay, 0.45, color_layer, 0.55, 0.0)
    h, w = blended.shape[:2]

    for idx, part in enumerate(segmentation.parts[:8]):
        x1, y1, x2, y2 = (int(round(v)) for v in part.bbox_xyxy)
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        tag = f"{part.class_name}:{part.confidence:.2f}"
        box_color = (
            _BODY_PALETTE_BGR[idx % len(_BODY_PALETTE_BGR)]
            if part.role == "painted_body"
            else _EXCLUDED_COLOR_BGR
            if part.role == "excluded"
            else _IGNORED_COLOR_BGR
        )
        cv2.rectangle(blended, (x1, y1), (x2, y2), box_color, 1)
        ty = max(12, y1 + 11)
        cv2.putText(blended, tag, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(blended, tag, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

    return blended


def _fit_tile(img: np.ndarray, tile_size: tuple[int, int], title: str) -> np.ndarray:
    tw, th = tile_size
    header_h = 26
    canvas = np.full((th + header_h, tw, 3), 24, dtype=np.uint8)
    body_h, body_w = th - 4, tw - 4

    if img.ndim == 2:
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        vis = img

    sh, sw = vis.shape[:2]
    if sh > 0 and sw > 0:
        scale = min(body_w / float(sw), body_h / float(sh))
        nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
        resized = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_LINEAR)
        ox = (tw - nw) // 2
        oy = header_h + (th - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

    cv2.putText(
        canvas,
        title,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (220, 240, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def save_debug_sample(
    output_dir: Path,
    sample_name: str,
    crop_bgr: np.ndarray,
    segmentation: BodySegmentationResult,
    payload: MaskedBodyPayload | None,
    prediction: VehicleColorPrediction,
    frame_index: int,
    vehicle_class: str,
    detection_confidence: float,
    bbox_xyxy: tuple[float, float, float, float],
    classifier_called: bool,
) -> Path:
    """Save the 7 required Phase 5 debug artifacts and composite review panel."""
    sample_dir = output_dir / sample_name
    sample_dir.mkdir(parents=True, exist_ok=True)

    raw_seg_bgr = render_raw_segmentation_overlay(crop_bgr, segmentation)
    body_mask_u8 = segmentation.painted_body_mask.astype(np.uint8) * 255
    excl_mask_bgr = np.zeros_like(crop_bgr)
    excl_mask_bgr[segmentation.exclusion_mask] = (40, 40, 255)

    if payload is not None:
        masked_body_vis = payload.masked_crop_bgr
        classifier_input_vis = payload.classifier_input_bgr
    else:
        masked_body_vis = np.zeros_like(crop_bgr)
        classifier_input_vis = np.zeros((224, 224, 3), dtype=np.uint8)
        cv2.putText(
            classifier_input_vis,
            "SKIPPED: INVALID MASK",
            (18, 112),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (80, 120, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(sample_dir / "01_original_crop.png"), crop_bgr)
    cv2.imwrite(str(sample_dir / "02_raw_segmentation.png"), raw_seg_bgr)
    cv2.imwrite(str(sample_dir / "03_painted_body_mask.png"), body_mask_u8)
    cv2.imwrite(str(sample_dir / "04_exclusion_mask.png"), excl_mask_bgr)
    cv2.imwrite(str(sample_dir / "05_masked_body_image.png"), masked_body_vis)
    cv2.imwrite(str(sample_dir / "06_exact_classifier_input.png"), classifier_input_vis)

    metadata: dict[str, Any] = {
        "sample_name": sample_name,
        "frame_index": int(frame_index),
        "track_id": prediction.track_id,
        "vehicle_class": vehicle_class,
        "detection_confidence": round(float(detection_confidence), 4),
        "bbox_xyxy": [round(float(v), 2) for v in bbox_xyxy],
        "crop_shape_hw": list(segmentation.crop_shape),
        "segmentation_quality": asdict(segmentation.quality),
        "detected_parts": [
            {
                "class_name": p.class_name,
                "role": p.role,
                "confidence": round(float(p.confidence), 4),
                "pixels": int(np.count_nonzero(p.mask)),
            }
            for p in segmentation.parts
        ],
        "classifier_called": bool(classifier_called),
        "frame_color": prediction.frame_color,
        "frame_confidence": round(float(prediction.frame_confidence), 4),
        "aggregated_color": prediction.aggregated_color,
        "aggregated_confidence": round(float(prediction.aggregated_confidence), 4),
        "valid_sample_count": int(prediction.valid_sample_count),
        "total_observations": int(prediction.total_observations),
        "top_probabilities": {
            k: round(float(v), 4)
            for k, v in sorted(prediction.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:5]
        },
    }
    metadata_path = sample_dir / "07_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    tile = (240, 220)
    row1 = np.hstack(
        [
            _fit_tile(crop_bgr, tile, "1. Original Vehicle Crop"),
            _fit_tile(raw_seg_bgr, tile, "2. Raw Part Segmentation"),
            _fit_tile(body_mask_u8, tile, "3. Painted-Body Mask"),
        ]
    )
    row2 = np.hstack(
        [
            _fit_tile(excl_mask_bgr, tile, "4. Exclusion Mask (Glass/Light/Wheel)"),
            _fit_tile(masked_body_vis, tile, "5. Masked Painted Body"),
            _fit_tile(classifier_input_vis, tile, "6. Exact Classifier Input"),
        ]
    )
    footer = np.full((64, row1.shape[1], 3), 18, dtype=np.uint8)
    line1 = (
        f"Frame #{frame_index} | Track ID #{prediction.track_id} | {vehicle_class} | "
        f"MaskValid={segmentation.quality.is_valid} ({segmentation.quality.reason}, "
        f"{segmentation.quality.body_pixel_count} px / {segmentation.quality.body_area_ratio * 100:.1f}%)"
    )
    line2 = (
        f"ClassifierCalled={classifier_called} | FrameColor={prediction.frame_color} "
        f"({prediction.frame_confidence * 100:.1f}%) | AggregatedColor={prediction.aggregated_color} "
        f"({prediction.aggregated_confidence * 100:.1f}%)"
    )
    cv2.putText(footer, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(footer, line2, (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 255, 160), 1, cv2.LINE_AA)

    panel = np.vstack([row1, row2, footer])
    cv2.imwrite(str(sample_dir / "00_summary_panel.png"), panel)
    return sample_dir
