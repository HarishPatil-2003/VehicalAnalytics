"""Genuine vehicle body-part semantic/instance segmentation on Intel OpenVINO."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
import openvino as ov  # noqa: E402

from detection.detector import load_model_class_names  # noqa: E402
from detection.preprocessing import preprocess_frame, scale_boxes_to_original  # noqa: E402

CARPARTS_DEFAULT_NAMES: dict[int, str] = {
    0: "back_bumper",
    1: "back_door",
    2: "back_glass",
    3: "back_left_door",
    4: "back_left_light",
    5: "back_light",
    6: "back_right_door",
    7: "back_right_light",
    8: "front_bumper",
    9: "front_door",
    10: "front_glass",
    11: "front_left_door",
    12: "front_left_light",
    13: "front_light",
    14: "front_right_door",
    15: "front_right_light",
    16: "hood",
    17: "left_mirror",
    18: "object",
    19: "right_mirror",
    20: "tailgate",
    21: "trunk",
    22: "wheel",
}

PAINTED_BODY_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "back_bumper",
        "back_door",
        "back_left_door",
        "back_right_door",
        "front_bumper",
        "front_door",
        "front_left_door",
        "front_right_door",
        "hood",
        "left_mirror",
        "right_mirror",
        "tailgate",
        "trunk",
    }
)

EXCLUDED_PART_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "back_glass",
        "back_left_light",
        "back_light",
        "back_right_light",
        "front_glass",
        "front_left_light",
        "front_light",
        "front_right_light",
        "wheel",
    }
)

# Whole-vehicle class (`object`) must NEVER be treated as a painted-body part.
IGNORED_PART_CLASS_NAMES: frozenset[str] = frozenset({"object"})


class SegmentationError(RuntimeError):
    """Raised when body-part segmentation model loading or execution fails."""


@dataclass(frozen=True)
class SegmentedPart:
    """Single detected vehicle part mask decoded in crop coordinates."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    mask: np.ndarray
    role: str  # "painted_body" | "excluded" | "ignored"


@dataclass(frozen=True)
class SegmentationQuality:
    """Quantitative quality assessment determining mask usability for classification."""

    is_valid: bool
    reason: str
    body_pixel_count: int
    crop_pixel_count: int
    body_area_ratio: float
    max_body_confidence: float
    body_bbox_xyxy: tuple[int, int, int, int] | None
    connected_components: int
    largest_component_ratio: float


@dataclass(frozen=True)
class BodySegmentationResult:
    """Complete output from vehicle body-part segmentation on a vehicle crop."""

    crop_shape: tuple[int, int]
    painted_body_mask: np.ndarray
    exclusion_mask: np.ndarray
    label_map: np.ndarray
    parts: list[SegmentedPart]
    quality: SegmentationQuality
    inference_time_ms: float
    postprocess_time_ms: float
    device: str


def extract_vehicle_crop(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    pad_fraction: float = 0.0,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract a safely clamped BGR vehicle crop from a frame."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise ValueError("Input frame must be a non-empty (H, W, 3) numpy array.")

    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    pad_x = bw * max(0.0, float(pad_fraction))
    pad_y = bh * max(0.0, float(pad_fraction))

    ix1 = max(0, min(frame_w, int(np.floor(x1 - pad_x))))
    iy1 = max(0, min(frame_h, int(np.floor(y1 - pad_y))))
    ix2 = max(0, min(frame_w, int(np.ceil(x2 + pad_x))))
    iy2 = max(0, min(frame_h, int(np.ceil(y2 + pad_y))))

    if ix2 <= ix1 or iy2 <= iy1:
        return np.zeros((0, 0, 3), dtype=frame.dtype), (ix1, iy1, ix1, iy1)

    return frame[iy1:iy2, ix1:ix2].copy(), (ix1, iy1, ix2, iy2)


def evaluate_mask_quality(
    painted_body_mask: np.ndarray,
    crop_shape: tuple[int, int],
    max_body_confidence: float,
    min_body_pixels: int = 250,
    min_body_area_ratio: float = 0.04,
    min_part_confidence: float = 0.20,
    min_crop_side: int = 32,
) -> SegmentationQuality:
    """Validate whether a painted-body mask is sufficient for reliable color classification."""
    crop_h, crop_w = int(crop_shape[0]), int(crop_shape[1])
    crop_pixels = max(0, crop_h * crop_w)

    if crop_h < min_crop_side or crop_w < min_crop_side or crop_pixels == 0:
        return SegmentationQuality(
            is_valid=False,
            reason="invalid_crop_size",
            body_pixel_count=0,
            crop_pixel_count=crop_pixels,
            body_area_ratio=0.0,
            max_body_confidence=0.0,
            body_bbox_xyxy=None,
            connected_components=0,
            largest_component_ratio=0.0,
        )

    if painted_body_mask.shape != (crop_h, crop_w):
        raise ValueError(
            f"painted_body_mask shape {painted_body_mask.shape} != crop_shape {(crop_h, crop_w)}"
        )

    mask_bool = painted_body_mask.astype(bool, copy=False)
    body_pixels = int(np.count_nonzero(mask_bool))
    body_ratio = float(body_pixels) / float(crop_pixels)

    if body_pixels == 0:
        return SegmentationQuality(
            is_valid=False,
            reason="empty_body_mask",
            body_pixel_count=0,
            crop_pixel_count=crop_pixels,
            body_area_ratio=0.0,
            max_body_confidence=float(max_body_confidence),
            body_bbox_xyxy=None,
            connected_components=0,
            largest_component_ratio=0.0,
        )

    ys, xs = np.where(mask_bool)
    body_bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )
    comp_count = max(0, int(num_labels - 1))
    largest_comp = int(stats[1:, cv2.CC_STAT_AREA].max()) if comp_count > 0 else 0
    largest_ratio = float(largest_comp) / float(body_pixels)

    if max_body_confidence < min_part_confidence:
        reason = "low_segmentation_confidence"
        valid = False
    elif body_pixels < min_body_pixels:
        reason = "insufficient_body_pixels"
        valid = False
    elif body_ratio < min_body_area_ratio:
        reason = "insufficient_body_area_ratio"
        valid = False
    else:
        reason = "valid"
        valid = True

    return SegmentationQuality(
        is_valid=valid,
        reason=reason,
        body_pixel_count=body_pixels,
        crop_pixel_count=crop_pixels,
        body_area_ratio=body_ratio,
        max_body_confidence=float(max_body_confidence),
        body_bbox_xyxy=body_bbox,
        connected_components=comp_count,
        largest_component_ratio=largest_ratio,
    )


class OpenVINOBodyPartSegmenter:
    """Segments painted vehicle body parts vs non-body regions using OpenVINO IR."""

    def __init__(
        self,
        model_xml: str | Path,
        device: str = "CPU",
        confidence_threshold: float = 0.20,
        iou_threshold: float = 0.45,
        mask_threshold: float = 0.50,
        min_body_pixels: int = 250,
        min_body_area_ratio: float = 0.04,
        min_crop_side: int = 32,
    ) -> None:
        self.model_xml = Path(model_xml)
        bin_path = self.model_xml.with_suffix(".bin")
        if not self.model_xml.is_file():
            raise SegmentationError(f"Segmentation OpenVINO XML not found: {self.model_xml}")
        if not bin_path.is_file():
            raise SegmentationError(f"Segmentation OpenVINO weights (.bin) not found: {bin_path}")

        self.core = ov.Core()
        self.device = device.strip().upper() or "CPU"
        if self.device != "AUTO" and self.device not in self.core.available_devices:
            raise SegmentationError(
                f"Requested OpenVINO device '{self.device}' is unavailable. "
                f"Available: {self.core.available_devices}"
            )

        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.mask_threshold = float(mask_threshold)
        self.min_body_pixels = int(min_body_pixels)
        self.min_body_area_ratio = float(min_body_area_ratio)
        self.min_crop_side = int(min_crop_side)

        loaded_names = load_model_class_names(self.model_xml)
        self.class_names: dict[int, str] = (
            loaded_names if loaded_names else dict(CARPARTS_DEFAULT_NAMES)
        )
        self.num_classes = len(self.class_names)

        self.body_class_ids = {
            cid
            for cid, cname in self.class_names.items()
            if cname.strip().lower() in PAINTED_BODY_CLASS_NAMES
        }
        self.excluded_class_ids = {
            cid
            for cid, cname in self.class_names.items()
            if cname.strip().lower() in EXCLUDED_PART_CLASS_NAMES
        }
        if not self.body_class_ids or not self.excluded_class_ids:
            raise SegmentationError(
                "Segmentation metadata must define both painted-body and excluded part classes. "
                f"Found: {self.class_names}"
            )

        try:
            ov_model = self.core.read_model(str(self.model_xml))
            self.compiled_model = self.core.compile_model(ov_model, self.device)
        except Exception as exc:
            raise SegmentationError(
                f"Failed to compile OpenVINO segmentation model {self.model_xml}: {exc}"
            ) from exc

        if len(self.compiled_model.outputs) < 2:
            raise SegmentationError(
                "Segmentation model must expose 2 outputs (detections+coeffs, mask protos); "
                f"got {len(self.compiled_model.outputs)}."
            )

        self.input_port = self.compiled_model.input(0)
        self.det_output_port = self.compiled_model.output(0)
        self.proto_output_port = self.compiled_model.output(1)
        self.infer_request = self.compiled_model.create_infer_request()

        in_shape = list(ov_model.input(0).shape)
        if len(in_shape) == 4 and all(isinstance(d, int) and d > 0 for d in in_shape[2:]):
            self.input_size = (int(in_shape[3]), int(in_shape[2]))
        else:
            self.input_size = (640, 640)

    def _classify_role(self, class_id: int) -> str:
        if class_id in self.body_class_ids:
            return "painted_body"
        if class_id in self.excluded_class_ids:
            return "excluded"
        return "ignored"

    def segment_crop(self, crop_bgr: np.ndarray) -> BodySegmentationResult:
        """Segment a BGR vehicle crop into painted body regions vs excluded non-body regions."""
        if crop_bgr is None or not isinstance(crop_bgr, np.ndarray) or crop_bgr.ndim != 3:
            raise ValueError("Input crop must be a non-empty (H, W, 3) numpy.ndarray.")

        crop_h, crop_w = crop_bgr.shape[:2]
        if crop_h < self.min_crop_side or crop_w < self.min_crop_side:
            empty_mask = np.zeros((max(0, crop_h), max(0, crop_w)), dtype=bool)
            empty_labels = np.full((max(0, crop_h), max(0, crop_w)), -1, dtype=np.int16)
            quality = evaluate_mask_quality(
                empty_mask,
                (crop_h, crop_w),
                0.0,
                min_body_pixels=self.min_body_pixels,
                min_body_area_ratio=self.min_body_area_ratio,
                min_part_confidence=self.confidence_threshold,
                min_crop_side=self.min_crop_side,
            )
            return BodySegmentationResult(
                crop_shape=(crop_h, crop_w),
                painted_body_mask=empty_mask,
                exclusion_mask=empty_mask.copy(),
                label_map=empty_labels,
                parts=[],
                quality=quality,
                inference_time_ms=0.0,
                postprocess_time_ms=0.0,
                device=self.device,
            )

        blob, letterbox = preprocess_frame(crop_bgr, input_size=self.input_size)

        t_inf_start = time.perf_counter()
        outputs = self.infer_request.infer({self.input_port: blob})
        det_raw = outputs[self.det_output_port]
        proto_raw = outputs[self.proto_output_port]
        inference_ms = (time.perf_counter() - t_inf_start) * 1000.0

        t_post_start = time.perf_counter()
        parts, body_mask, exclusion_mask, label_map, max_body_conf = self._postprocess(
            det_raw=det_raw,
            proto_raw=proto_raw,
            letterbox=letterbox,
        )
        postprocess_ms = (time.perf_counter() - t_post_start) * 1000.0

        quality = evaluate_mask_quality(
            painted_body_mask=body_mask,
            crop_shape=(crop_h, crop_w),
            max_body_confidence=max_body_conf,
            min_body_pixels=self.min_body_pixels,
            min_body_area_ratio=self.min_body_area_ratio,
            min_part_confidence=self.confidence_threshold,
            min_crop_side=self.min_crop_side,
        )
        return BodySegmentationResult(
            crop_shape=(crop_h, crop_w),
            painted_body_mask=body_mask,
            exclusion_mask=exclusion_mask,
            label_map=label_map,
            parts=parts,
            quality=quality,
            inference_time_ms=inference_ms,
            postprocess_time_ms=postprocess_ms,
            device=self.device,
        )

    def _postprocess(
        self,
        det_raw: np.ndarray,
        proto_raw: np.ndarray,
        letterbox,
    ) -> tuple[list[SegmentedPart], np.ndarray, np.ndarray, np.ndarray, float]:
        if det_raw.ndim != 3 or proto_raw.ndim != 4:
            raise SegmentationError(
                f"Unexpected segmentation shapes: det={det_raw.shape}, proto={proto_raw.shape}"
            )

        protos = proto_raw[0]  # (mask_dim, Hp, Wp)
        mask_dim = int(protos.shape[0])
        expected_width = 4 + self.num_classes + mask_dim

        preds = det_raw[0]
        if preds.shape[1] == expected_width:
            pass
        elif preds.shape[0] == expected_width:
            preds = preds.T
        elif preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] != expected_width:
            raise SegmentationError(
                f"Expected prediction width {expected_width} (4+{self.num_classes}+{mask_dim}), "
                f"got {preds.shape}."
            )

        crop_h, crop_w = letterbox.orig_height, letterbox.orig_width
        body_mask = np.zeros((crop_h, crop_w), dtype=bool)
        exclusion_mask = np.zeros((crop_h, crop_w), dtype=bool)
        label_map = np.full((crop_h, crop_w), -1, dtype=np.int16)

        class_scores = preds[:, 4 : 4 + self.num_classes]
        cls_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(preds)), cls_ids]
        keep = confs >= self.confidence_threshold
        if not np.any(keep):
            return [], body_mask, exclusion_mask, label_map, 0.0

        boxes_k = preds[keep, :4]
        cls_k = cls_ids[keep]
        conf_k = confs[keep]
        coeff_k = preds[keep, 4 + self.num_classes :]

        nms_xywh = boxes_k.copy()
        nms_xywh[:, 0] -= nms_xywh[:, 2] / 2.0
        nms_xywh[:, 1] -= nms_xywh[:, 3] / 2.0

        kept: list[int] = []
        for cid in np.unique(cls_k):
            idx = np.where(cls_k == cid)[0]
            indices = cv2.dnn.NMSBoxes(
                nms_xywh[idx].tolist(),
                conf_k[idx].astype(float).tolist(),
                self.confidence_threshold,
                self.iou_threshold,
            )
            if len(indices) > 0:
                kept.extend(int(idx[i]) for i in np.asarray(indices).reshape(-1))

        if not kept:
            return [], body_mask, exclusion_mask, label_map, 0.0

        kept.sort(key=lambda idx: float(conf_k[idx]), reverse=True)
        sel_coeffs = coeff_k[kept]
        sel_boxes = boxes_k[kept]
        sel_classes = cls_k[kept]
        sel_confs = conf_k[kept]

        xyxy_in = np.column_stack(
            [
                sel_boxes[:, 0] - sel_boxes[:, 2] / 2.0,
                sel_boxes[:, 1] - sel_boxes[:, 3] / 2.0,
                sel_boxes[:, 0] + sel_boxes[:, 2] / 2.0,
                sel_boxes[:, 1] + sel_boxes[:, 3] / 2.0,
            ]
        )
        xyxy_orig = scale_boxes_to_original(xyxy_in, letterbox)

        proto_h, proto_w = protos.shape[1], protos.shape[2]
        masks_proto = (sel_coeffs @ protos.reshape(mask_dim, -1)).reshape(-1, proto_h, proto_w)
        in_w, in_h = self.input_size
        resized_w = max(1, int(round(crop_w * letterbox.scale)))
        resized_h = max(1, int(round(crop_h * letterbox.scale)))

        parts: list[SegmentedPart] = []
        max_body_conf = 0.0

        for k in range(len(kept)):
            cid = int(sel_classes[k])
            cname = self.class_names.get(cid, str(cid))
            conf_val = float(sel_confs[k])
            role = self._classify_role(cid)

            m_input = cv2.resize(masks_proto[k], (in_w, in_h), interpolation=cv2.INTER_LINEAR)
            y_end = min(in_h, letterbox.pad_top + resized_h)
            x_end = min(in_w, letterbox.pad_left + resized_w)
            m_unpad = m_input[letterbox.pad_top : y_end, letterbox.pad_left : x_end]
            if m_unpad.size == 0:
                continue
            m_orig = cv2.resize(m_unpad, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
            probs = 1.0 / (1.0 + np.exp(-np.clip(m_orig, -50.0, 50.0)))

            bx1, by1, bx2, by2 = (float(v) for v in xyxy_orig[k])
            ix1 = max(0, int(np.floor(bx1)))
            iy1 = max(0, int(np.floor(by1)))
            ix2 = min(crop_w, int(np.ceil(bx2)))
            iy2 = min(crop_h, int(np.ceil(by2)))
            if ix2 <= ix1 or iy2 <= iy1:
                continue

            part_mask = np.zeros((crop_h, crop_w), dtype=bool)
            part_mask[iy1:iy2, ix1:ix2] = probs[iy1:iy2, ix1:ix2] > self.mask_threshold
            if not np.any(part_mask):
                continue

            parts.append(
                SegmentedPart(
                    class_id=cid,
                    class_name=cname,
                    confidence=conf_val,
                    bbox_xyxy=(bx1, by1, bx2, by2),
                    mask=part_mask,
                    role=role,
                )
            )
            if role == "painted_body":
                body_mask |= part_mask
                max_body_conf = max(max_body_conf, conf_val)
            elif role == "excluded":
                exclusion_mask |= part_mask

        # Paint highest-priority pixel labels: excluded regions win over painted body if overlapping.
        for part in reversed(parts):
            if part.role == "painted_body":
                label_map[part.mask] = part.class_id
        for part in reversed(parts):
            if part.role == "excluded":
                label_map[part.mask] = part.class_id

        body_mask &= ~exclusion_mask
        return parts, body_mask, exclusion_mask, label_map, max_body_conf
