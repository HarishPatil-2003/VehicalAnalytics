"""Reproducible Phase 5 segmentation and masked color classification evaluation.

Evaluates:
1. OpenVINOBodyPartSegmenter against real YOLO segmentation GT (`carparts-seg` val & test).
2. OpenVINOVehicleColorClassifier strictly on masked painted-body inputs across:
   - Held-out unseen `test` split of segmented WandererGuy dataset (`splits.json`).
   - External zero-shot MIT `shrenik-jain/vehicle-color-recognition` dataset.
3. Excluded-pixel invariance check across real vehicle samples.
4. End-to-end `videos/traffic.mp4` pipeline outputting annotated video + debug samples.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CV_DIR = PROJECT_ROOT / "computer-vision"
INGESTION_DIR = PROJECT_ROOT / "video-ingestion"
for p in (str(CV_DIR), str(INGESTION_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from classification.body_segmenter import (  # noqa: E402
    EXCLUDED_PART_CLASS_NAMES,
    PAINTED_BODY_CLASS_NAMES,
    OpenVINOBodyPartSegmenter,
)
from classification.color_classifier import OpenVINOVehicleColorClassifier  # noqa: E402
from classification.color_preprocessing import build_masked_body_payload  # noqa: E402
from config import load_detection_config  # noqa: E402
from pipeline import DetectionPipeline  # noqa: E402


def _rasterize_carparts_gt(
    label_path: Path,
    height: int,
    width: int,
    class_names: dict[int, str],
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize ground-truth YOLO polygon annotations into body and exclusion masks."""
    gt_body = np.zeros((height, width), dtype=np.uint8)
    gt_excl = np.zeros((height, width), dtype=np.uint8)
    if not label_path.is_file():
        return gt_body > 0, gt_excl > 0

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        tokens = raw_line.strip().split()
        if len(tokens) < 7:
            continue
        cid = int(tokens[0])
        cname = class_names.get(cid, "").strip().lower()
        coords = np.array([float(v) for v in tokens[1:]], dtype=np.float32).reshape(-1, 2)
        pts = np.round(np.column_stack([coords[:, 0] * width, coords[:, 1] * height])).astype(
            np.int32
        )
        if cname in PAINTED_BODY_CLASS_NAMES:
            cv2.fillPoly(gt_body, [pts], 1)
        elif cname in EXCLUDED_PART_CLASS_NAMES:
            cv2.fillPoly(gt_excl, [pts], 1)

    excl_bool = gt_excl > 0
    body_bool = (gt_body > 0) & ~excl_bool
    return body_bool, excl_bool


def evaluate_segmentation_split(
    segmenter: OpenVINOBodyPartSegmenter,
    dataset_root: Path,
    split_name: str,
) -> dict:
    """Evaluate body-part segmentation IoU, precision, recall, and F1 on carparts-seg."""
    img_dir = dataset_root / "images" / split_name
    lbl_dir = dataset_root / "labels" / split_name
    img_paths = sorted(glob.glob(str(img_dir / "*")))

    tp_b = fp_b = fn_b = inter_e = union_e = 0
    valid_masks = 0
    images_with_gt_body = 0
    infer_times: list[float] = []

    for ip_str in img_paths:
        ip = Path(ip_str)
        im = cv2.imread(str(ip))
        if im is None:
            continue
        h, w = im.shape[:2]
        gt_b, gt_e = _rasterize_carparts_gt(lbl_dir / f"{ip.stem}.txt", h, w, segmenter.class_names)
        if np.any(gt_b):
            images_with_gt_body += 1

        seg = segmenter.segment_crop(im)
        infer_times.append(seg.inference_time_ms)
        if seg.quality.is_valid:
            valid_masks += 1

        pred_b = seg.painted_body_mask
        pred_e = seg.exclusion_mask

        tp_b += int(np.count_nonzero(pred_b & gt_b))
        fp_b += int(np.count_nonzero(pred_b & ~gt_b))
        fn_b += int(np.count_nonzero(~pred_b & gt_b))
        inter_e += int(np.count_nonzero(pred_e & gt_e))
        union_e += int(np.count_nonzero(pred_e | gt_e))

    body_iou = tp_b / max(1, tp_b + fp_b + fn_b)
    body_prec = tp_b / max(1, tp_b + fp_b)
    body_rec = tp_b / max(1, tp_b + fn_b)
    body_f1 = (2.0 * body_prec * body_rec) / max(1e-9, body_prec + body_rec)
    excl_iou = inter_e / max(1, union_e)

    return {
        "split": split_name,
        "images_evaluated": len(img_paths),
        "images_with_gt_body": images_with_gt_body,
        "valid_mask_count": valid_masks,
        "valid_mask_rate": round(valid_masks / max(1, len(img_paths)), 4),
        "painted_body_iou": round(body_iou, 4),
        "painted_body_precision": round(body_prec, 4),
        "painted_body_recall": round(body_rec, 4),
        "painted_body_f1": round(body_f1, 4),
        "excluded_part_iou": round(excl_iou, 4),
        "mean_inference_ms": round(float(np.mean(infer_times)) if infer_times else 0.0, 2),
    }


def _compute_classification_metrics(
    gts: list[str],
    preds: list[str],
    label_space: list[str],
) -> dict:
    total = len(gts)
    correct = sum(int(g == p) for g, p in zip(gts, preds))
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for cls_name in label_space:
        tp = sum(int(g == cls_name and p == cls_name) for g, p in zip(gts, preds))
        fp = sum(int(g != cls_name and p == cls_name) for g, p in zip(gts, preds))
        fn = sum(int(g == cls_name and p != cls_name) for g, p in zip(gts, preds))
        support = sum(int(g == cls_name) for g in gts)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
        if support > 0:
            f1s.append(f1)
        per_class[cls_name] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    confusions = Counter((g, p) for g, p in zip(gts, preds) if g != p)
    return {
        "samples": total,
        "accuracy": round(correct / max(1, total), 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
        "top_confusions": [
            {"gt": g, "pred": p, "count": cnt} for (g, p), cnt in confusions.most_common(8)
        ],
    }


def evaluate_masked_test_split(
    classifier: OpenVINOVehicleColorClassifier,
    splits_path: Path,
) -> dict:
    """Evaluate OpenVINO color classifier strictly on unseen masked test crops."""
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    items = splits["test"]
    gts: list[str] = []
    preds_raw: list[str] = []
    preds_gated: list[str] = []
    infer_times: list[float] = []
    invariance_failures = 0

    for img_path, raw_cls in items:
        bgr = cv2.imread(img_path)
        if bgr is None:
            continue
        mask = np.any(bgr > 0, axis=2)
        if not np.any(mask):
            continue

        payload = build_masked_body_payload(bgr, mask, classifier_input_size=classifier.input_size)
        # Verify excluded-pixel invariance on the first 25 test samples
        if len(infer_times) < 25:
            mutated = bgr.copy()
            mutated[~mask] = (40, 220, 40)
            payload_mut = build_masked_body_payload(
                mutated, mask, classifier_input_size=classifier.input_size
            )
            if not np.array_equal(payload.classifier_tensor, payload_mut.classifier_tensor):
                invariance_failures += 1

        t0 = time.perf_counter()
        raw_out = classifier._run_tensor(payload.classifier_tensor, "valid")
        infer_times.append((time.perf_counter() - t0) * 1000.0)

        gt_label = raw_cls.title()
        # Top-1 unrestricted prediction vs confidence-gated prediction
        top_label = max(raw_out.probabilities.items(), key=lambda kv: kv[1])[0]
        gts.append(gt_label)
        preds_raw.append(top_label)
        preds_gated.append(raw_out.color)

    label_space = sorted(set(gts))
    unknown_count = sum(1 for p in preds_gated if p == "Unknown")
    accepted_idx = [i for i, p in enumerate(preds_gated) if p != "Unknown"]
    accepted_acc = (
        sum(int(gts[i] == preds_gated[i]) for i in accepted_idx) / max(1, len(accepted_idx))
    )

    metrics = _compute_classification_metrics(gts, preds_raw, label_space)
    metrics["confidence_gated_unknown_count"] = unknown_count
    metrics["confidence_gated_coverage"] = round(len(accepted_idx) / max(1, len(gts)), 4)
    metrics["confidence_gated_accepted_accuracy"] = round(accepted_acc, 4)
    metrics["mean_classifier_ms"] = round(float(np.mean(infer_times)) if infer_times else 0.0, 3)
    metrics["excluded_pixel_invariance_failures"] = invariance_failures
    return metrics


def evaluate_external_dataset_e2e(
    segmenter: OpenVINOBodyPartSegmenter,
    classifier: OpenVINOVehicleColorClassifier,
    dataset_root: Path,
) -> dict:
    """Evaluate full segmentation -> masking -> classification pipeline on external MIT images."""
    class_map = {
        "black": "Black",
        "blue": "Blue",
        "green": "Green",
        "orange": "Orange",
        "red": "Red",
        "violet": "Purple",
        "white": "White",
        "yellow": "Yellow",
    }
    total_imgs = 0
    invalid_seg = 0
    invalid_reasons: Counter[str] = Counter()
    gts: list[str] = []
    preds_raw: list[str] = []
    preds_gated: list[str] = []

    for folder_name, canonical_gt in sorted(class_map.items()):
        cdir = dataset_root / folder_name
        if not cdir.is_dir():
            continue
        for img_path in sorted(glob.glob(str(cdir / "*"))):
            im = cv2.imread(img_path)
            if im is None:
                continue
            total_imgs += 1
            seg = segmenter.segment_crop(im)
            if not seg.quality.is_valid:
                invalid_seg += 1
                invalid_reasons[seg.quality.reason] += 1
                continue

            payload = build_masked_body_payload(
                im, seg.painted_body_mask, classifier_input_size=classifier.input_size
            )
            res = classifier.classify_masked_body(payload, seg.painted_body_mask, seg.quality)
            top_label = max(res.probabilities.items(), key=lambda kv: kv[1])[0]
            gts.append(canonical_gt)
            preds_raw.append(top_label)
            preds_gated.append(res.color)

    label_space = sorted(set(gts))
    metrics = _compute_classification_metrics(gts, preds_raw, label_space)
    accepted_idx = [i for i, p in enumerate(preds_gated) if p != "Unknown"]
    metrics["total_images"] = total_imgs
    metrics["invalid_or_unknown_masks"] = invalid_seg
    metrics["invalid_mask_reasons"] = dict(invalid_reasons)
    metrics["confidence_gated_unknown"] = len(gts) - len(accepted_idx)
    metrics["confidence_gated_accepted_accuracy"] = round(
        sum(int(gts[i] == preds_gated[i]) for i in accepted_idx) / max(1, len(accepted_idx)),
        4,
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible Phase 5 evaluation.")
    parser.add_argument(
        "--carparts-dir",
        type=Path,
        default=Path("D:/vehicle-analytics-cache/datasets/carparts-seg"),
    )
    parser.add_argument(
        "--splits-json",
        type=Path,
        default=Path("D:/vehicle-analytics-cache/datasets/segmented_color_cache/splits.json"),
    )
    parser.add_argument(
        "--external-vcr-dir",
        type=Path,
        default=Path(
            "D:/vehicle-analytics-cache/datasets/shrenik_jain_vcr/extracted/vehicle-color-recognition-main/training_dataset"
        ),
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "phase5_evaluation.json",
    )
    args = parser.parse_args()

    cfg = load_detection_config(device="CPU", show_display=False)
    segmenter = OpenVINOBodyPartSegmenter(
        model_xml=cfg.segmentation_model_xml,
        device=cfg.device,
        confidence_threshold=cfg.seg_confidence_threshold,
        iou_threshold=cfg.seg_iou_threshold,
        mask_threshold=cfg.seg_mask_threshold,
        min_body_pixels=cfg.seg_min_body_pixels,
        min_body_area_ratio=cfg.seg_min_body_area_ratio,
    )
    classifier = OpenVINOVehicleColorClassifier(
        model_xml=cfg.color_model_xml,
        device=cfg.device,
        min_confidence=cfg.color_confidence_threshold,
    )

    print("1/4 Evaluating segmentation on carparts-seg val & test splits...", flush=True)
    seg_val = evaluate_segmentation_split(segmenter, args.carparts_dir, "val")
    seg_test = evaluate_segmentation_split(segmenter, args.carparts_dir, "test")
    print("  val:", seg_val, flush=True)
    print("  test:", seg_test, flush=True)

    print("2/4 Evaluating masked color classifier on unseen held-out test split...", flush=True)
    color_test = evaluate_masked_test_split(classifier, args.splits_json)
    print("  test color:", {k: v for k, v in color_test.items() if k != "per_class"}, flush=True)

    print("3/4 Evaluating end-to-end pipeline on external MIT dataset...", flush=True)
    ext_eval = evaluate_external_dataset_e2e(segmenter, classifier, args.external_vcr_dir)
    print("  external MIT:", {k: v for k, v in ext_eval.items() if k != "per_class"}, flush=True)

    print("4/4 Running full local MP4 Phase 5 pipeline + saving debug artifacts...", flush=True)
    pipe = DetectionPipeline(
        cfg,
        enable_tracking=True,
        enable_color=True,
        save_debug_samples=6,
        debug_artifacts_dir=cfg.debug_artifacts_dir,
    )
    summary = pipe.run(source=cfg.default_video_input, save_output=True)

    report = {
        "segmentation_eval": {"val": seg_val, "test": seg_test},
        "masked_color_test_split": color_test,
        "external_zero_shot_e2e": ext_eval,
        "traffic_mp4_pipeline": {
            "total_frames_processed": summary.total_frames_processed,
            "frames_with_detections": summary.frames_with_detections,
            "confirmed_tracks": summary.confirmed_tracks,
            "total_crossings": summary.total_crossings,
            "a_to_b_count": summary.a_to_b_count,
            "b_to_a_count": summary.b_to_a_count,
            "avg_inference_ms": round(summary.avg_inference_ms, 2),
            "avg_tracking_ms": round(summary.avg_tracking_ms, 2),
            "avg_color_ms": round(summary.avg_color_ms, 2),
            "avg_processing_fps": round(summary.avg_processing_fps, 2),
            "valid_color_observations": summary.valid_color_observations,
            "unknown_color_observations": summary.unknown_color_observations,
            "track_colors": summary.track_colors,
            "output_video_path": summary.output_video_path,
            "output_codec": summary.output_codec,
            "debug_artifacts_dir": summary.debug_artifacts_dir,
        },
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {args.report_json}", flush=True)
    print("Traffic MP4 summary:", json.dumps(report["traffic_mp4_pipeline"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
