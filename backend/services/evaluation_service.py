"""Ground-truth evaluation engine for Detection, SORT Tracking, Color, and Crossings."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

UNAVAILABLE_ACCURACY_REASON = "Accuracy not evaluated — ground-truth annotations unavailable."

ANNOTATION_SCHEMA_SPEC: dict[str, Any] = {
    "schema_version": "1.0",
    "description": (
        "JSON ground-truth specification for evaluating detection, SORT tracking, masked body color, "
        "and directed virtual line crossings against a registered finite test video."
    ),
    "matching_rules": {
        "detection": "Class-aware descending-confidence IoU matching (default IoU >= 0.50); AP via all-point PR interpolation; mAP@0.5:0.95 averaged across IoU 0.50..0.95 step 0.05 over run predictions.",
        "tracking": "CLEAR MOT frame-level Hungarian bipartite matching (IoU >= 0.50) for MOTA, IDSW, Frag, plus global optimal track-pair overlap matching for IDF1.",
        "color": "Evaluated on GT boxes carrying non-empty `color` matched to predicted objects (IoU >= 0.50); preserves `'Unknown'` in prediction columns and reports Unknown prediction rate.",
        "crossing": "Minimum frame-distance bipartite matching (`|pred_frame - gt_frame| <= crossing_frame_tolerance`, optional `line_id`/`class_name` consistency) for Precision, Recall, F1, and Direction Accuracy.",
    },
    "example": {
        "name": "Sample Highway Validation Set",
        "schema_version": "1.0",
        "frames": [
            {
                "frame_index": 0,
                "objects": [
                    {
                        "track_id": 1,
                        "class_name": "Car",
                        "bbox": [120.0, 140.0, 260.0, 230.0],
                        "color": "White",
                    }
                ],
            }
        ],
        "crossings": [
            {
                "track_id": 1,
                "class_name": "Car",
                "direction": "A_TO_B",
                "frame_index": 48,
                "line_id": "line-1",
            }
        ],
    },
}


def compute_iou_xyxy(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _compute_average_precision(recalls: list[float], precisions: list[float]) -> float:
    """Compute exact interpolated area under Precision-Recall curve (VOC/COCO continuous)."""
    if not recalls or not precisions:
        return 0.0
    mrec = np.concatenate(([0.0], np.asarray(recalls, dtype=np.float64), [1.0]))
    mpre = np.concatenate(([0.0], np.asarray(precisions, dtype=np.float64), [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))


def _match_frame_boxes_greedy(
    gt_objs: list[dict[str, Any]],
    pred_objs: list[dict[str, Any]],
    iou_threshold: float,
    *,
    class_aware: bool = True,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Match predictions sorted by descending confidence against GT boxes."""
    pred_order = sorted(
        range(len(pred_objs)),
        key=lambda i: float(pred_objs[i].get("confidence") or 0.0),
        reverse=True,
    )
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches: list[tuple[int, int, float]] = []

    for p_idx in pred_order:
        p = pred_objs[p_idx]
        p_cls = str(p.get("class_name") or "").strip().lower()
        p_box = p["bbox"]
        best_gt_idx = -1
        best_iou = float(iou_threshold) - 1e-12
        for g_idx, g in enumerate(gt_objs):
            if g_idx in matched_gt:
                continue
            if class_aware and str(g.get("class_name") or "").strip().lower() != p_cls:
                continue
            iou = compute_iou_xyxy(p_box, g["bbox"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx
        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            matched_pred.add(p_idx)
            matches.append((best_gt_idx, p_idx, best_iou))

    unmatched_gt = [i for i in range(len(gt_objs)) if i not in matched_gt]
    unmatched_pred = [i for i in range(len(pred_objs)) if i not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


def _evaluate_detections(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    pred_by_frame: dict[int, list[dict[str, Any]]],
    iou_threshold: float,
) -> dict[str, Any] | None:
    evaluated_frames = sorted(gt_by_frame.keys())
    total_gt_all = sum(len(gt_by_frame[f]) for f in evaluated_frames)
    if total_gt_all == 0:
        return None

    classes_present = sorted(
        {
            str(obj.get("class_name") or "").strip()
            for f in evaluated_frames
            for obj in gt_by_frame[f]
            if str(obj.get("class_name") or "").strip()
        }
    )

    def _ap_for_class_at_iou(cls_name: str, thresh: float) -> tuple[float, int, int, int]:
        cls_key = cls_name.lower()
        gt_cls_frames = {
            f: [obj for obj in gt_by_frame[f] if str(obj.get("class_name") or "").strip().lower() == cls_key]
            for f in evaluated_frames
        }
        gt_total = sum(len(v) for v in gt_cls_frames.values())
        if gt_total == 0:
            return 0.0, 0, 0, 0

        records: list[tuple[float, int, int]] = []
        for f in evaluated_frames:
            for p_idx, p in enumerate(pred_by_frame.get(f, [])):
                if str(p.get("class_name") or "").strip().lower() == cls_key:
                    records.append((float(p.get("confidence") or 0.0), f, p_idx))
        records.sort(key=lambda item: item[0], reverse=True)

        used_gt: dict[int, set[int]] = defaultdict(set)
        tp_flags: list[int] = []
        fp_flags: list[int] = []
        for _, f, p_idx in records:
            p = pred_by_frame[f][p_idx]
            best_g = -1
            best_iou = thresh - 1e-12
            for g_idx, g in enumerate(gt_cls_frames[f]):
                if g_idx in used_gt[f]:
                    continue
                iou = compute_iou_xyxy(p["bbox"], g["bbox"])
                if iou >= thresh and iou > best_iou:
                    best_iou = iou
                    best_g = g_idx
            if best_g >= 0:
                used_gt[f].add(best_g)
                tp_flags.append(1)
                fp_flags.append(0)
            else:
                tp_flags.append(0)
                fp_flags.append(1)

        tp_cum = np.cumsum(tp_flags)
        fp_cum = np.cumsum(fp_flags)
        recalls = (tp_cum / gt_total).tolist()
        precisions = (tp_cum / np.maximum(1, tp_cum + fp_cum)).tolist()
        ap = _compute_average_precision(recalls, precisions)
        tp = int(sum(tp_flags))
        fp = int(sum(fp_flags))
        fn = max(0, gt_total - tp)
        return ap, tp, fp, fn

    per_class: dict[str, dict[str, Any]] = {}
    tp_total = fp_total = fn_total = 0
    ap50_values: list[float] = []
    map_50_95_values: list[float] = []
    coco_thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]

    for cls_name in classes_present:
        ap_at_thresh, tp_c, fp_c, fn_c = _ap_for_class_at_iou(cls_name, iou_threshold)
        ap_50, _, _, _ = _ap_for_class_at_iou(cls_name, 0.50)
        ap50_values.append(ap_50)
        cls_coco = [_ap_for_class_at_iou(cls_name, t)[0] for t in coco_thresholds]
        map_50_95_values.extend(cls_coco)

        prec_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
        rec_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
        f1_c = (2.0 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
        per_class[cls_name] = {
            "support": tp_c + fn_c,
            "tp": tp_c,
            "fp": fp_c,
            "fn": fn_c,
            "precision": round(prec_c, 4),
            "recall": round(rec_c, 4),
            "f1": round(f1_c, 4),
            "ap_50": round(ap_50, 4),
            "ap_at_iou": round(ap_at_thresh, 4),
        }
        tp_total += tp_c
        fp_total += fp_c
        fn_total += fn_c

    # Include false positives for predicted classes absent from GT in overall FP count
    gt_cls_lower = {c.lower() for c in classes_present}
    for f in evaluated_frames:
        for p in pred_by_frame.get(f, []):
            if str(p.get("class_name") or "").strip().lower() not in gt_cls_lower:
                fp_total += 1

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "evaluated_frames": len(evaluated_frames),
        "ground_truth_objects": total_gt_all,
        "iou_threshold": float(iou_threshold),
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "map_50": round(float(np.mean(ap50_values)) if ap50_values else 0.0, 4),
        "map_50_95": round(float(np.mean(map_50_95_values)) if map_50_95_values else 0.0, 4),
        "per_class": per_class,
        "note": "Computed over pipeline detections above the run confidence threshold on annotated frames.",
    }


def _evaluate_tracking(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    pred_tracks_by_frame: dict[int, list[dict[str, Any]]],
    iou_threshold: float,
) -> dict[str, Any] | None:
    evaluated_frames = sorted(gt_by_frame.keys())
    total_gt = 0
    for f in evaluated_frames:
        for obj in gt_by_frame[f]:
            if obj.get("track_id") is not None:
                total_gt += 1
    if total_gt == 0:
        return None

    last_matched_pred: dict[int, int] = {}
    ever_matched_gt: set[int] = set()
    currently_tracked_gt: set[int] = set()
    tp_total = fp_total = fn_total = id_switches = fragmentations = 0
    overlap_counts: dict[tuple[int, int], int] = defaultdict(int)
    gt_track_lengths: Counter[int] = Counter()
    pred_track_lengths: Counter[int] = Counter()

    for f in evaluated_frames:
        gts = [obj for obj in gt_by_frame[f] if obj.get("track_id") is not None]
        preds = [
            p
            for p in pred_tracks_by_frame.get(f, [])
            if p.get("track_id") is not None and p.get("is_confirmed", True)
        ]
        for g in gts:
            gt_track_lengths[int(g["track_id"])] += 1
        for p in preds:
            pred_track_lengths[int(p["track_id"])] += 1

        matched_gt_ids: set[int] = set()
        if gts and preds:
            cost = np.full((len(gts), len(preds)), 1e6, dtype=np.float64)
            ious = np.zeros((len(gts), len(preds)), dtype=np.float64)
            for gi, g in enumerate(gts):
                for pi, p in enumerate(preds):
                    iou = compute_iou_xyxy(g["bbox"], p["bbox"])
                    ious[gi, pi] = iou
                    if iou >= iou_threshold:
                        cost[gi, pi] = 1.0 - iou
            row_ind, col_ind = linear_sum_assignment(cost)
            for gi, pi in zip(row_ind, col_ind):
                if cost[gi, pi] >= 1e5:
                    continue
                g_tid = int(gts[gi]["track_id"])
                p_tid = int(preds[pi]["track_id"])
                matched_gt_ids.add(g_tid)
                tp_total += 1
                overlap_counts[(g_tid, p_tid)] += 1

                if g_tid in last_matched_pred and last_matched_pred[g_tid] != p_tid:
                    id_switches += 1
                if g_tid in ever_matched_gt and g_tid not in currently_tracked_gt:
                    fragmentations += 1
                last_matched_pred[g_tid] = p_tid
                ever_matched_gt.add(g_tid)
                currently_tracked_gt.add(g_tid)

        for g in gts:
            g_tid = int(g["track_id"])
            if g_tid not in matched_gt_ids:
                fn_total += 1
                currently_tracked_gt.discard(g_tid)

        fp_total += max(0, len(preds) - len(matched_gt_ids))

    mota = 1.0 - ((fn_total + fp_total + id_switches) / total_gt)

    # Global optimal 1-to-1 matching for IDF1
    gt_ids = sorted(gt_track_lengths.keys())
    pred_ids = sorted(pred_track_lengths.keys())
    idtp = 0
    if gt_ids and pred_ids:
        score_mat = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for gi, g_tid in enumerate(gt_ids):
            for pi, p_tid in enumerate(pred_ids):
                score_mat[gi, pi] = float(overlap_counts.get((g_tid, p_tid), 0))
        r_ind, c_ind = linear_sum_assignment(-score_mat)
        idtp = int(sum(score_mat[gi, pi] for gi, pi in zip(r_ind, c_ind)))

    total_pred_frames = sum(pred_track_lengths.values())
    idfp = max(0, total_pred_frames - idtp)
    idfn = max(0, total_gt - idtp)
    idf1 = (2.0 * idtp / (2.0 * idtp + idfp + idfn)) if (2 * idtp + idfp + idfn) > 0 else 0.0

    return {
        "evaluated_frames": len(evaluated_frames),
        "ground_truth_track_boxes": total_gt,
        "gt_unique_tracks": len(gt_ids),
        "pred_unique_tracks": len(pred_ids),
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
        "id_switches": id_switches,
        "track_fragmentation": fragmentations,
    }


def _evaluate_colors(
    gt_by_frame: dict[int, list[dict[str, Any]]],
    pred_tracks_by_frame: dict[int, list[dict[str, Any]]],
    iou_threshold: float,
) -> dict[str, Any] | None:
    gts_eval: list[str] = []
    preds_eval: list[str] = []

    for f, gts in sorted(gt_by_frame.items()):
        colored_gts = [g for g in gts if g.get("color")]
        if not colored_gts:
            continue
        preds = pred_tracks_by_frame.get(f, [])
        matches, _, _ = _match_frame_boxes_greedy(colored_gts, preds, iou_threshold, class_aware=False)
        for gi, pi, _ in matches:
            gt_color = str(colored_gts[gi]["color"]).strip().title()
            pred_color = str(preds[pi].get("color") or "Unknown").strip().title()
            gts_eval.append(gt_color)
            preds_eval.append(pred_color)

    if not gts_eval:
        return None

    total = len(gts_eval)
    correct = sum(int(g == p) for g, p in zip(gts_eval, preds_eval))
    unknown_preds = sum(int(p == "Unknown") for p in preds_eval)
    gt_labels = sorted(set(gts_eval))
    pred_labels = sorted(set(gts_eval) | set(preds_eval))

    per_class: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    for lbl in gt_labels:
        tp = sum(int(g == lbl and p == lbl) for g, p in zip(gts_eval, preds_eval))
        fp = sum(int(g != lbl and p == lbl) for g, p in zip(gts_eval, preds_eval))
        fn = sum(int(g == lbl and p != lbl) for g, p in zip(gts_eval, preds_eval))
        support = sum(int(g == lbl) for g in gts_eval)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1s.append(f1)
        per_class[lbl] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    g_index = {lbl: idx for idx, lbl in enumerate(gt_labels)}
    p_index = {lbl: idx for idx, lbl in enumerate(pred_labels)}
    matrix = [[0 for _ in pred_labels] for _ in gt_labels]
    for g, p in zip(gts_eval, preds_eval):
        matrix[g_index[g]][p_index[p]] += 1

    return {
        "matched_samples": total,
        "accuracy": round(correct / total, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "unknown_prediction_count": unknown_preds,
        "unknown_prediction_rate": round(unknown_preds / total, 4),
        "per_class": per_class,
        "confusion_matrix": {
            "gt_labels": gt_labels,
            "pred_labels": pred_labels,
            "matrix": matrix,
        },
    }


def _evaluate_crossings(
    gt_crossings: list[dict[str, Any]],
    pred_crossings: list[dict[str, Any]],
    frame_tolerance: int,
) -> dict[str, Any] | None:
    if not gt_crossings:
        return None

    big_cost = 1e6
    cost = np.full((len(gt_crossings), max(1, len(pred_crossings))), big_cost, dtype=np.float64)
    if pred_crossings:
        for gi, g in enumerate(gt_crossings):
            gf = int(g["frame_index"])
            g_line = g.get("line_id")
            g_cls = str(g.get("class_name") or "").strip().lower()
            for pi, p in enumerate(pred_crossings):
                pf = p.get("frame_index")
                if pf is None:
                    continue
                diff = abs(int(pf) - gf)
                if diff > frame_tolerance:
                    continue
                if g_line and str(p.get("line_id") or "") != str(g_line):
                    continue
                if g_cls and str(p.get("vehicle_class") or "").strip().lower() != g_cls:
                    continue
                dir_penalty = 0.0 if p.get("direction") == g.get("direction") else 0.25
                cost[gi, pi] = float(diff) + dir_penalty

    matched_pairs: list[dict[str, Any]] = []
    used_preds: set[int] = set()
    dir_matches = 0
    frame_errors: list[int] = []

    if pred_crossings:
        r_ind, c_ind = linear_sum_assignment(cost)
        for gi, pi in zip(r_ind, c_ind):
            if cost[gi, pi] >= big_cost * 0.5:
                continue
            used_preds.add(pi)
            g = gt_crossings[gi]
            p = pred_crossings[pi]
            same_dir = str(p.get("direction")) == str(g.get("direction"))
            if same_dir:
                dir_matches += 1
            f_err = abs(int(p.get("frame_index") or 0) - int(g["frame_index"]))
            frame_errors.append(f_err)
            matched_pairs.append(
                {
                    "gt_frame_index": int(g["frame_index"]),
                    "pred_frame_index": int(p.get("frame_index") or 0),
                    "frame_error": f_err,
                    "gt_direction": g["direction"],
                    "pred_direction": p["direction"],
                    "direction_correct": same_dir,
                    "pred_track_id": p.get("track_id"),
                }
            )

    tp = len(matched_pairs)
    fp = max(0, len(pred_crossings) - tp)
    fn = max(0, len(gt_crossings) - tp)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    dir_acc = (dir_matches / tp) if tp > 0 else 0.0

    return {
        "frame_tolerance": int(frame_tolerance),
        "ground_truth_crossings": len(gt_crossings),
        "predicted_crossings": len(pred_crossings),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "direction_correct_count": dir_matches,
        "direction_accuracy": round(dir_acc, 4),
        "mean_frame_error": round(float(np.mean(frame_errors)), 2) if frame_errors else None,
        "matched_pairs": matched_pairs,
        "matching_rule": (
            f"Minimum frame-distance bipartite matching within +/-{frame_tolerance} frames "
            "(matching optional line_id and vehicle class when specified in ground truth)."
        ),
    }


def evaluate_run_against_ground_truth(
    *,
    run_id: int,
    annotation_record: dict[str, Any] | None,
    overlay_payload: dict[str, Any] | None,
    crossing_events: list[dict[str, Any]],
    iou_threshold: float = 0.50,
    crossing_frame_tolerance: int = 10,
) -> dict[str, Any]:
    """Compute genuine model accuracy metrics strictly against annotated ground truth."""
    if annotation_record is None:
        return {
            "evaluated": False,
            "status": "unavailable",
            "reason": UNAVAILABLE_ACCURACY_REASON,
            "run_id": int(run_id),
            "annotation": None,
            "detection": None,
            "tracking": None,
            "color": None,
            "crossing": None,
        }

    annotations = annotation_record.get("annotations") or {}
    gt_frames = annotations.get("frames") or []
    gt_crossings = annotations.get("crossings") or []
    gt_by_frame = {int(fr["frame_index"]): list(fr.get("objects") or []) for fr in gt_frames}

    pred_det_by_frame: dict[int, list[dict[str, Any]]] = {}
    pred_trk_by_frame: dict[int, list[dict[str, Any]]] = {}
    if overlay_payload is not None:
        for fr in overlay_payload.get("frames") or []:
            f_idx = int(fr["frame_index"])
            pred_det_by_frame[f_idx] = list(fr.get("detections") or [])
            pred_trk_by_frame[f_idx] = list(fr.get("tracks") or [])

    det_metrics = (
        _evaluate_detections(gt_by_frame, pred_det_by_frame, iou_threshold)
        if gt_by_frame
        else None
    )
    # Tracking & color compare against active predicted tracks if present, otherwise detections
    trk_source = pred_trk_by_frame if any(pred_trk_by_frame.values()) else pred_det_by_frame
    trk_metrics = (
        _evaluate_tracking(gt_by_frame, trk_source, iou_threshold)
        if gt_by_frame
        else None
    )
    color_metrics = (
        _evaluate_colors(gt_by_frame, trk_source, iou_threshold)
        if gt_by_frame
        else None
    )
    crossing_metrics = (
        _evaluate_crossings(gt_crossings, crossing_events, crossing_frame_tolerance)
        if gt_crossings
        else None
    )

    if det_metrics is None and trk_metrics is None and color_metrics is None and crossing_metrics is None:
        return {
            "evaluated": False,
            "status": "unavailable",
            "reason": "Registered ground-truth annotation contained no comparable frame or crossing labels.",
            "run_id": int(run_id),
            "annotation": {
                "id": annotation_record["id"],
                "name": annotation_record["name"],
                "schema_version": annotation_record["schema_version"],
            },
            "detection": None,
            "tracking": None,
            "color": None,
            "crossing": None,
        }

    return {
        "evaluated": True,
        "status": "evaluated",
        "reason": None,
        "run_id": int(run_id),
        "iou_threshold": float(iou_threshold),
        "crossing_frame_tolerance": int(crossing_frame_tolerance),
        "annotation": {
            "id": annotation_record["id"],
            "annotation_uuid": annotation_record["annotation_uuid"],
            "name": annotation_record["name"],
            "schema_version": annotation_record["schema_version"],
            "annotated_frames": annotation_record["annotated_frames"],
            "annotated_objects": annotation_record["annotated_objects"],
            "annotated_crossings": annotation_record["annotated_crossings"],
        },
        "detection": det_metrics,
        "tracking": trk_metrics,
        "color": color_metrics,
        "crossing": crossing_metrics,
    }
