"""Train and export a segmented painted-body vehicle color classifier to OpenVINO IR.

Reads pre-segmented painted-body crops (where excluded parts such as glass,
lights, wheels, and background are zeroed to black) from a stratified
train/val/test split, trains an ImageNet-pretrained MobileNetV3-Large strictly on
those masked body cutouts (two-stage: head warmup + full fine-tuning), evaluates
on the held-out test split, and exports the resulting model to FP32 OpenVINO IR.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
os.environ.setdefault("TORCH_HOME", "D:/vehicle-analytics-cache/torch")

import cv2
import numpy as np
import openvino as ov
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CV_DIR = PROJECT_ROOT / "computer-vision"
if str(CV_DIR) not in sys.path:
    sys.path.insert(0, str(CV_DIR))

from classification.color_preprocessing import (  # noqa: E402
    IMAGENET_MEAN_RGB,
    IMAGENET_STD_RGB,
    letterbox_masked_image,
)

SEED = 42


def build_or_load_splits(cache_dir: Path, seed: int = SEED) -> dict:
    """Create or load deterministic stratified train/val/test splits (70/15/15)."""
    classes = sorted(
        d.name for d in cache_dir.iterdir() if d.is_dir()
    )
    splits_path = cache_dir / "splits.json"
    if splits_path.is_file():
        return json.loads(splits_path.read_text(encoding="utf-8"))

    splits: dict = {"classes": classes, "seed": seed, "train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for cls_name in classes:
        files = sorted(glob.glob(str(cache_dir / cls_name / "*.png")))
        rng.shuffle(files)
        total = len(files)
        n_train = max(1, int(round(0.70 * total)))
        n_val = max(1, int(round(0.15 * total)))
        if n_train + n_val >= total:
            n_train = max(1, total - 2)
            n_val = 1
        for path in files[:n_train]:
            splits["train"].append([path, cls_name])
        for path in files[n_train : n_train + n_val]:
            splits["val"].append([path, cls_name])
        for path in files[n_train + n_val :]:
            splits["test"].append([path, cls_name])

    splits_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


class MaskedBodyColorDataset(Dataset):
    """RAM-cached dataset of strictly masked painted-body vehicle crops."""

    def __init__(
        self,
        items: list[list[str]],
        cls_to_idx: dict[str, int],
        input_size: tuple[int, int] = (160, 160),
        is_train: bool = False,
    ) -> None:
        self.samples: list[tuple[np.ndarray, int]] = []
        for img_path, cls_name in items:
            bgr = cv2.imread(img_path)
            if bgr is None:
                raise RuntimeError(f"Failed to read masked crop: {img_path}")
            self.samples.append((bgr, cls_to_idx[cls_name]))
        self.input_size = input_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        bgr, label_idx = self.samples[index]
        mask = np.any(bgr > 0, axis=2)

        if self.is_train:
            if random.random() < 0.5:
                bgr = cv2.flip(bgr, 1)
                mask = np.fliplr(mask)
            if random.random() < 0.7:
                alpha = random.uniform(0.80, 1.22)
                beta = random.uniform(-12.0, 12.0)
                adjusted = np.clip(bgr.astype(np.float32) * alpha + beta, 0, 255).astype(
                    np.uint8
                )
                bgr = np.where(mask[..., None], adjusted, np.uint8(0))
            if random.random() < 0.35:
                h, w = bgr.shape[:2]
                if h >= 48 and w >= 48:
                    ch = random.randint(int(h * 0.45), h)
                    cw = random.randint(int(w * 0.45), w)
                    y0 = random.randint(0, h - ch)
                    x0 = random.randint(0, w - cw)
                    sub = bgr[y0 : y0 + ch, x0 : x0 + cw]
                    if np.count_nonzero(np.any(sub > 0, axis=2)) >= 120:
                        bgr = sub

        canvas = letterbox_masked_image(bgr, target_size=self.input_size)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        norm = (rgb - IMAGENET_MEAN_RGB) / IMAGENET_STD_RGB
        tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1)).copy())
        return tensor, label_idx


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    classes: list[str],
) -> tuple[float, float, dict[str, dict[str, float]]]:
    """Return (accuracy, macro_f1, per_class_metrics)."""
    model.eval()
    preds: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            preds.extend(logits.argmax(dim=1).tolist())
            targets.extend(y.tolist())

    pred_arr = np.asarray(preds, dtype=np.int64)
    gt_arr = np.asarray(targets, dtype=np.int64)
    acc = float((pred_arr == gt_arr).mean()) if gt_arr.size else 0.0

    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for cid, cname in enumerate(classes):
        tp = int(np.sum((pred_arr == cid) & (gt_arr == cid)))
        fp = int(np.sum((pred_arr == cid) & (gt_arr != cid)))
        fn = int(np.sum((pred_arr != cid) & (gt_arr == cid)))
        support = int(np.sum(gt_arr == cid))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
        f1_scores.append(f1)
        per_class[cname] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    return acc, float(np.mean(f1_scores)) if f1_scores else 0.0, per_class


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train masked painted-body color classifier.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("D:/vehicle-analytics-cache/datasets/segmented_color_cache"),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("D:/vehicle-analytics-cache/weights/phase5/masked_color_cls"),
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "classification" / "openvino",
    )
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=160)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.export_dir.mkdir(parents=True, exist_ok=True)

    splits = build_or_load_splits(args.cache_dir, seed=SEED)
    classes: list[str] = splits["classes"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    print("Classes:", cls_to_idx, flush=True)
    print(
        "Split sizes:",
        {k: len(splits[k]) for k in ("train", "val", "test")},
        flush=True,
    )

    input_size = (args.imgsz, args.imgsz)
    tr_ds = MaskedBodyColorDataset(splits["train"], cls_to_idx, input_size=input_size, is_train=True)
    va_ds = MaskedBodyColorDataset(splits["val"], cls_to_idx, input_size=input_size, is_train=False)
    te_ds = MaskedBodyColorDataset(splits["test"], cls_to_idx, input_size=input_size, is_train=False)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    counts = np.zeros(len(classes), dtype=np.float32)
    for _, cls_name in splits["train"]:
        counts[cls_to_idx[cls_name]] += 1.0
    weights = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    weights /= float(weights.mean())

    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32), label_smoothing=0.05
    )

    best_score = -1.0
    best_ckpt_path = args.work_dir / "best_masked_mobilenet_v3_large.pt"

    def run_phase(phase_name: str, num_epochs: int, lr: float, freeze_features: bool) -> None:
        nonlocal best_score
        for p in model.features.parameters():
            p.requires_grad = not freeze_features
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, num_epochs))

        for ep in range(1, num_epochs + 1):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            for x, y in tr_loader:
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item()) * len(y)
            scheduler.step()

            val_acc, val_f1, _ = evaluate_model(model, va_loader, classes)
            score = 0.5 * val_acc + 0.5 * val_f1
            if score > best_score:
                best_score = score
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "classes": classes,
                        "epoch": f"{phase_name}-{ep}",
                        "val_acc": val_acc,
                        "val_f1": val_f1,
                    },
                    best_ckpt_path,
                )
            print(
                f"[{phase_name}] Epoch {ep:02d}/{num_epochs:02d} ({time.time() - t0:.1f}s) "
                f"loss={running_loss / len(tr_ds):.4f} val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}",
                flush=True,
            )

    if args.warmup_epochs > 0:
        run_phase("stage1_head", args.warmup_epochs, lr=1e-3, freeze_features=True)
    run_phase("stage2_full", args.epochs, lr=3e-4, freeze_features=False)

    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    te_acc, te_f1, te_per_class = evaluate_model(model, te_loader, classes)
    print(
        f"BEST epoch={ckpt['epoch']} val_acc={ckpt['val_acc']:.4f} val_f1={ckpt['val_f1']:.4f} | "
        f"TEST acc={te_acc:.4f} test_macro_f1={te_f1:.4f}",
        flush=True,
    )
    for cname, stats in te_per_class.items():
        print(f"  {cname:8s}: {stats}", flush=True)

    dummy = torch.randn(1, 3, args.imgsz, args.imgsz)
    ov_model = ov.convert_model(
        model, example_input=dummy, input=[ov.PartialShape([1, 3, args.imgsz, args.imgsz])]
    )
    xml_path = args.work_dir / "vehicle_color_classifier.xml"
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)

    meta_lines = [
        "description: MobileNetV3-Large trained strictly on segmented painted-body vehicle cutouts",
        "task: classify",
        "architecture: mobilenet_v3_large",
        "dataset: WandererGuy/vehicle-color-classification-dataset (carparts-seg filtered)",
        "imgsz:",
        f"- {args.imgsz}",
        f"- {args.imgsz}",
        "names:",
    ]
    for idx, cname in enumerate(classes):
        meta_lines.append(f"  {idx}: {cname}")
    meta_path = args.work_dir / "metadata.yaml"
    meta_path.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    # Verify PyTorch vs OpenVINO parity and deploy artifacts to models/classification/openvino/
    core = ov.Core()
    compiled = core.compile_model(str(xml_path), "CPU")
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    ov_out = compiled([dummy.numpy()])[compiled.output(0)]
    max_diff = float(np.max(np.abs(pt_out - ov_out)))
    print(f"OpenVINO FP32 parity max abs diff: {max_diff:.2e}", flush=True)

    for fname in (
        "vehicle_color_classifier.xml",
        "vehicle_color_classifier.bin",
        "metadata.yaml",
    ):
        shutil.copy2(args.work_dir / fname, args.export_dir / fname)

    report = {
        "best_epoch": ckpt["epoch"],
        "input_size": [args.imgsz, args.imgsz],
        "architecture": "mobilenet_v3_large",
        "val_accuracy": round(float(ckpt["val_acc"]), 4),
        "val_macro_f1": round(float(ckpt["val_f1"]), 4),
        "test_accuracy": round(te_acc, 4),
        "test_macro_f1": round(te_f1, 4),
        "test_per_class": te_per_class,
        "ov_parity_max_diff": max_diff,
        "export_dir": str(args.export_dir),
    }
    (args.work_dir / "training_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"Deployed OpenVINO color classifier to: {args.export_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
