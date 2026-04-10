#!/usr/bin/env python3
"""Serial ablation runner for YOLO11-seg caries segmentation experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ultralytics import YOLO


EXPERIMENTS = [
    {"name": "baseline", "model": "ultralytics/cfg/models/11/ablation/yolo11-seg-baseline.yaml", "topology_lambda": 0.0},
    {"name": "freq_edge", "model": "ultralytics/cfg/models/11/ablation/yolo11-seg-freq.yaml", "topology_lambda": 0.0},
    {"name": "stable_gate", "model": "ultralytics/cfg/models/11/ablation/yolo11-seg-gate.yaml", "topology_lambda": 0.0},
    {"name": "slim_directional", "model": "ultralytics/cfg/models/11/ablation/yolo11-seg-slim.yaml", "topology_lambda": 0.0},
    {"name": "topology_loss", "model": "ultralytics/cfg/models/11/ablation/yolo11-seg-baseline.yaml", "topology_lambda": 0.15},
    {
        "name": "freq_gate_slim_topology",
        "model": "ultralytics/cfg/models/11/ablation/yolo11-seg-freq-gate-slim.yaml",
        "topology_lambda": 0.15,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO11-seg caries ablation experiments")
    parser.add_argument("--data", required=True, help="Dataset yaml path")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default="runs/caries_ablation")
    parser.add_argument("--annotation-json", default="", help="COCO annotation json for APs/APm/APl computation")
    parser.add_argument("--split", default="val")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _get_metric(results_dict: dict, keys: list[str]) -> float:
    for key in keys:
        if key in results_dict:
            return float(results_dict[key])
    return float("nan")


def _compute_coco_area_stats(annotation_json: str, pred_json: str, iou_type: str = "segm") -> tuple[float, float, float]:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        coco_gt = COCO(annotation_json)
        coco_dt = coco_gt.loadRes(pred_json)
        evaluator = COCOeval(coco_gt, coco_dt, iouType=iou_type)
        evaluator.evaluate()
        evaluator.accumulate()
        stats = evaluator.stats
        return float(stats[3]), float(stats[4]), float(stats[5])
    except Exception:
        return float("nan"), float("nan"), float("nan")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.project)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for exp in EXPERIMENTS:
        print(f"\n===== Running {exp['name']} =====")
        model = YOLO(exp["model"])
        train_results = model.train(
            data=args.data,
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=args.project,
            name=exp["name"],
            seed=args.seed,
            deterministic=True,
            topology_lambda=exp["topology_lambda"],
        )

        best_weight = Path(train_results.save_dir) / "weights" / "best.pt"
        val_model = YOLO(str(best_weight))
        val_results = val_model.val(
            data=args.data,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            split=args.split,
            save_json=True,
            project=args.project,
            name=f"{exp['name']}_val",
            topology_lambda=exp["topology_lambda"],
        )

        rd = val_results.results_dict
        precision = _get_metric(rd, ["metrics/precision(M)", "metrics/precision(B)"])
        recall = _get_metric(rd, ["metrics/recall(M)", "metrics/recall(B)"])
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else float("nan")

        ap = _get_metric(rd, ["metrics/mAP50-95(M)", "metrics/mAP50-95(B)"])
        ap50 = _get_metric(rd, ["metrics/mAP50(M)", "metrics/mAP50(B)"])
        ap75 = _get_metric(rd, ["metrics/mAP75(M)", "metrics/mAP75(B)"])

        aps, apm, apl = float("nan"), float("nan"), float("nan")
        pred_json = Path(val_results.save_dir) / "predictions.json"
        if args.annotation_json and pred_json.exists():
            aps, apm, apl = _compute_coco_area_stats(args.annotation_json, str(pred_json), iou_type="segm")

        all_rows.append(
            {
                "experiment": exp["name"],
                "model": exp["model"],
                "topology_lambda": exp["topology_lambda"],
                "AP": ap,
                "AP50": ap50,
                "AP75": ap75,
                "APs": aps,
                "APm": apm,
                "APl": apl,
                "F1": f1,
                "Precision": precision,
                "Recall": recall,
                "train_dir": str(train_results.save_dir),
                "val_dir": str(val_results.save_dir),
            }
        )

        with (out_dir / "ablation_results.json").open("w", encoding="utf-8") as f:
            json.dump(all_rows, f, indent=2, ensure_ascii=False)

    csv_path = out_dir / "ablation_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    md_path = out_dir / "ablation_results.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# YOLO11-seg Caries Ablation\n\n")
        headers = ["experiment", "AP", "AP50", "AP75", "APs", "APm", "APl", "F1", "Precision", "Recall"]
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for row in all_rows:
            values = [row[h] for h in headers]
            formatted = [v if isinstance(v, str) else f"{v:.4f}" if np.isfinite(v) else "nan" for v in values]
            f.write("| " + " | ".join(formatted) + " |\n")

    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
