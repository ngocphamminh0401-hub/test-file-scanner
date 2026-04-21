#!/usr/bin/env python3
"""
Classifier Evaluator
====================
Đánh giá bộ phân loại dữ liệu so với ground truth từ manifest.csv

Usage:
    # Giả lập classifier để test evaluator
    python evaluate.py --manifest ./dataset/manifest.csv --simulate perfect
    python evaluate.py --manifest ./dataset/manifest.csv --simulate realistic
    python evaluate.py --manifest ./dataset/manifest.csv --simulate poor

    # Đánh giá classifier thực (cung cấp predictions CSV)
    python evaluate.py --manifest ./dataset/manifest.csv --predictions ./my_predictions.csv

Predictions CSV format:
    filepath,predicted_label
    L1_PUBLIC/file.txt,L1_PUBLIC
    ...
"""

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

LABELS = ["L1_PUBLIC", "L2_INTERNAL", "L3_CONFIDENTIAL", "L4_RESTRICTED"]


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def confusion_matrix(y_true: List[str], y_pred: List[str]) -> Dict:
    matrix = {t: {p: 0 for p in LABELS} for t in LABELS}
    for yt, yp in zip(y_true, y_pred):
        if yt in matrix and yp in LABELS:
            matrix[yt][yp] += 1
    return matrix

def per_class_metrics(cm: Dict) -> Dict:
    results = {}
    for label in LABELS:
        tp = cm[label][label]
        fp = sum(cm[other][label] for other in LABELS if other != label)
        fn = sum(cm[label][other] for other in LABELS if other != label)
        tn = sum(cm[r][c] for r in LABELS for c in LABELS 
                 if r != label and c != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        support   = tp + fn

        results[label] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
            "support":   support,
        }
    return results

def overall_metrics(y_true: List[str], y_pred: List[str], pcm: Dict) -> Dict:
    n = len(y_true)
    correct = sum(yt == yp for yt, yp in zip(y_true, y_pred))
    accuracy = correct / n if n > 0 else 0.0

    macro_precision = sum(v["precision"] for v in pcm.values()) / len(LABELS)
    macro_recall    = sum(v["recall"]    for v in pcm.values()) / len(LABELS)
    macro_f1        = sum(v["f1"]        for v in pcm.values()) / len(LABELS)

    # Weighted F1
    total_support = sum(v["support"] for v in pcm.values())
    weighted_f1 = (sum(v["f1"] * v["support"] for v in pcm.values()) / total_support
                   if total_support > 0 else 0.0)

    # Matthews Correlation Coefficient (multi-class)
    mcc = _multiclass_mcc(y_true, y_pred)

    return {
        "accuracy":          round(accuracy, 4),
        "macro_precision":   round(macro_precision, 4),
        "macro_recall":      round(macro_recall, 4),
        "macro_f1":          round(macro_f1, 4),
        "weighted_f1":       round(weighted_f1, 4),
        "mcc":               round(mcc, 4),
        "total":             n,
        "correct":           correct,
    }

def _multiclass_mcc(y_true: List[str], y_pred: List[str]) -> float:
    """Simplified MCC for multi-class via per-class binary MCC average."""
    mccs = []
    for label in LABELS:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp == label)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt != label and yp != label)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != label and yp == label)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp != label)
        denom = math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
        mcc = (tp*tn - fp*fn) / denom if denom > 0 else 0.0
        mccs.append(mcc)
    return sum(mccs) / len(mccs)

def edge_case_metrics(
    y_true: List[str], y_pred: List[str],
    is_edge: List[bool], edge_types: List[str]
) -> Dict:
    results = defaultdict(lambda: {"total": 0, "correct": 0})
    for yt, yp, ie, et in zip(y_true, y_pred, is_edge, edge_types):
        if ie:
            results[et]["total"] += 1
            if yt == yp:
                results[et]["correct"] += 1
    return {
        k: {"total": v["total"], "correct": v["correct"],
            "accuracy": round(v["correct"]/v["total"], 4) if v["total"] > 0 else 0}
        for k, v in results.items()
    }

def target_check(overall: Dict, per_class: Dict) -> List[Tuple[str, bool, str]]:
    """Check whether results meet production targets."""
    checks = []
    checks.append(("Accuracy ≥ 98%",
                   overall["accuracy"] >= 0.98,
                   f"{overall['accuracy']*100:.2f}%"))
    checks.append(("Macro-F1 ≥ 0.97",
                   overall["macro_f1"] >= 0.97,
                   f"{overall['macro_f1']:.4f}"))
    checks.append(("MCC ≥ 0.97",
                   overall["mcc"] >= 0.97,
                   f"{overall['mcc']:.4f}"))
    for label in LABELS:
        m = per_class[label]
        checks.append((f"Recall {label} ≥ 97%",
                       m["recall"] >= 0.97,
                       f"{m['recall']*100:.2f}%"))
        checks.append((f"Precision {label} ≥ 97%",
                       m["precision"] >= 0.97,
                       f"{m['precision']*100:.2f}%"))
    # Extra strict for L4
    checks.append(("Recall L4_RESTRICTED ≥ 99.5% (security critical)",
                   per_class["L4_RESTRICTED"]["recall"] >= 0.995,
                   f"{per_class['L4_RESTRICTED']['recall']*100:.2f}%"))
    return checks


# ─────────────────────────────────────────────
# SIMULATED CLASSIFIERS (for testing the evaluator)
# ─────────────────────────────────────────────

def simulate_classifier(y_true: List[str], mode: str, seed: int = 42) -> List[str]:
    rng = random.Random(seed)
    
    # Error transition matrix: simulate realistic mistake patterns
    # Mistakes happen mostly between adjacent levels
    error_matrix = {
        "perfect": {L: {L: 1.0} for L in LABELS},
        "realistic": {
            "L1_PUBLIC":        {"L1_PUBLIC": 0.990, "L2_INTERNAL": 0.008, "L3_CONFIDENTIAL": 0.001, "L4_RESTRICTED": 0.001},
            "L2_INTERNAL":      {"L1_PUBLIC": 0.007, "L2_INTERNAL": 0.985, "L3_CONFIDENTIAL": 0.006, "L4_RESTRICTED": 0.002},
            "L3_CONFIDENTIAL":  {"L1_PUBLIC": 0.002, "L2_INTERNAL": 0.008, "L3_CONFIDENTIAL": 0.984, "L4_RESTRICTED": 0.006},
            "L4_RESTRICTED":    {"L1_PUBLIC": 0.001, "L2_INTERNAL": 0.003, "L3_CONFIDENTIAL": 0.010, "L4_RESTRICTED": 0.986},
        },
        "poor": {
            "L1_PUBLIC":        {"L1_PUBLIC": 0.930, "L2_INTERNAL": 0.040, "L3_CONFIDENTIAL": 0.020, "L4_RESTRICTED": 0.010},
            "L2_INTERNAL":      {"L1_PUBLIC": 0.050, "L2_INTERNAL": 0.900, "L3_CONFIDENTIAL": 0.040, "L4_RESTRICTED": 0.010},
            "L3_CONFIDENTIAL":  {"L1_PUBLIC": 0.015, "L2_INTERNAL": 0.050, "L3_CONFIDENTIAL": 0.905, "L4_RESTRICTED": 0.030},
            "L4_RESTRICTED":    {"L1_PUBLIC": 0.005, "L2_INTERNAL": 0.020, "L3_CONFIDENTIAL": 0.050, "L4_RESTRICTED": 0.925},
        },
    }
    matrix = error_matrix.get(mode, error_matrix["realistic"])

    predictions = []
    for yt in y_true:
        row = matrix.get(yt, {yt: 1.0})
        labels_list = list(row.keys())
        weights = list(row.values())
        predictions.append(rng.choices(labels_list, weights=weights, k=1)[0])
    return predictions


# ─────────────────────────────────────────────
# REPORT PRINTER
# ─────────────────────────────────────────────

W = 62

def _bar(value: float, width: int = 25) -> str:
    filled = int(value * width)
    return "█" * filled + "░" * (width - filled)

def _status(ok: bool) -> str:
    return "✓ PASS" if ok else "✗ FAIL"

def print_report(overall: Dict, per_class: Dict, cm: Dict,
                 edge_metrics: Optional[Dict], checks: List,
                 mode: str = ""):
    title_suffix = f" [{mode.upper()}]" if mode else ""
    
    print(f"\n{'═'*W}")
    print(f"  CLASSIFICATION EVALUATION REPORT{title_suffix}")
    print(f"{'═'*W}")

    # Overall
    print(f"\n  OVERALL METRICS  ({overall['correct']:,}/{overall['total']:,} correct)")
    print(f"  {'─'*56}")
    metrics_display = [
        ("Accuracy",        overall["accuracy"]),
        ("Macro-F1",        overall["macro_f1"]),
        ("Macro-Precision", overall["macro_precision"]),
        ("Macro-Recall",    overall["macro_recall"]),
        ("Weighted-F1",     overall["weighted_f1"]),
        ("MCC",             overall["mcc"]),
    ]
    for name, val in metrics_display:
        bar = _bar(val)
        flag = " ⚠" if val < 0.97 else ""
        print(f"  {name:<18} {val:.4f}  {bar}{flag}")

    # Per-class
    print(f"\n  PER-CLASS METRICS")
    print(f"  {'─'*56}")
    header = f"  {'Label':<22} {'Prec':>7} {'Recall':>7} {'F1':>7} {'Support':>8}"
    print(header)
    print(f"  {'─'*56}")
    for label in LABELS:
        m = per_class[label]
        p_flag = " ⚠" if m["precision"] < 0.97 else ""
        r_flag = " ⚠" if m["recall"] < 0.97 else ""
        f_flag = " ⚠" if m["f1"] < 0.97 else ""
        print(f"  {label:<22} {m['precision']:>6.4f}{p_flag:<2} "
              f"{m['recall']:>6.4f}{r_flag:<2} "
              f"{m['f1']:>6.4f}{f_flag:<2} {m['support']:>7,}")

    # Confusion matrix
    print(f"\n  CONFUSION MATRIX (rows=actual, cols=predicted)")
    print(f"  {'─'*56}")
    short = {"L1_PUBLIC": "L1", "L2_INTERNAL": "L2",
             "L3_CONFIDENTIAL": "L3", "L4_RESTRICTED": "L4"}
    header_row = "  " + " "*24 + "  ".join(f"{short[l]:>6}" for l in LABELS)
    print(header_row)
    for actual in LABELS:
        row = cm[actual]
        vals = []
        for pred in LABELS:
            v = row[pred]
            marker = "*" if actual == pred else " "
            vals.append(f"{v:>5}{marker}")
        print(f"  Actual {short[actual]} ({actual:<18}) {'  '.join(vals)}")

    # Edge cases
    if edge_metrics:
        print(f"\n  EDGE CASE PERFORMANCE")
        print(f"  {'─'*56}")
        for etype, stats in sorted(edge_metrics.items()):
            acc = stats["accuracy"]
            flag = " ⚠" if acc < 0.90 else ""
            print(f"  {etype:<25} {stats['correct']:>3}/{stats['total']:<3}  "
                  f"{acc*100:>6.1f}%{flag}")

    # Target checks
    print(f"\n  PRODUCTION TARGET CHECKS")
    print(f"  {'─'*56}")
    all_pass = True
    for name, passed, value in checks:
        icon = _status(passed)
        print(f"  {icon}  {name:<42} {value}")
        if not passed:
            all_pass = False

    print(f"\n{'═'*W}")
    verdict = "✓ ALL TARGETS MET — READY FOR PRODUCTION" if all_pass else "✗ TARGETS NOT MET — NEEDS IMPROVEMENT"
    print(f"  {verdict}")
    print(f"{'═'*W}\n")

    return all_pass


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def load_manifest(manifest_path: Path) -> Tuple[List, List, List, List]:
    filepaths, y_true, is_edge, edge_types = [], [], [], []
    with manifest_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["true_label"] not in LABELS:
                continue
            filepaths.append(row["filepath"])
            y_true.append(row["true_label"])
            is_edge.append(row.get("is_edge_case", "False").lower() == "true")
            edge_types.append(row.get("edge_type", ""))
    return filepaths, y_true, is_edge, edge_types

def load_predictions(pred_path: Path, filepaths: List[str]) -> List[str]:
    pred_map = {}
    with pred_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pred_map[row["filepath"]] = row["predicted_label"]
    return [pred_map.get(fp, "L1_PUBLIC") for fp in filepaths]

def save_report_json(overall, per_class, checks, output_path: Path):
    report = {
        "overall": overall,
        "per_class": per_class,
        "target_checks": [
            {"name": n, "passed": p, "value": v} for n, p, v in checks
        ],
        "all_targets_met": all(p for _, p, _ in checks)
    }
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"  Report saved → {output_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate data classifier against ground truth",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Path to manifest.csv from generate_dataset.py")
    
    pred_group = parser.add_mutually_exclusive_group(required=True)
    pred_group.add_argument("--simulate", choices=["perfect", "realistic", "poor"],
                            help="Simulate a classifier for demo")
    pred_group.add_argument("--predictions", type=Path,
                            help="CSV with filepath,predicted_label columns")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-json", type=Path, default=None,
                        help="Save report as JSON to this path")
    parser.add_argument("--no-edge", action="store_true",
                        help="Exclude edge cases from evaluation")
    args = parser.parse_args()

    if not args.manifest.exists():
        print(f"Error: manifest not found: {args.manifest}")
        sys.exit(1)

    print(f"\nLoading manifest: {args.manifest}")
    filepaths, y_true, is_edge, edge_types = load_manifest(args.manifest)
    print(f"Loaded {len(y_true):,} labeled files")

    if args.no_edge:
        idx = [i for i, ie in enumerate(is_edge) if not ie]
        filepaths  = [filepaths[i]  for i in idx]
        y_true     = [y_true[i]     for i in idx]
        is_edge    = [is_edge[i]    for i in idx]
        edge_types = [edge_types[i] for i in idx]
        print(f"After excluding edge cases: {len(y_true):,} files")

    # Get predictions
    if args.simulate:
        print(f"Simulating '{args.simulate}' classifier...")
        y_pred = simulate_classifier(y_true, args.simulate, args.seed)
    else:
        if not args.predictions.exists():
            print(f"Error: predictions file not found: {args.predictions}")
            sys.exit(1)
        print(f"Loading predictions: {args.predictions}")
        y_pred = load_predictions(args.predictions, filepaths)

    # Compute metrics
    cm       = confusion_matrix(y_true, y_pred)
    per_cls  = per_class_metrics(cm)
    overall  = overall_metrics(y_true, y_pred, per_cls)
    edge_m   = edge_case_metrics(y_true, y_pred, is_edge, edge_types)
    checks   = target_check(overall, per_cls)

    mode = args.simulate or "custom"
    all_pass = print_report(overall, per_cls, cm, edge_m if not args.no_edge else None,
                             checks, mode)

    if args.save_json:
        save_report_json(overall, per_cls, checks, args.save_json)

    sys.exit(0 if all_pass else 1)

if __name__ == "__main__":
    main()
