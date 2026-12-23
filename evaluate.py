"""Compare classical predictions with independent SAM instance masks."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from classical import Settings, load_settings, segment
from data_prep import ROOT, SPLIT, load, read_csv, write_csv
from reference import REF, mask_path, overlay, write_image

RESULTS = Path("results")
CONFIG = RESULTS / "final_config.json"
METRIC_NAMES = ("iou", "dice", "precision", "recall")


def pixel_scores(tp, fp, fn):
    gt, pred = tp + fn, tp + fp
    both_empty = float(gt == pred == 0)
    return {
        "iou": tp / (tp + fp + fn) if gt + pred else both_empty,
        "dice": 2 * tp / (gt + pred) if gt + pred else both_empty,
        "precision": tp / pred if pred else both_empty,
        "recall": tp / gt if gt else both_empty,
    }


def compare(reference, prediction):
    if reference.shape != prediction.shape:
        raise ValueError("Reference and prediction must have the same shape")
    ref = reference > 0
    pred = prediction > 0
    tp = int(np.count_nonzero(ref & pred))
    fp = int(np.count_nonzero(~ref & pred))
    fn = int(np.count_nonzero(ref & ~pred))
    ref_ids, r = np.unique(reference, return_inverse=True)
    pred_ids, p = np.unique(prediction, return_inverse=True)
    r_fg, p_fg = ref_ids > 0, pred_ids > 0
    counts = np.bincount(r.ravel() * len(pred_ids) + p.ravel(),
                         minlength=len(ref_ids) * len(pred_ids)).reshape(len(ref_ids), len(pred_ids))
    inter = counts[np.ix_(r_fg, p_fg)]
    unions = counts.sum(axis=1)[r_fg, None] + counts.sum(axis=0)[None, p_fg] - inter
    overlaps = inter / unions
    # Reward valid pairs first, then use IoU to break assignment ties.
    valid = overlaps >= 0.5
    assigned_r, assigned_p = linear_sum_assignment(-(valid + overlaps / (1 + min(inter.shape))))
    hits = int(np.count_nonzero(valid[assigned_r, assigned_p]))
    n_ref, n_pred = inter.shape
    return {
        "tp_pixels": tp, "fp_pixels": fp, "fn_pixels": fn, **pixel_scores(tp, fp, fn),
        "reference_count": n_ref, "predicted_count": n_pred, "count_error": n_pred - n_ref,
        "matched_at_50": hits, "unmatched_prediction": n_pred - hits, "unmatched_reference": n_ref - hits,
    }


def read_samples(split):
    manifest = [r for r in read_csv(SPLIT) if r["split"] == split]
    samples = []
    for row in manifest:
        path = ROOT / row["image"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Dataset image differs from frozen manifest: {path}")
        source = load(path)
        reference = load(mask_path(REF / "ids", row["image"]), cv2.IMREAD_UNCHANGED)
        samples.append((row, source, reference))
    return samples


def aggregate(rows):
    def sums(keys):
        return [sum(row[k] for row in rows) for k in keys]

    def average(key):
        return float(np.mean([row[key] for row in rows]))

    tp, fp, fn = sums(("tp_pixels", "fp_pixels", "fn_pixels"))
    matched, unmatched_pred, unmatched_ref = sums(("matched_at_50", "unmatched_prediction", "unmatched_reference"))
    return {
        "images": len(rows),
        "macro": {name: average(name) for name in METRIC_NAMES},
        "micro": pixel_scores(tp, fp, fn),
        "pixels": {"tp": tp, "fp": fp, "fn": fn},
        "count_mae": float(np.mean([abs(row["count_error"]) for row in rows])),
        "count_bias": average("count_error"),
        "count_exact": sum(row["count_error"] == 0 for row in rows),
        "empty_reference_images": sum(row["reference_count"] == 0 for row in rows),
        "empty_prediction_images": sum(row["predicted_count"] == 0 for row in rows),
        "instances": {"matched": matched, "unmatched_prediction": unmatched_pred,
                      "unmatched_reference": unmatched_ref, **pixel_scores(matched, unmatched_pred, unmatched_ref)},
        "iou_quantiles": dict(zip(("min", "p25", "median", "p75", "max"),
                                  map(float, np.quantile([r["iou"] for r in rows], [0, .25, .5, .75, 1])))),
    }


def trials():
    color = Settings()
    multilevel = replace(color, mode="multilevel")
    hybrid = replace(multilevel, mode="hybrid")
    return [
        ("01_otsu", "Global luminance baseline for eggs that are brighter than the background.",
         replace(color, mode="otsu")),
        ("02_hsv", "Reject colored backgrounds and filter components for egg-like shape.", color),
        ("03_strict_hsv", "Reduce highlights and background fragments with stricter color and geometry.",
         replace(color, saturation=51, value=155, ellipse_iou=.78, min_contrast=12)),
        ("04_multilevel", "Recover eggs across different brightness levels with three thresholds.", multilevel),
        ("05_watershed", "Separate touching eggs using distance-transform peaks.",
         replace(multilevel, watershed=True)),
        ("06_hybrid", "Recover silhouettes that lack a bright foreground using closed Canny contours.", hybrid),
        ("07_liberal", "Recover dim or partially occluded eggs by relaxing color and geometry thresholds.",
         replace(hybrid, value=108, saturation=97, solidity=.76, ellipse_iou=.60, min_contrast=2)),
        ("08_hybrid_watershed", "Combine Canny recovery with splitting of plausible multi-egg blobs.",
         replace(hybrid, watershed=True)),
        ("09_high_contrast", "Suppress background regions and keep the most distinct egg-like components.",
         replace(hybrid, saturation=64, solidity=.86, ellipse_iou=.74, min_contrast=11)),
    ]


def run_trials():
    samples = read_samples("dev")
    summary = []
    for name, reason, settings in trials():
        rows = [compare(ref, segment(source, settings)) for _, source, ref in samples]
        scores = aggregate(rows)
        summary.append({
            "trial": name, "reason": reason, "parameters": json.dumps(asdict(settings), sort_keys=True),
            **{f"macro_{k}": v for k, v in scores["macro"].items()},
            "micro_iou": scores["micro"]["iou"], "count_mae": scores["count_mae"],
            "matched_instances": scores["instances"]["matched"],
        })
        print(name, f"macro IoU {scores['macro']['iou']:.4f}", flush=True)
    best = max(summary, key=lambda r: (r["macro_iou"], -r["count_mae"]))
    for row in summary:
        row["decision"] = ("Selected by highest dev macro IoU" if row is best
                           else f"Rejected: dev macro IoU {row['macro_iou'] - best['macro_iou']:+.4f} vs winner")
    write_csv(RESULTS / "experiments.csv", summary)
    config = {
        "trial": best["trial"], "settings": json.loads(best["parameters"]),
        "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
        "selection_metric": "dev macro IoU, then lower count MAE",
    }
    CONFIG.write_text(json.dumps(config, indent=2) + "\n")


def compare_panel(source, ref, pred, row):
    errors = (source.astype(np.float32) * 0.45).astype(np.uint8)
    ref_fg, pred_fg = ref > 0, pred > 0
    errors[ref_fg & pred_fg] = (115, 175, 95)
    errors[pred_fg & ~ref_fg] = (32, 70, 235)
    errors[ref_fg & ~pred_fg] = (230, 135, 45)
    panels = [source, overlay(source, ref), overlay(source, pred), errors]
    size = (256, 256)
    header = np.full((48, size[0] * 4, 3), 28, dtype=np.uint8)
    names = ["Source", "SAM reference", "OpenCV prediction", "Overlap / FP / FN"]
    title = f"{Path(row['image']).name.split('_jpg')[0]}   IoU {row['iou']:.3f}   ref / pred {row['reference_count']} / {row['predicted_count']}"
    cv2.putText(header, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (245, 245, 245), 1, cv2.LINE_AA)
    for index, name in enumerate(names):
        cv2.putText(header, name, (index * size[0] + 8, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.47, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([header, np.hstack([cv2.resize(panel, size) for panel in panels])])


def plot_scores(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(1, 2, figsize=(8, 3.15), layout="constrained")
    panels[0].hist([r["iou"] for r in rows], bins=np.linspace(0, 1, 11),
                   color="#177f79", edgecolor="white")
    panels[0].set(xlabel="Per-image IoU", ylabel="Eval images", xlim=(0, 1), title="Pixel overlap")
    errors = [r["count_error"] for r in rows]
    bins = np.arange(min(errors), max(errors) + 1)
    panels[1].bar(bins, [errors.count(n) for n in bins], color="#355887")
    panels[1].set(xlabel="Predicted minus reference count", ylabel="Eval images", title="Instance count errors")
    panels[1].set_xticks(bins)
    for panel in panels:
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_eval(directory):
    if (directory / "metrics.json").exists():
        raise FileExistsError(f"An evaluation already exists at {directory}. Use a new output directory to reproduce it.")
    frozen = json.loads(CONFIG.read_text())
    if frozen["split_sha256"] != hashlib.sha256(SPLIT.read_bytes()).hexdigest():
        raise ValueError("The frozen split changed after dev selection")
    settings = load_settings(CONFIG)
    rows = []
    for info, source, ref in read_samples("eval"):
        pred = segment(source, settings)
        name = info["image"]
        write_image(mask_path(Path("outputs/prediction"), name), pred)
        rows.append({**{k: info[k] for k in ("image", "scene", "group")}, **compare(ref, pred)})
    write_csv(directory / "per_image.csv", rows)
    rank = sorted(rows, key=lambda r: (r["iou"], r["image"]))
    chosen = [("worst", r) for r in rank[:3]] + [("best", r) for r in rank[-3:][::-1]]
    for rank_index, (kind, row) in enumerate(chosen):
        name = row["image"]
        panel = compare_panel(load(ROOT / name), load(mask_path(REF / "ids", name), cv2.IMREAD_UNCHANGED),
                              load(mask_path(Path("outputs/prediction"), name), cv2.IMREAD_UNCHANGED), row)
        output = directory / "examples" / f"{kind}_{rank_index % 3 + 1}.jpg"
        write_image(output, panel)
    plot_scores(rows, directory / "distribution.png")
    scores = {"trial": frozen["trial"], "split_sha256": frozen["split_sha256"], **aggregate(rows)}
    (directory / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["dev", "eval"])
    parser.add_argument("--out", type=Path, default=RESULTS / "eval")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.phase == "dev":
        run_trials()
    else:
        run_eval(args.out)
