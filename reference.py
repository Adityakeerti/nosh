"""Build independent SAM 2.1 references from recorded visual point prompts."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from data_prep import ROOT, PROMPTS, load, read_csv, write_csv

REF = Path("outputs/reference")
COLORS = [(80, 220, 70), (255, 160, 30), (220, 90, 240), (55, 215, 255)]


def write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


def coordinates_from(text):
    return [tuple(map(int, xy.split(","))) for xy in text.split(";")] if text else []


def overlay(image, instances):
    result = image.copy()
    for index in np.unique(instances):
        if index == 0:
            continue
        mask = instances == index
        color = COLORS[(int(index) - 1) % len(COLORS)]
        result[mask] = (0.58 * image[mask] + 0.42 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, 2)
        y, x = np.mean(np.argwhere(mask), axis=0).astype(int)
        cv2.putText(result, str(int(index)), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 4)
        cv2.putText(result, str(int(index)), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return result


def mask_path(directory, image_name):
    return (directory / image_name).with_suffix(".png")


def make_references(weights, device, image_size):
    import torch
    import ultralytics
    from ultralytics.models.sam.predict import SAM2Predictor

    if not weights.is_file():
        raise FileNotFoundError(weights)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    predictor = SAM2Predictor(overrides={
        "model": str(weights), "device": device, "imgsz": image_size, "verbose": False,
        "half": False, "save": False,
    })
    records = []
    rows = read_csv(PROMPTS)
    with torch.inference_mode():
        for i, row in enumerate(rows, start=1):
            name = row["image"]
            image = load(ROOT / name)
            labels = np.zeros(image.shape[:2], dtype=np.uint16)
            points = coordinates_from(row["points_xy"])
            boxes = coordinates_from(row["boxes_xyxy"])
            if boxes and len(boxes) != len(points):
                raise ValueError(f"Expected one box per point in {name}")
            candidates = []
            if points:
                predictor.set_image(image)
                predictor.batch = next(iter(predictor.dataset))
                tensor = predictor.preprocess(predictor.batch[1])
                for pid, point in enumerate(points, start=1):
                    other = [p for p in points if p != point]
                    logits, quality = predictor.prompt_inference(
                        tensor, points=np.array([[point, *other]]),
                        bboxes=np.array([boxes[pid - 1]]) if boxes else None,
                        labels=np.array([[1, *([0] * len(other))]]), multimask_output=True,
                    )
                    scores = quality.detach().cpu().numpy()
                    order = np.argsort(-scores, kind="stable")
                    choices = []
                    x, y = point
                    for j in order:
                        mask = cv2.resize(logits[int(j)].float().cpu().numpy(),
                                          image.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0
                        if mask[y, x] and not any(mask[oy, ox] for ox, oy in other):
                            choices.append((float(scores[j]), mask))
                    if choices:
                        candidates.append((pid, *choices[0]))
                    else:
                        records.append({"image": name, "prompt": pid, "score": "",
                                        "pixels": 0, "status": "no prompt-consistent SAM candidate"})
                for pid, score, mask in sorted(candidates, key=lambda item: -item[1]):
                    mask = mask & (labels == 0)
                    x, y = points[pid - 1]
                    if mask[y, x]:
                        labels[mask] = pid
                    pixels = int(np.count_nonzero(labels == pid))
                    records.append({"image": name, "prompt": pid, "score": f"{score:.6f}",
                                    "pixels": pixels, "status": "ok" if pixels else "overlap removed mask"})
            else:
                records.append({"image": name, "prompt": "", "score": "", "pixels": 0, "status": row["review"]})
            write_image(mask_path(REF / "ids", name), labels)
            write_image(mask_path(REF / "binary", name), (labels > 0).astype(np.uint8) * 255)
            write_image(mask_path(REF / "overlays", name), overlay(image, labels))
            if i % 10 == 0 or i == len(rows):
                print(f"Reference images {i}/{len(rows)}", flush=True)

    write_csv(Path("results/reference_audit.csv"), records)
    summary = {
        "images": len(rows), "model": weights.name, "input_size": image_size,
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "device": str(predictor.device), "prompts": sum(bool(r["prompt"]) for r in records),
        "instances": sum(r["status"] == "ok" for r in records),
        "no_visible_egg_images": sum(not r["prompt"] for r in records),
        "review_refinements": sum(bool(r["review"] and r["points_xy"]) for r in rows),
    }
    Path("results/reference.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights/sam2.1_t.pt"))
    parser.add_argument("--device", default="0", help="CUDA index or cpu")
    parser.add_argument("--image-size", type=int, default=1024)
    args = parser.parse_args()
    make_references(args.weights, args.device, args.image_size)
