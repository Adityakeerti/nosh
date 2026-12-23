"""Inspect the official archive and freeze an image-group split."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np

ROOT = Path("data/eggs")
PROMPTS = Path("inputs/prompts.csv")
SPLIT = Path("results/split.csv")
SEED = 2025
HASH_RADIUS = 8


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Cannot decode {path}")
    return image


def phash(gray):
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].ravel()[1:]
    return int("".join("1" if x else "0" for x in low > np.median(low)), 2)


def split_dataset():
    rows = read_csv(PROMPTS)
    names = [r["image"] for r in rows]
    actual = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*.jpg"))
    if sorted(names) != actual:
        raise ValueError("Archive image list differs from prompt inventory")
    scenes = [row["scene"] for row in rows]
    hashes, resolutions = [], Counter()
    for name in names:
        gray = load(ROOT / name, cv2.IMREAD_GRAYSCALE)
        resolutions[f"{gray.shape[1]}x{gray.shape[0]}"] += 1
        hashes.append(phash(gray))
    parents = list(range(len(rows)))

    def root(index):
        while index != parents[index]:
            index = parents[index]
        return index

    hash_edges = 0
    for i, scene in enumerate(scenes):
        for j in range(i):
            hash_match = (hashes[i] ^ hashes[j]).bit_count() <= HASH_RADIUS
            hash_edges += hash_match
            if scene == scenes[j] or hash_match:
                parents[root(i)] = root(j)

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    group_ids = sorted(groups)
    random.Random(SEED).shuffle(group_ids)
    target = round(len(rows) * 0.2)
    subsets = {0: ()}
    for group in group_ids:
        for count, subset in list(subsets.items()):
            size = count + len(groups[group])
            subsets.setdefault(size, (*subset, group))
    chosen = min(subsets, key=lambda n: (abs(n - target), n))
    evaluation = set(subsets[chosen])
    manifest = []
    for i, name in enumerate(names):
        group = root(i)
        manifest.append({
            "image": name, "scene": scenes[i], "group": f"g{group:03}",
            "phash": f"{hashes[i]:016x}", "seed": SEED,
            "split": "eval" if group in evaluation else "dev",
            "sha256": hashlib.sha256((ROOT / name).read_bytes()).hexdigest(),
        })
    write_csv(SPLIT, manifest)
    summary = {
        "images": len(rows), "resolutions": dict(resolutions),
        "original_folders": dict(Counter(str(Path(n).parent) for n in names)),
        "split": dict(Counter(r["split"] for r in manifest)),
        "groups": dict(Counter("eval" if g in evaluation else "dev" for g in groups)),
        "seed": SEED, "hash_radius": HASH_RADIUS, "near_hash_pairs": hash_edges,
    }
    Path("results/dataset.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    split_dataset()
