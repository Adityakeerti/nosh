"""Egg instance segmentation from image pixels using OpenCV."""
from dataclasses import dataclass
from pathlib import Path
import json

import cv2
import numpy as np


@dataclass(frozen=True)
class Settings:
    mode: str = "color"
    saturation: int = 75
    value: int = 135
    min_area: float = 0.006
    max_area: float = 0.30
    open_size: int = 5
    close_size: int = 11
    solidity: float = 0.83
    ellipse_iou: float = 0.69
    min_contrast: float = 4.0
    watershed: bool = False
    max_objects: int = 6


def load_settings(path="results/final_config.json"):
    return Settings(**json.loads(Path(path).read_text())["settings"])


def ellipse_kernel(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def split_touching(mask, image):
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    radius = distance.max()
    if radius < 8:
        return [mask]
    window = max(5, int(radius * 0.85) | 1)
    maxima = (distance >= cv2.dilate(distance, ellipse_kernel(window)) - 1e-3)
    peaks = (maxima & (distance >= 0.52 * radius)).astype(np.uint8)
    _, _, _, centers = cv2.connectedComponentsWithStats(peaks)
    selected = []
    for x, y in sorted(centers[1:].round().astype(int), key=lambda xy: -distance[xy[1], xy[0]]):
        if all(np.hypot(x - px, y - py) > 1.4 * radius for px, py in selected):
            selected.append((int(x), int(y)))
    if not 2 <= len(selected) <= 6:
        return [mask]
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[mask == 0] = 1
    markers[0, :] = markers[-1, :] = -1
    markers[:, 0] = markers[:, -1] = -1
    for index, center in enumerate(selected, start=2):
        cv2.circle(markers, center, max(2, int(radius * 0.30)), index, -1)
    cv2.watershed(image, markers)
    pieces = [((markers == k) & (mask != 0)).astype(np.uint8) for k in range(2, len(selected) + 2)]
    area = cv2.countNonZero(mask)
    if min(cv2.countNonZero(p) for p in pieces) < 0.11 * area:
        return [mask]
    if sum(cv2.countNonZero(p) for p in pieces) < 0.80 * area:
        return [mask]
    return pieces


def segment(image, cfg):
    height, width = image.shape[:2]
    scale = 480 / max(height, width)
    small = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    smooth = cv2.GaussianBlur(small, (5, 5), 0)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    otsu, bright = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if cfg.mode == "otsu":
        _, labels = cv2.connectedComponents(bright)
        return cv2.resize(labels.astype(np.uint16), (width, height), interpolation=cv2.INTER_NEAREST)

    thresholds = [cfg.value]
    if cfg.mode in ("multilevel", "hybrid"):
        thresholds += [int(np.clip(otsu, 100, 200)), min(235, cfg.value + 42)]
    binaries = [
        ((saturation <= cfg.saturation) & (value >= level)).astype(np.uint8)
        for level in sorted(set(thresholds))
    ]
    if cfg.mode == "hybrid":
        edges = cv2.Canny(gray, 35, 90)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, ellipse_kernel(9))
        binaries.append((edges > 0).astype(np.uint8))

    frame_area = gray.size
    ring_kernel = ellipse_kernel(15)
    opening = ellipse_kernel(cfg.open_size)
    closing = ellipse_kernel(cfg.close_size)
    candidates = []
    for source, binary in enumerate(binaries):
        is_edge = cfg.mode == "hybrid" and source == len(binaries) - 1
        if not is_edge:
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, opening)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, closing)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST if is_edge else cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if len(contour) < 5 or not cfg.min_area * frame_area <= area <= cfg.max_area * frame_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            border = sum((x <= 1, y <= 1, x + w >= gray.shape[1] - 1, y + h >= gray.shape[0] - 1))
            if border >= 2:
                continue
            filled = cv2.drawContours(np.zeros_like(gray), [contour], 0, 1, cv2.FILLED)
            pieces = split_touching(filled, smooth) if cfg.watershed else [filled]
            for mask in pieces:
                found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                piece = max(found, key=cv2.contourArea)
                area = cv2.contourArea(piece)
                if len(piece) < 5 or area < cfg.min_area * frame_area:
                    continue
                ellipse = cv2.fitEllipse(piece)
                minor, major = sorted(ellipse[1])
                if minor < 0.41 * major:
                    continue
                solidity = area / cv2.contourArea(cv2.convexHull(piece))
                if solidity < cfg.solidity:
                    continue
                fitted = cv2.ellipse(np.zeros_like(gray), ellipse, 1, -1)
                overlap = cv2.countNonZero(mask & fitted) / cv2.countNonZero(mask | fitted)
                if overlap < cfg.ellipse_iou:
                    continue
                ring = cv2.dilate(mask, ring_kernel) - mask
                contrast = cv2.mean(gray, mask)[0] - cv2.mean(gray, ring)[0]
                if (abs(contrast) if is_edge else contrast) < cfg.min_contrast:
                    continue
                score = (2 * overlap + solidity + min(abs(contrast), 65) / 95
                         + min(area / frame_area, 0.2) - 0.25 * border - 0.12 * is_edge)
                candidates.append((score, mask))

    labels = np.zeros_like(gray, dtype=np.uint16)
    index = 0
    for _, mask in sorted(candidates, key=lambda candidate: -candidate[0]):
        occupied = labels != 0
        if np.count_nonzero(occupied & (mask != 0)) > 0.30 * cv2.countNonZero(mask):
            continue
        # Reject enclosing candidates as well as candidates mostly inside a previous mask.
        overlaps = labels[mask != 0]
        prev_ids, counts = np.unique(overlaps[overlaps > 0], return_counts=True)
        if any(count > 0.45 * np.count_nonzero(labels == k) for k, count in zip(prev_ids, counts)):
            continue
        index += 1
        labels[(mask != 0) & ~occupied] = index
        if index == cfg.max_objects:
            break
    return cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
