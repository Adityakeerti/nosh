"""Render classical detections and persistent track IDs to an MP4."""
import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from classical import load_settings, segment
from data_prep import write_csv
from reference import COLORS


@dataclass
class Detection:
    center: np.ndarray
    box: tuple
    instance: int


@dataclass
class Track:
    detection: Detection
    velocity: np.ndarray
    missed: int = 0


def bbox_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0, min(ay + ah, by + bh) - max(ay, by)
    )
    return intersection / (aw * ah + bw * bh - intersection)


class Tracker:
    def __init__(self, max_missed=24, limit=None):
        self.tracks = {}
        self.next_id = 1
        self.max_missed = max_missed
        self.limit = limit

    def update(self, detections, width):
        ids = list(self.tracks)
        cost = np.full((len(ids), len(detections)), 1e3)
        for i, track in enumerate(self.tracks.values()):
            dt = track.missed + 1
            prediction = track.detection.center + track.velocity * min(dt, 5)
            gate = width * min(0.70, 0.045 + 0.012 * track.missed)
            for j, detection in enumerate(detections):
                distance = float(np.linalg.norm(prediction - detection.center))
                if distance <= gate:
                    cost[i, j] = 0.78 * distance / gate + 0.22 * (
                        1 - bbox_iou(track.detection.box, detection.box)
                    )

        assignments = {}
        matched_ids = set()
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if cost[i, j] < 1e3:
                key, detection = ids[i], detections[j]
                track = self.tracks[key]
                velocity = (detection.center - track.detection.center) / (track.missed + 1)
                self.tracks[key] = Track(detection, 0.55 * track.velocity + 0.45 * velocity)
                assignments[j] = key
                matched_ids.add(key)

        for key in ids:
            if key not in matched_ids:
                self.tracks[key].missed += 1
                if self.tracks[key].missed > self.max_missed:
                    del self.tracks[key]

        for j, detection in enumerate(detections):
            if j not in assignments and (self.limit is None or len(self.tracks) < self.limit):
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(detection, np.zeros(2))
                assignments[j] = key
        return assignments


def detections_for(labels, x0=0, y0=0):
    detections = []
    for instance in np.unique(labels):
        if not instance:
            continue
        ys, xs = np.where(labels == instance)
        x, y = int(xs.min()) + x0, int(ys.min()) + y0
        box = (x, y, int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        center = np.array([xs.mean() + x0, ys.mean() + y0])
        detections.append(Detection(center, box, int(instance)))
    return sorted(detections, key=lambda d: d.center[0])


def official_mask(frame, cfg):
    # The tabletop begins below the actor's patterned shirt. The logo sits below this crop.
    h, w = frame.shape[:2]
    x0, y0 = 0, round(0.355 * h)
    roi = frame[y0:round(.88 * h), :round(.87 * w)]
    labels = segment(roi, cfg)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    for detection in detections_for(labels):
        x, y, bw, bh = detection.box
        mask = labels == detection.instance
        mean_v = hsv[:, :, 2][mask].mean()
        mean_s = hsv[:, :, 1][mask].mean()
        if (not 0.050 * w <= bw <= .185 * w or not .09 * h <= bh <= .24 * h
                or mean_v < 177 or mean_s > 60):
            labels[mask] = 0
    return labels, x0, y0


def draw_track(frame, labels, detection, track_id, x0, y0):
    color = COLORS[(track_id - 1) % len(COLORS)]
    view = frame[y0:y0 + labels.shape[0], x0:x0 + labels.shape[1]]
    mask = labels == detection.instance
    view[mask] = (0.75 * view[mask] + 0.25 * np.asarray(color)).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(view, contours, -1, color, 2)
    x, y, w, h = detection.box
    cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), color, 2)
    text_y = max(24, y - 8)
    cv2.rectangle(frame, (x, text_y - 22), (x + 79, text_y + 5), (18, 23, 30), -1)
    cv2.putText(frame, f"Egg {track_id}", (x + 5, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                .58, color, 2, cv2.LINE_AA)


def run_video(source, output, cfg, official=False):
    if source.resolve() == output.resolve():
        raise ValueError("Input and output must differ")
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise OSError(f"Cannot open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not min(fps, width, height) > 0:
        cap.release()
        raise ValueError("Video is missing frame rate or dimensions")
    if official:
        # Keep the frozen still-image configuration intact. Adapt scale, brightness, and
        # geometry to partial views of the two eggs in the separately supplied video.
        video_cfg = replace(cfg, saturation=62, value=195, close_size=5, watershed=True,
                            min_area=.0035, max_area=.12, ellipse_iou=.64, solidity=.78,
                            min_contrast=8, max_objects=8)
    tracker = Tracker(max_missed=round(fps * (6.0 if official else 1.0)), limit=2 if official else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".partial.mp4")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pixel_format", "bgr24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
        "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
        "-crf", "20", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags", "+faststart", str(temp),
    ]
    counts = []
    detections_by_frame = []
    frame_number = 0
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                seconds = frame_number / fps
                if not official or 9.21 <= seconds < 42.0:
                    if official:
                        labels, x0, y0 = official_mask(frame, video_cfg)
                    else:
                        labels, x0, y0 = segment(frame, cfg), 0, 0
                    detections = detections_for(labels, x0, y0)
                    assignments = tracker.update(detections, width)
                    counts.append(len(assignments))
                    for index, track_id in assignments.items():
                        detection = detections[index]
                        draw_track(frame, labels, detection, track_id, x0, y0)
                        detections_by_frame.append({
                            "frame": frame_number, "seconds": round(seconds, 4), "id": track_id,
                            "x": detection.box[0], "y": detection.box[1],
                            "width": detection.box[2], "height": detection.box[3],
                        })
                encoder.stdin.write(frame.tobytes())
                frame_number += 1
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg encode failed")
        if not frame_number or (expected > 0 and frame_number != expected):
            raise OSError(f"Decoded {frame_number} frames; source reported {expected}")
        temp.replace(output)
    finally:
        cap.release()
        temp.unlink(missing_ok=True)

    if detections_by_frame:
        write_csv(output.with_suffix(".tracks.csv"), detections_by_frame)
    summary = {
        "frames": frame_number, "fps": fps, "width": width, "height": height,
        "active_frames": len(counts), "frames_with_tracks": sum(c > 0 for c in counts),
        "frames_with_two_tracks": sum(c == 2 for c in counts),
        "distinct_ids": tracker.next_id - 1,
        "detections_by_id": {
            str(key): sum(row["id"] == key for row in detections_by_frame)
            for key in range(1, tracker.next_id)
        },
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--official", action="store_true", help="Use the supplied video tabletop profile")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(run_video(args.input, args.output, load_settings(), args.official), indent=2))
