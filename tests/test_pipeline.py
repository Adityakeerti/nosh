import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np

from classical import Settings, segment
from evaluate import compare, pixel_scores
from track import Detection, Tracker, run_video


class MetricsTest(unittest.TestCase):
    def test_known_overlap(self):
        a = np.array([[0, 7, 7], [2, 0, 2]], dtype=np.uint16)
        b = np.array([[0, 4, 0], [8, 0, 8]], dtype=np.uint16)
        result = compare(a, b)
        self.assertEqual(result["iou"], 0.75)
        self.assertAlmostEqual(result["dice"], 6 / 7)
        self.assertEqual(result["precision"], 1)
        self.assertEqual(result["recall"], .75)
        self.assertEqual(result["matched_at_50"], 2)
        self.assertEqual(result["count_error"], 0)

    def test_empty_conventions(self):
        self.assertTrue(all(v == 1 for v in pixel_scores(0, 0, 0).values()))
        for counts in [(0, 3, 0), (0, 0, 3)]:
            self.assertTrue(all(v == 0 for v in pixel_scores(*counts).values()))
        empty = np.zeros((3, 3), dtype=np.uint16)
        full = np.ones_like(empty)
        self.assertEqual(compare(empty, full)["unmatched_prediction"], 1)
        self.assertEqual(compare(empty, empty)["matched_at_50"], 0)

    def test_touching_reference_instances_are_counted_separately(self):
        reference = np.array([[1, 1, 2, 2]], dtype=np.uint16)
        prediction = np.array([[5, 5, 5, 5]], dtype=np.uint16)
        result = compare(reference, prediction)
        self.assertEqual(result["iou"], 1)
        self.assertEqual(result["matched_at_50"], 1)
        self.assertEqual(result["count_error"], -1)


class PipelineSmokeTest(unittest.TestCase):
    def test_two_eggs(self):
        image = np.full((240, 320, 3), (28, 29, 45), dtype=np.uint8)
        reference = np.zeros(image.shape[:2], dtype=np.uint16)
        for index, center in enumerate(((85, 90), (210, 147)), start=1):
            cv2.ellipse(image, center, (26, 34), 25, 0, 360, (210, 221, 226), -1)
            cv2.ellipse(reference, center, (26, 34), 25, 0, 360, index, -1)
        metrics = compare(reference, segment(image, Settings()))
        self.assertGreater(metrics["iou"], .92)
        self.assertEqual(metrics["matched_at_50"], 2)

    def test_tracker_reuses_ids_after_missed_frame(self):
        def detections(a, b):
            return [Detection(np.array([x, 40]), (x - 10, 30, 20, 20), k)
                    for k, x in enumerate((a, b), start=1)]
        tracker = Tracker()
        self.assertEqual(tracker.update(detections(50, 140), 200), {0: 1, 1: 2})
        self.assertEqual(tracker.update([], 200), {})
        self.assertEqual(tracker.update(detections(144, 55), 200), {1: 1, 0: 2})

    def test_clip_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            output = Path(directory) / "annotated.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 240))
            self.assertTrue(writer.isOpened())
            for offset in range(5):
                frame = np.full((240, 320, 3), 35, dtype=np.uint8)
                cv2.ellipse(frame, (100 + offset, 100), (25, 32), 0, 0, 360, (223, 230, 235), -1)
                writer.write(frame)
            writer.release()
            stats = run_video(source, output, Settings())
            self.assertEqual(stats["frames"], 5)
            self.assertEqual(stats["detections_by_id"], {"1": 5})
            cap = cv2.VideoCapture(str(output))
            self.assertTrue(cap.read()[0])
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 5)
            cap.release()


if __name__ == "__main__":
    unittest.main()
