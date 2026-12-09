from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mf.fusion import Detection, evaluate_detections, fuse_detections, iou, load_detection_file


class FusionTest(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 5, 15, 15]), 25 / 175, places=6)

    def test_same_object_is_fused(self):
        visual = [Detection([0, 0, 100, 100], 0.9, "person", "visual")]
        thermal = [Detection([5, 4, 102, 105], 0.8, "person", "thermal")]
        fused = fuse_detections(visual, thermal, iou_threshold=0.3)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["sources"], ["thermal", "visual"])
        self.assertEqual(fused[0]["member_count"], 2)

    def test_non_overlapping_objects_are_kept(self):
        visual = [Detection([0, 0, 100, 100], 0.9, "person", "visual")]
        thermal = [Detection([300, 300, 400, 400], 0.8, "person", "thermal")]
        self.assertEqual(len(fuse_detections(visual, thermal)), 2)

    def test_example_files_evaluate(self):
        visual = load_detection_file(ROOT / "examples" / "visual_detections.json", "visual")
        thermal = load_detection_file(ROOT / "examples" / "thermal_detections.json", "thermal")
        gt = load_detection_file(ROOT / "examples" / "ground_truth.json", "ground_truth")
        fused = fuse_detections(visual, thermal, iou_threshold=0.5)
        metrics = evaluate_detections(fused, gt, iou_threshold=0.5)
        self.assertGreaterEqual(metrics["f1"], 0.8)


if __name__ == "__main__":
    unittest.main()
