"""Unit tests for severity scoring, spatial-temporal deduplication, privacy blur, and SQLite storage."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.dedup import ReportDeduplicator, haversine_meters
from app.inference import polygon_area_pct, render_detections
from app.privacy import blur_sensitive_regions
from app.severity import classify_severity, road_health_index
from app.storage import ReportStore


class TestSeverityAndHealth(unittest.TestCase):
    def test_pothole_and_crack_thresholds(self):
        self.assertEqual(classify_severity("pothole", 0.8, 0.9).label, "minor")
        self.assertEqual(classify_severity("pothole", 2.5, 0.9).label, "moderate")
        self.assertEqual(classify_severity("pothole", 6.0, 0.9).label, "severe")

        # Cracks are thinner, so smaller mask area maps to higher severity
        self.assertEqual(classify_severity("crack", 0.3, 0.85).label, "minor")
        self.assertEqual(classify_severity("crack", 1.1, 0.85).label, "moderate")
        self.assertEqual(classify_severity("crack", 2.8, 0.85).label, "severe")

    def test_road_health_index(self):
        self.assertEqual(road_health_index([])["index"], 100)
        critical = road_health_index(["severe", "severe", "moderate"])
        self.assertEqual(critical["tier"], "Critical")
        self.assertLess(critical["index"], 45)


class TestDeduplication(unittest.TestCase):
    def test_haversine_distance(self):
        dist = haversine_meters(21.1458, 79.0882, 21.1458, 79.0882)
        self.assertAlmostEqual(dist, 0.0, places=4)
        dist_50m = haversine_meters(21.1458, 79.0882, 21.14625, 79.0882)
        self.assertGreater(dist_50m, 40.0)
        self.assertLess(dist_50m, 60.0)

    def test_spatial_temporal_dedup(self):
        dedup = ReportDeduplicator(distance_m=10.0, cooldown_s=20.0)
        dedup.register(1, "pothole", 21.1458, 79.0882, now=1000.0)

        # Same spot 3s later -> duplicate
        d1 = dedup.check("pothole", 21.14581, 79.08821, now=1003.0)
        self.assertTrue(d1.is_duplicate)
        self.assertEqual(d1.matched_report_id, 1)

        # Different class at same spot -> NOT duplicate
        d2 = dedup.check("crack", 21.14581, 79.08821, now=1003.0)
        self.assertFalse(d2.is_duplicate)

        # 30m away -> NOT duplicate
        d3 = dedup.check("pothole", 21.14615, 79.0882, now=1005.0)
        self.assertFalse(d3.is_duplicate)

        # Stationary GPS even after 25s (< 3x cooldown, < 5m) -> still duplicate
        d4 = dedup.check("pothole", 21.14581, 79.0882, now=1025.0)
        self.assertTrue(d4.is_duplicate)

        # Moved 12m and after cooldown -> NOT duplicate
        d5 = dedup.check("pothole", 21.14592, 79.0882, now=1025.0)
        self.assertFalse(d5.is_duplicate)


class TestInferenceHelpersAndPrivacy(unittest.TestCase):
    def test_polygon_area_and_render(self):
        # 0.2 x 0.2 square = 4% of image
        poly = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]], dtype=np.float32)
        self.assertAlmostEqual(polygon_area_pct(poly), 4.0, places=2)

        img = np.zeros((240, 320, 3), dtype=np.uint8)
        dets = [
            {
                "class_name": "pothole",
                "confidence": 0.91,
                "severity": "moderate",
                "bbox_xyxy": [32, 24, 96, 72],
                "polygon": poly.tolist(),
            }
        ]
        out = render_detections(img, dets)
        self.assertEqual(out.shape, img.shape)
        self.assertGreater(int(out.sum()), 0)

    def test_privacy_blur_preserves_shape(self):
        img = np.full((200, 300, 3), 120, dtype=np.uint8)
        out, stats = blur_sensitive_regions(img)
        self.assertEqual(out.shape, img.shape)
        self.assertIn("faces_blurred", stats)
        self.assertIn("plates_blurred", stats)


class TestReportStore(unittest.TestCase):
    def test_crud_zones_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ReportStore(Path(tmp) / "test.db")
            r1 = store.create_report(
                class_name="pothole",
                confidence=0.88,
                severity="severe",
                severity_score=92,
                mask_area_pct=6.1,
                latitude=21.1458,
                longitude=79.0882,
                image_url="/static/captures/a.jpg",
            )
            self.assertEqual(r1["id"], 1)

            stats = store.get_summary_stats()
            self.assertEqual(stats["total"], 1)
            self.assertEqual(stats["severe"], 1)
            self.assertEqual(len(stats["road_zones"]), 1)

            updated = store.update_status(1, "resolved")
            self.assertEqual(updated["status"], "resolved")
            self.assertEqual(store.get_summary_stats()["resolved"], 1)

            geojson = store.export_geojson()
            self.assertEqual(len(geojson["features"]), 1)
            csv_text = store.export_csv()
            self.assertIn("pothole", csv_text)

            deleted = store.clear_reports()
            self.assertEqual(deleted, 1)
            self.assertEqual(store.get_summary_stats()["total"], 0)


if __name__ == "__main__":
    unittest.main()
