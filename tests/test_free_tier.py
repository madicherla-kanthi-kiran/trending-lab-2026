import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trending_lab import data_quality, free_tier, k8s_scanner


class ResultCacheTests(unittest.TestCase):
    def test_cached_decorator_memoises(self):
        cache = free_tier.ResultCache()
        calls = []

        @cache.cached
        def double(x):
            calls.append(x)
            return x * 2

        self.assertEqual(double(21), 42)
        self.assertEqual(double(21), 42)
        self.assertEqual(calls, [21])
        self.assertEqual(cache.stats()["hits"], 1)

    def test_ttl_eviction_and_validation(self):
        now = [0.0]
        cache = free_tier.ResultCache(maxsize=2, ttl_seconds=5,
                                      clock=lambda: now[0])
        cache.put("a", 1)
        now[0] = 6.0
        self.assertIsNone(cache.get("a"))
        cache.put("a", 1); cache.put("b", 2); cache.put("c", 3)
        self.assertIsNone(cache.get("a"))
        with self.assertRaises(ValueError):
            free_tier.ResultCache(ttl_seconds=0)

    def test_input_key_stable_and_sensitive(self):
        self.assertEqual(free_tier.input_key("f", [1, 2]),
                         free_tier.input_key("f", [1, 2]))
        self.assertNotEqual(free_tier.input_key("f", [1, 2]),
                            free_tier.input_key("f", [2, 1]))


class OfflineDataTests(unittest.TestCase):
    def test_offline_mode_env(self):
        self.assertTrue(free_tier.offline_mode({"TRENDING_LAB_OFFLINE": "1"}))
        self.assertFalse(free_tier.offline_mode({}))

    def test_sample_rows_work_with_data_quality(self):
        rows = free_tier.sample_rows()
        report = data_quality.assess(rows)
        self.assertTrue(report is not None)
        rows[0]["id"] = 999
        self.assertEqual(free_tier.sample_rows()[0]["id"], 1)  # fresh copies

    def test_sample_manifest_scans_offline(self):
        report = k8s_scanner.scan_text(free_tier.sample_manifest())
        self.assertTrue(report.findings)  # latest tag is flagged


if __name__ == "__main__":
    unittest.main()
