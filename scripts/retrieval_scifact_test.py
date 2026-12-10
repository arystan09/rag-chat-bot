import math
import tempfile
import unittest
from pathlib import Path

from scripts.retrieval_scifact import load_archive, score, summarize


class SciFactMetricsTest(unittest.TestCase):
    def test_uses_full_relevant_set_and_normalizes_ndcg(self):
        qrels = {"a": 1, "b": 1}
        result = score(["unjudged", "a", "other", "x", "y", "b"], qrels)
        self.assertEqual(result["recall_at_5"], 0.5)
        self.assertAlmostEqual(
            result["ndcg_at_10"], (1 / math.log2(3) + 1 / math.log2(7)) / (1 + 1 / math.log2(3))
        )

    def test_perfect_miss_and_duplicate(self):
        self.assertEqual(score(["a"], {"a": 1}), {"recall_at_5": 1.0, "ndcg_at_10": 1.0})
        self.assertEqual(score([], {"a": 1}), {"recall_at_5": 0.0, "ndcg_at_10": 0.0})
        with self.assertRaisesRegex(ValueError, "unique"):
            score(["a", "a"], {"a": 1})

    def test_uses_graded_gain_and_ignores_grade_zero(self):
        relevant = {"high": 2, "low": 1, "zero": 0}
        self.assertEqual(score(["high", "low", "zero"], relevant)["ndcg_at_10"], 1.0)
        self.assertLess(score(["low", "high"], relevant)["ndcg_at_10"], 1.0)

    def test_corrupt_archive_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "scifact.zip"
            archive.write_bytes(b"not the BEIR archive")
            with self.assertRaisesRegex(ValueError, "published MD5"):
                load_archive(archive)

    def test_paired_outcomes_and_latency(self):
        misses = score([], {"a": 1})
        hits = score(["a"], {"a": 1})
        rows = [{"bm25": misses, "hybrid": hits}, {"bm25": hits, "hybrid": hits},
                {"bm25": hits, "hybrid": misses}]
        report = summarize(rows, {"bm25": [2, 1, 3], "hybrid": [6, 5, 4]})
        for metric in ("recall_at_5", "ndcg_at_10"):
            self.assertEqual(report["hybrid_paired_outcomes"][metric], {"better": 1, "tied": 1, "worse": 1})
        self.assertEqual(report["bm25"]["retrieval_p50_ms"], 2)
        self.assertEqual(report["hybrid"]["retrieval_p95_ms"], 6)


if __name__ == "__main__":
    unittest.main()
